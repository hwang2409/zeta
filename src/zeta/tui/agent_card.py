"""Compatibility exports for the focused TUI card package."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from time import monotonic as _monotonic
from typing import Any

from prompt_toolkit.application.current import get_app
from prompt_toolkit.document import Document
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from rich.console import Console, RenderableType
from rich.text import Text

from ..agent.child_stream import live_child_text, started_child_calls
from ..core.agent_progress import (
    live_agent_lifecycle,
    overlay_agent_progress,
    register_child_run_sink,
)
from ..core.checkpoints import ConversationIntegrityError
from ..core.child_lifecycle import resolve_recorded_child_model
from ..core.session_files import SessionError
from ..core.store import ConversationStore
from ..protocol.types import Message
from . import theme
from .agent_view_state import (
    _TERMINAL_AGENT_STATES,
    MAX_AGENT_SCAN_BYTES,
    MAX_AGENT_VIEW_LINES,
    AgentEntry,
    _agent_metadata,
    _durable_agent_metadata,
    agent_navigation_style_rules,
    capture_inactive_view,
    child_breadcrumb_failure,
    read_agent_transcript,
)
from .agent_view_state import InactiveViewState as _InactiveViewState
from .agent_view_state import NavigationSnapshot as _NavigationSnapshot
from .agent_view_state import PreparedNavigation as _PreparedNavigation
from .cards.agent import (
    AgentCard,
    AgentRunCommandMixin,
    _read_lifecycle,
    render_agent_expanded,
    render_agent_progress,
    render_agent_receipt,
)
from .cards.agent_list import (
    AGENT_LIST_PAGE_SIZE,
    MAX_AGENT_LIST_ROWS,
    AgentListControl,
)
from .cards.agent_shutdown import close_agent_owners
from .cards.agent_sync import (
    AgentTodoControl,
    agent_child_paths,
    agent_path_signature,
    agent_tree_signature,
    candidate_paths,
    registered_child_markers,
)
from .cards.base import strip_terminal_controls
from .cards.shared import (
    MAX_CARD_COLUMNS,
    MAX_CARD_LINES,
    infer_language,
)
from .cards.shared import (
    BoundedToolOutput as _BoundedToolOutput,
)
from .cards.shared import (
    scan_tool_output as _scan_tool_output,
)
from .cards.tool import TOOL_CARD_REGISTRY, register_tool_card
from .checkpoints import HistoryEntryRenderer
from .render import system_row
from .todo import TodoSnapshot
from .user import displayed_user_text, user_message

__all__ = [
    "MAX_AGENT_SCAN_BYTES",
    "MAX_AGENT_VIEW_LINES",
    "MAX_CARD_COLUMNS",
    "MAX_CARD_LINES",
    "TOOL_CARD_REGISTRY",
    "AgentCard",
    "AgentEntry",
    "AgentNavigation",
    "AgentRunCommandMixin",
    "_BoundedToolOutput",
    "_read_lifecycle",
    "_scan_tool_output",
    "agent_navigation_style_rules",
    "infer_language",
    "read_agent_transcript",
    "register_tool_card",
    "render_agent_expanded",
    "render_agent_progress",
    "render_agent_receipt",
    "time",
]

_AGENT_REFRESH_INTERVAL_SECONDS = 1.0
_AGENT_IDLE_REFRESH_INTERVAL_SECONDS = 4.0
_AGENT_RECONCILE_INTERVAL_SECONDS = 30.0


async def _anchored_pages(source: Any, anchor: tuple[Any, ...] | None) -> tuple[Any, ...]:
    """Return the tail page, or the anchor's page plus the rows after it."""

    if anchor is None:
        return (await source.page(None, direction="older"),)
    page = await source.reveal(anchor[0])
    if page.newer is None:
        return (page,)
    # Rows after the anchor let the viewport start exactly at it.
    return (page, await source.page(page.newer, direction="newer"))


def child_model_label(metadata: dict[str, Any]) -> str:
    """The model a child's lifecycle record names, as the TUI shows it."""

    try:
        return resolve_recorded_child_model(metadata).model or "default"
    except ValueError:
        return "unavailable"


class AgentTranscriptControl(UIControl):
    """Select the retained root pager or the reusable child pager."""
    def __init__(self, history_pager: Any = None) -> None:
        from .transcript import TranscriptPresenter, TranscriptWidget
        from .transcript.paged_history import PagedTranscriptHistory
        self._root_pager = history_pager
        self._child_pager = PagedTranscriptHistory(None)
        self.transcript = TranscriptWidget(max_lines=None)
        self.presenter = TranscriptPresenter(
            self.transcript,
            Console(),
            lambda: True,
            self.transcript.append,
        )
        self._live_text = ""
        self._live_unit = None
        self.approval_cards: Callable[[Path], tuple[tuple[str, RenderableType], ...]] | None = None
        self.approval_units: list[Any] = []
        self._started_calls: frozenset[str] = frozenset()
        self._path: Path | None = None
        self._source: Any = None
        self._load_task: asyncio.Task[None] | None = None
        self._finder_return_task: asyncio.Task[None] | None = None
        self.transcript.on_mouse_scroll = self.cancel_finder_return
        self._source_revision: tuple[tuple[int, int, int, int], bool] | None = None
        self._load_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._pending_path: Path | None = None
        self._activation_generation = 0
        self.search_task: asyncio.Task[None] | None = None
        self.search_results: tuple[Any, ...] = ()
        self.search_index = 0
        self.view_path: Path | None = None
        self._root_path: Path | None = None
        self._root_source: Any = None
        self._root_transcript: Any = None
        self._root_view_state: _InactiveViewState | None = None
        self._child_view_states: OrderedDict[Path, _InactiveViewState] = OrderedDict()
        self._prompt_history: Any = None
        self._composer_buffer: Any = None
        self._current_path: Callable[[], Path] | None = None
        self._prepare_path: Callable[[Path], _PreparedNavigation] | None = None
        self._begin_path: Callable[[int], None] | None = None
        self._commit_path: Callable[[Path, _PreparedNavigation, int], bool] | None = None
        self._rollback_path: Callable[[int], None] | None = None
        self._finish_path: Callable[[int], None] | None = None
        self._render_active: Callable[[], None] | None = None
        self._invalidate: Callable[[], None] | None = None
        self.on_history_edge: Callable[..., None] | None = None
    @property
    def history_pager(self) -> Any:
        if self._root_pager is not None and self._path in (None, self._root_path):
            return self._root_pager
        return self._child_pager

    @property
    def loading_path(self) -> Path | None:
        """The view being opened, until its first page paints (not a refresh)."""

        pending = self._pending_path
        return pending if pending != self._path else None

    def transition_pending(self) -> bool:
        """Return whether a view change still owns unpublished work."""

        return self._load_task is not None and not self._load_task.done()

    @property
    def prompt_history(self) -> Any:
        return self._prompt_history
    @property
    def offset(self) -> int:
        return self.transcript.scroll_offset
    def is_focusable(self) -> bool:
        return True
    def configure_history(
        self,
        *,
        root_path: Path,
        root_source: Any,
        root_transcript: Any,
        prompt_history: Any,
        current_path: Callable[[], Path],
        prepare_path: Callable[[Path], _PreparedNavigation],
        begin_path: Callable[[int], None],
        commit_path: Callable[[Path, _PreparedNavigation, int], bool],
        rollback_path: Callable[[int], None],
        finish_path: Callable[[int], None],
        render_active: Callable[[], None],
        invalidate: Callable[[], None],
    ) -> None:
        self._root_path = root_path
        self.view_path = root_path
        self._root_source = root_source
        self._root_transcript = root_transcript
        root_transcript.on_mouse_scroll = self.cancel_finder_return
        self._prompt_history = prompt_history
        self._current_path = current_path
        self._prepare_path = prepare_path
        self._begin_path = begin_path
        self._commit_path = commit_path
        self._rollback_path = rollback_path
        self._finish_path = finish_path
        self._render_active = render_active
        self._invalidate = invalidate
    def start_search(
        self,
        query: str,
        transcript: Any,
        publish: Callable[[Any, str], None],
        on_miss: Callable[[], Awaitable[None]],
    ) -> None:
        self.search_results = ()
        self.search_index = 0
        if self.search_task is not None:
            self.search_task.cancel()
        async def reveal_match() -> None:
            matches = await self.history_pager.search(query) if query else ()
            if not transcript.finder_active:
                return
            if not matches:
                await on_miss()
                return
            self.search_results = matches
            self.search_index = 0
            target = matches[0]
            resident = {
                unit.entry_id
                for page in self.history_pager.pages
                for unit in page.units
            }
            if (
                target.entry_id not in resident
                and not (await self.history_pager.reveal(target.entry_id)).segments
            ):
                # A later reveal or reset owns the view now.
                return
            self._render_resident()
            transcript.restore_durable_scroll_anchor(
                (target.entry_id, target.unit_ordinal, 0)
            )
            publish(target, query)
        self.search_task = asyncio.create_task(reveal_match())

    def navigate_search(
        self,
        delta: int,
        transcript: Any,
        publish: Callable[[Any, str], None],
    ) -> bool:
        if not self.search_results:
            return False
        self.search_index = (self.search_index + delta) % len(self.search_results)
        target = self.search_results[self.search_index]

        async def reveal() -> None:
            # n/N run after the finder closed; the search itself must still be shown.
            if (
                not (await self.history_pager.reveal(target.entry_id)).segments
                or not transcript.search_active
            ):
                return
            query = transcript.search_query
            self._render_resident()
            transcript.restore_durable_scroll_anchor(
                (target.entry_id, target.unit_ordinal, 0)
            )
            publish(target, query)

        if self.search_task is not None:
            self.search_task.cancel()
        self.search_task = asyncio.create_task(reveal())
        return True
    def end_search(self) -> None:
        # No search outlives its query: a late match would replace the view.
        if self.search_task is not None:
            self.search_task.cancel()
        self.search_results = ()
        self.search_index = 0

    async def close_search(self) -> None:
        task, self.search_task = self.search_task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.end_search()

    def _render_resident(self) -> None:
        """Paint the resident pages into the widget of the view being shown."""

        if self._render_active is not None:
            self._render_active()
        else:
            self.render_pages(self.history_pager.pages)

    def _active_transcript(self) -> Any:
        return self._root_transcript if self._path == self._root_path else self.transcript

    async def _refresh_active(
        self, path: Path, prepared: _PreparedNavigation, generation: int
    ) -> None:
        """Publish fresh navigation and child rows without moving the viewport."""

        if self._commit_path is not None and not self._commit_path(
            path, prepared, generation
        ):
            return
        if self._finish_path is not None:
            self._finish_path(generation)
        source = self._source
        revision = (
            (await source.file_revision(), self.transcript.follow_tail)
            if source is not None
            else None
        )
        # An unchanged log seen from the same place has nothing to publish, and a
        # page read costs real CPU; reaching the tail must still show appends.
        if path != self._root_path and source is not None and revision != self._source_revision:
            anchor = self.transcript.durable_scroll_anchor
            follow_tail = self.transcript.follow_tail
            latest = await source.page(None, direction="older")
            resident = self.history_pager.pages
            newest = resident[-1] if resident else None
            # A scrolled window above the tail stays as is: its rows are durable,
            # newer paging reaches appends, and stale cursors reset in load().
            stale = newest is None or (
                latest.repair_generation != newest.repair_generation
                or (
                    not self.history_pager.can_load_newer
                    and latest.endpoint_id != newest.endpoint_id
                )
            )
            if follow_tail:
                fresh = (latest,)
            elif stale and anchor is not None:
                fresh = await _anchored_pages(source, anchor)
            else:
                fresh = resident
            # A scroll made during the reads wins; the next refresh catches up.
            published = (
                generation == self._activation_generation
                and self.transcript.durable_scroll_anchor == anchor
                and self.transcript.follow_tail == follow_tail
            )
            if published and fresh != resident:
                self.show_pages(fresh, anchor)
            if published and (follow_tail or not stale or anchor is not None):
                self._source_revision = revision
        self.render_live_text()
        if self._invalidate is not None:
            self._invalidate()

    def _saved_view(self, path: Path) -> _InactiveViewState | None:
        if path == self._root_path:
            return self._root_view_state
        return self._child_view_states.get(path)

    def _park_active_view(self) -> bool:
        path = self._path
        if path is None:
            return True
        transcript = self._root_transcript if path == self._root_path else self.transcript
        anchor = transcript.durable_scroll_anchor if transcript is not None else None
        state = capture_inactive_view(
            buffer=self._composer_buffer,
            prompt_history=self._prompt_history,
            transcript=transcript,
            anchor=anchor,
            search_index=self.search_index,
        )
        if state is None:
            return False
        if path == self._root_path:
            self._root_view_state = state
        else:
            self._child_view_states[path] = state
            self._child_view_states.move_to_end(path)
            while len(self._child_view_states) > 8:
                self._child_view_states.popitem(last=False)
        return True

    def start_finder_return(self, restore: Callable[[], Coroutine[Any, Any, None]]) -> None:
        self.cancel_finder_return()
        if self.loading_path is None:
            self._finder_return_task = asyncio.create_task(restore())

    def cancel_finder_return(self) -> asyncio.Task[None] | None:
        task, self._finder_return_task = self._finder_return_task, None
        if task is not None and not task.done():
            task.cancel()
            return task
        return None

    def _cancel_transition_work(self) -> tuple[asyncio.Task[Any], ...]:
        tasks: list[asyncio.Task[Any]] = []
        if restore := self.cancel_finder_return():
            tasks.append(restore)
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
            tasks.append(self._load_task)
        if self.search_task is not None and not self.search_task.done():
            self.search_task.cancel()
            tasks.append(self.search_task)
        self.search_task = None
        tasks.extend(self.history_pager.cancel_pending())
        if self._prompt_history is not None:
            tasks.extend(self._prompt_history.cancel_pending())
        return tuple(dict.fromkeys(tasks))

    def _start_transition(
        self, path: Path, *, refresh: bool
    ) -> asyncio.Task[None] | None:
        self._activation_generation += 1
        generation = self._activation_generation
        self._pending_path = path
        if refresh:
            # A refresh replaces no runtime: page, prompt, and finder reads stay.
            cancelled = tuple(
                task
                for task in (self._load_task,)
                if task is not None and not task.done()
            )
            for task in cancelled:
                task.cancel()
        else:
            cancelled = self._cancel_transition_work()
        if self._begin_path is not None:
            self._begin_path(generation)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._transition_without_loop(path, generation, refresh, cancelled))
            self._load_task = None
            return None
        task = loop.create_task(
            self._transition(path, generation, refresh, cancelled)
        )
        self._load_task = task
        self._load_tasks.add(task)
        task.add_done_callback(self._load_tasks.discard)
        return task

    def activate(self, path: Path) -> asyncio.Task[None] | None:
        """Start the single owned transition for a child activation."""

        if self._closed or path == self._pending_path:
            return None
        if path == self._path:
            return self._start_transition(path, refresh=True)
        if not self._park_active_view():
            return None
        return self._start_transition(path, refresh=False)

    async def _transition_without_loop(self, *args: Any) -> None:
        # The commit starts follow-up work (the todo refresh) on this private
        # loop; finish it here, or asyncio.run cancels it with its store open.
        await self._transition(*args)
        current = asyncio.current_task()
        while pending := asyncio.all_tasks() - {current}:
            await asyncio.gather(*pending, return_exceptions=True)

    def show_pages(
        self,
        pages: tuple[Any, ...],
        anchor: tuple[str, int, int] | None,
        *,
        endpoint: str | None = None,
    ) -> None:
        """Make `pages` the resident window and paint the active view at `anchor`.

        Transitions and refreshes both end here, so a re-entry and a refresh
        restore a place the same way (ux r5 M7).
        """

        self.history_pager.reset(endpoint_id=endpoint)
        for index, page in enumerate(pages):
            self.history_pager.adopt(page, direction="newer" if index else "older")
        if anchor is not None:
            self.history_pager.set_anchor(*anchor)
        self._render_resident()
        transcript = self._active_transcript()
        if anchor is not None and transcript is not None:
            self._restore_anchor(transcript, anchor)

    @staticmethod
    def _restore_anchor(transcript: Any, anchor: tuple[str, int, int]) -> None:
        if not transcript.restore_durable_scroll_anchor(anchor):
            transcript.restore_durable_scroll_anchor((anchor[0], 0, 0))

    async def _transition(
        self,
        path: Path,
        generation: int,
        refresh: bool,
        cancelled: tuple[asyncio.Task[Any], ...],
    ) -> None:
        from .transcript.child_history_source import ChildLogHistorySource

        prepared_source: Any = None
        committed = False
        try:
            if cancelled:
                await asyncio.gather(*cancelled, return_exceptions=True)
            if generation != self._activation_generation:
                return
            prepared_navigation = (
                await asyncio.to_thread(self._prepare_path, path)
                if self._prepare_path is not None
                else _PreparedNavigation(())
            )
            if generation != self._activation_generation:
                return
            if refresh:
                await self._refresh_active(path, prepared_navigation, generation)
                return

            state = self._saved_view(path)
            returning_root = path == self._root_path
            anchor = state.anchor if state is not None else None
            prepared_pages: tuple[Any, ...] = ()
            if not returning_root:
                worker = asyncio.create_task(asyncio.to_thread(ChildLogHistorySource, path))
                try:
                    prepared_source = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    prepared_source = await worker
                    raise
                prepared_pages = await _anchored_pages(prepared_source, anchor)
            if generation != self._activation_generation:
                if prepared_source is not None:
                    await prepared_source.close()
                return

            committed = (
                self._commit_path(path, prepared_navigation, generation)
                if self._commit_path is not None
                else True
            )
            if not committed:
                if prepared_source is not None:
                    await prepared_source.close()
                return

            previous = self._source
            if previous is not None:
                self.presenter.clear()
                self._live_text = ""
                self._live_unit = None

            self._path = path
            self._source = prepared_source
            self._source_revision = None
            self._child_pager.source = prepared_source
            if returning_root:
                self._child_pager.reset()
            else:
                self.show_pages(prepared_pages, anchor)
            restored = state or _InactiveViewState(None, "", 0, None, None, "", 0)
            if self._prompt_history is not None:
                pager = self.history_pager
                self._prompt_history.bind(path, pager.source, pager.endpoint_id)
                self._prompt_history.restore_navigation(
                    restored.prompt_cursor,
                    restored.prompt_text,
                    Document(restored.draft, cursor_position=restored.draft_cursor),
                )
            if path != self._root_path:
                self._child_view_states.pop(path, None)
            buffer = self._composer_buffer
            if buffer is not None:
                displayed = restored.prompt_text or restored.draft
                cursor = (
                    len(displayed)
                    if restored.prompt_text is not None
                    else restored.draft_cursor
                )
                document = Document(displayed, cursor_position=cursor)
                if self._prompt_history is not None:
                    self._prompt_history.apply(buffer, document)
                else:
                    buffer.set_document(document, bypass_readonly=True)
            self.search_index = restored.finder_cursor
            transcript = self._active_transcript()
            if transcript is not None and restored.finder_query:
                transcript.open_finder()
                transcript.finder_set_query(restored.finder_query)
            if not returning_root and anchor is not None and transcript is not None:
                self._restore_anchor(transcript, anchor)
                asyncio.get_running_loop().call_soon(
                    self._restore_anchor, transcript, anchor
                )
            if self._finish_path is not None:
                self._finish_path(generation)
            committed = False
            if self._invalidate is not None:
                self._invalidate()
            if previous is not None and previous is not prepared_source:
                await previous.close()
        except asyncio.CancelledError:
            if committed and self._rollback_path is not None:
                self._rollback_path(generation)
            if prepared_source is not None and prepared_source is not self._source:
                await prepared_source.close()
            raise
        except (ConversationIntegrityError, OSError, SessionError, ValueError):
            if self._rollback_path is not None:
                self._rollback_path(generation)
            if prepared_source is not None and prepared_source is not self._source:
                await prepared_source.close()
            if self._invalidate is not None:
                self._invalidate()
        except Exception:
            if self._rollback_path is not None:
                self._rollback_path(generation)
            if prepared_source is not None and prepared_source is not self._source:
                await prepared_source.close()
            raise
        finally:
            if generation == self._activation_generation and path == self._pending_path:
                self._pending_path = None

    def request_sync(
        self, path: Path, invalidate: Callable[[], None] | None = None
    ) -> bool:
        active_search = self.search_task is not None and not self.search_task.done()
        prompt_busy = bool(
            self._prompt_history is not None and self._prompt_history.busy
        )
        if self._closed or (
            path == self._path
            and (self._pending_path is not None or active_search or prompt_busy)
        ):
            return False
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        task = (
            self.activate(path)
            if path != self._path
            else self._start_transition(path, refresh=True)
        )
        if task is not None and invalidate is not None:
            task.add_done_callback(lambda _task: invalidate())
        return task is not None
    def render_pages(self, pages: tuple[Any, ...]) -> None:
        anchor = self.transcript.durable_scroll_anchor
        self.presenter.clear()
        self._live_text = ""
        self._live_unit = None
        self.approval_units = []
        # Only a call that began to run shows a running row; a queued call has no row yet.
        self._started_calls = started_child_calls(self._path) if self._path is not None else frozenset()
        units = tuple(unit for page in pages for unit in page.units)
        renderer = HistoryEntryRenderer(
            tuple(unit.value for unit in units),
            presenter=self.presenter,
            print_unit=self.presenter.print_unit,
            print_user=self._print_user,
            print_system=lambda text: self.presenter.print_unit(system_row(text)),
            provider=self._source.replay_provider if self._source is not None else None,
            # ctrl+y retries the root's failed turn, so the child card offers no retry.
            offer_retry=False,
            replay_tool_results=True,
            replay_tool_start=self._started_calls.__contains__,
        )
        for unit in units:
            self.transcript.begin_history_entry(unit.entry_id)
            try:
                renderer.render(unit.value)
            finally:
                self.transcript.end_history_entry()
        self.render_live_text()
        self.render_approval_cards()
        if anchor is not None:
            self.transcript.restore_durable_scroll_anchor(anchor)

    def shows_child_tail(self) -> bool:
        path = self._path
        return (
            path is not None and path != self._root_path
            and not self.history_pager.can_load_newer
        )

    def render_approval_cards(self) -> None:
        """Show the viewed child's pending approval cards below its tail."""
        for unit in self.approval_units:
            self.transcript.remove(unit, leading_blank=True)
        path = self._path
        cards = self.approval_cards(path) if self.approval_cards and path and self.shows_child_tail() else ()
        self.approval_units = [u for _id, card in cards if (u := self.presenter.print_unit(card)) is not None]

    def render_live_text(self) -> None:
        """Update the transient tail; a call that began to run since the last paint replays the pages."""
        path = self._path
        tail = path is not None and self.shows_child_tail()
        if tail and started_child_calls(path) != self._started_calls:
            return self.render_pages(self.history_pager.pages)
        text = live_child_text(path) if tail else ""
        if text == self._live_text:
            return
        self._live_text = text
        if text:
            rendered = Text(strip_terminal_controls(text), style=theme.BODY)
            if self._live_unit is None:
                self._live_unit = self.transcript.append(rendered)
                if self.approval_units:
                    # Approval cards stay the last rows of the view.
                    self.render_approval_cards()
            else:
                self._live_unit = self.transcript.replace(self._live_unit, rendered)
        elif self._live_unit is not None:
            self.transcript.remove(self._live_unit)
            self._live_unit = None

    def _print_user(self, message: Message) -> None:
        self.presenter.print_user(
            user_message(Text(displayed_user_text(message), style=theme.BODY))
        )

    def pending_prompts(self, path: Path) -> tuple[str, ...]:
        if path != self._path or self._source is None:
            return ()
        return self._source.pending_prompts
    def capture_root_view(self) -> None:
        """Park only the root scalars before navigation changes layout focus."""

        if self._path == self._root_path:
            self._park_active_view()

    async def cancel_activation(self) -> None:
        generation = self._activation_generation
        self._activation_generation += 1
        tasks = self._cancel_transition_work()
        if self._rollback_path is not None:
            self._rollback_path(generation)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        remaining = tuple(self._load_tasks)
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)
        self._load_tasks.clear()
        self._load_task = None
        self._pending_path = None
    async def close(self, deadline: float | None = None) -> None:
        del deadline
        self._closed = True
        await self.cancel_activation()
        self._current_path = None
        self._prepare_path = None
        self._begin_path = None
        self._commit_path = None
        self._rollback_path = None
        self._finish_path = None
        self._render_active = None
        self._invalidate = None
        self.on_history_edge = None
        await self._child_pager.close()
        source, self._source = self._source, None
        try:
            if source is not None:
                if inspect.iscoroutinefunction(source.close):
                    await source.close()
                else:
                    await asyncio.to_thread(source.close)
        finally:
            await self.transcript.drain_final_tails()

    def scroll(self, amount: int) -> None:
        self.cancel_finder_return()
        self.transcript.scroll_lines(amount)
        if amount < 0 and self.transcript.at_resident_top and self.on_history_edge:
            self.on_history_edge("older")
        elif amount > 0 and self.transcript.follow_tail and self.on_history_edge:
            self.on_history_edge("newer", keep_view=True)

    def half_page(self, amount: int) -> None:
        self.scroll(amount * max(1, self.transcript._viewport_height // 2))

    def top(self) -> None:
        self.cancel_finder_return()
        self.transcript.scroll_to_top()
        if self.on_history_edge:
            self.on_history_edge("older")

    def bottom(self) -> None:
        self.cancel_finder_return()
        self.transcript.scroll_to_bottom()
        if self.on_history_edge:
            self.on_history_edge("newer")

    def create_content(self, width: int, height: int | None) -> UIContent:
        return self.transcript.create_content(width, height)
    def vertical_scroll(self, window: Window) -> int:
        return self.transcript.vertical_scroll(window)
    def mouse_handler(self, mouse_event: MouseEvent):
        result = self.transcript.mouse_handler(mouse_event)
        if result is NotImplemented and mouse_event.event_type is MouseEventType.MOUSE_DOWN:
            get_app().layout.focus(self)
            return None
        return result
class AgentNavigation:
    """Own the current session path, list selection, and child transcript."""

    def __init__(self, store: ConversationStore, history_pager: Any = None) -> None:
        from .transcript.transcript_window import TranscriptWindow

        self.store = store
        self.root_path = store.session_dir
        self.current_path = self.root_path
        self._path_stack: list[Path] = [self.root_path]
        self._breadcrumb_labels = ["main"]
        self._terminal_error_message: str | None = None
        self.entries: list[AgentEntry] = []
        self.selected_index = 0
        self._fork_title: str | None = None
        self._fork_main_path: Path | None = None
        self._on_return_to_main: Callable[[], None] | None = None
        self.list_control = AgentListControl(self)
        self.transcript_control = AgentTranscriptControl(history_pager)
        self.transcript_control._root_path = self.transcript_control._path = self.root_path
        self.transcript_control._prepare_path = self._prepare_view_path
        self.transcript_control._begin_path = self._begin_view_transition
        self.transcript_control._commit_path = self._commit_view_path
        self.transcript_control._rollback_path = self._rollback_view_transition
        self.transcript_control._finish_path = self._finish_view_transition
        self.list_window = Window(
            content=self.list_control,
            height=Dimension(min=1, max=MAX_AGENT_LIST_ROWS),
            wrap_lines=False,
        )
        self.transcript_window = TranscriptWindow(
            self.transcript_control,
            get_vertical_scroll=self.transcript_control.vertical_scroll,
        )
        self.breadcrumb_window = Window(
            content=FormattedTextControl(self._breadcrumb_fragments),
            height=1,
            wrap_lines=False,
        )
        self.view_container = HSplit([self.breadcrumb_window, self.transcript_window])
        self._layout: Any = None
        self._composer_buffer: Any = None
        self._transcript_layout: Any = None
        self._main_transcript: Any = None
        self._main_transcript_widget: Any = None
        self._main_transcript_parent: Any = None
        self._main_transcript_index: int | None = None
        self._external_view_container: Any = None
        self._external_view_transcript: Any = None
        self._todo_control = AgentTodoControl(cwd=self.store.cwd)
        self._metadata_cache: dict[Path, tuple[tuple[object, ...], dict[str, Any]]] = {}
        self._refresh_signature: tuple[object, ...] | None = None
        self._last_refresh_at = float("-inf")
        self._reconciled_at = float("-inf")
        self._refresh_handle: asyncio.TimerHandle | None = None
        self._invalidate: Callable[[], None] | None = None
        self._root_state: Callable[[], str] | None = None
        self._unregister_child_runs: Callable[[], None] | None = None
        self._navigation_generation: int | None = None
        self._navigation_snapshot: _NavigationSnapshot | None = None
        self.refresh(force=True)

    def _breadcrumb_fragments(self) -> list[tuple[str, str]]:
        """Style the breadcrumb so the main agent and its subagents differ.

        The first crumb is the main agent (blue); every deeper crumb is a
        subagent (green). Separators stay in the dim chrome colour.
        """

        fragments: list[tuple[str, str]] = []
        for index, label in enumerate(self._breadcrumb_labels):
            if index:
                fragments.append(("class:agent-breadcrumb", " > "))
            role = (
                "class:agent-breadcrumb.main"
                if index == 0
                else "class:agent-breadcrumb.child"
            )
            fragments.append((role, label))
        if self._terminal_error_message is not None:
            fragments.append(("class:agent-breadcrumb", f" · failed: {self._terminal_error_message}"))
        return fragments

    @property
    def child_view_active(self) -> bool:
        return self.current_path != self.root_path

    def child_metadata(self) -> dict[str, Any] | None:
        """The viewed child's stat-cached lifecycle record; None at the root."""

        if not self.child_view_active:
            return None
        return self._cached_agent_metadata(self.current_path)

    def child_instance_id(self) -> str | None:
        if not self.child_view_active:
            return None
        return self.child_handle(self.current_path)

    def child_handle(self, path: Path) -> str | None:
        if path == self.root_path:
            return None
        handle = self._cached_agent_metadata(path).get("handle")
        return handle if type(handle) is str and handle else None

    def child_queued_messages(self) -> tuple[str, tuple[str, ...]] | None:
        if not self.child_view_active:
            return None
        label = self.child_instance_id() or self.current_path.name
        return label, self.transcript_control.pending_prompts(self.current_path)

    async def wait_for_publication(self) -> None:
        """Wait for the current transcript and todo view to publish."""

        while True:
            task = self.transcript_control._load_task
            if task is not None:
                await asyncio.shield(task)
            if task is self.transcript_control._load_task:
                break
        await self._todo_control.settle()

    def todo_snapshot(self) -> TodoSnapshot | None:
        if not self.child_view_active:
            return TodoSnapshot(tuple(self.store.todo_items()), self.store.todo_dismissed)
        return self._todo_control.snapshot(self.current_path)

    async def close(self) -> None:
        self._stop_child_run_refresh()
        await close_agent_owners(self.transcript_control.close, self._todo_control.close)

    def child_view_focused(self) -> bool:
        return self._layout is not None and self._layout.has_focus(self.transcript_window)

    @property
    def list_visible(self) -> bool:
        self.refresh()
        return bool(self.entries)

    @property
    def page_index(self) -> int:
        return self.selected_index // AGENT_LIST_PAGE_SIZE

    @property
    def page_count(self) -> int:
        return max(
            1,
            (len(self.entries) + AGENT_LIST_PAGE_SIZE - 1) // AGENT_LIST_PAGE_SIZE,
        )

    @property
    def list_height(self) -> int:
        if not self.entries:
            return 0
        page_start = self.page_index * AGENT_LIST_PAGE_SIZE
        page_rows = min(AGENT_LIST_PAGE_SIZE, len(self.entries) - page_start)
        return page_rows + int(len(self.entries) > AGENT_LIST_PAGE_SIZE)

    def bind_layout(
        self,
        layout: Any,
        composer_buffer: Any,
        invalidate: Callable[[], None] | None = None,
        root_state: Callable[[], str] | None = None,
    ) -> None:
        self._layout = layout
        self._composer_buffer = composer_buffer
        self.transcript_control._composer_buffer = composer_buffer
        self._invalidate = invalidate
        self._root_state = root_state
        self._start_child_run_refresh()
        if self.child_view_active and self._external_view_container is None:
            # A rebuilt layout resumes the child view with the focus an entry gives it.
            layout.focus(self.transcript_window)
        self._schedule_refresh(_AGENT_REFRESH_INTERVAL_SECONDS)

    def unbind_layout(self) -> None:
        if self._refresh_handle is not None:
            self._refresh_handle.cancel()
            self._refresh_handle = None
        self._stop_child_run_refresh()
        self._invalidate = None
        self._root_state = None
        self._layout = None
        self._composer_buffer = None
        self.transcript_control._composer_buffer = None

    def _start_child_run_refresh(self) -> None:
        """Drop a finished child from the list when it ends, not at the next poll."""

        if self._unregister_child_runs is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def sink(kind: str, *_args: object) -> None:
            # called by the lifecycle owner on any thread
            if kind != "ended":
                return
            try:
                loop.call_soon_threadsafe(self._child_run_ended)
            except RuntimeError:
                if not loop.is_closed():
                    raise

        self._unregister_child_runs = register_child_run_sink(sink)

    def _stop_child_run_refresh(self) -> None:
        unregister, self._unregister_child_runs = self._unregister_child_runs, None
        if unregister is not None:
            unregister()

    def _child_run_ended(self) -> None:
        if self._invalidate is not None and self.refresh(force=True):
            self._invalidate()

    def entry_state(self, entry: AgentEntry) -> str:
        """The root's state is the word its status bar shows; a child's is its lifecycle."""

        if entry.path == self.root_path and self._root_state is not None:
            return self._root_state()
        return entry.state

    def bind_transcript_layout(self, layout: Any, main_transcript: Any) -> None:
        self._transcript_layout = layout
        self._main_transcript = main_transcript
        self._main_transcript_parent = None
        self._main_transcript_index = None
        layout_children = getattr(layout, "children", [])
        if not layout_children:
            return
        parent = layout_children[0]
        for index, child in enumerate(getattr(parent, "children", [])):
            if child is main_transcript:
                self._main_transcript_parent = parent
                self._main_transcript_index = index
                break
        # A new layout shows the view navigation is on, not always main.
        self._switch_transcript()

    @property
    def viewed_transcript(self) -> Any:
        if self._external_view_transcript is not None:
            return self._external_view_transcript
        if self.child_view_active:
            return self.transcript_control.transcript
        return self._main_transcript_widget

    def show_external_view(self, container: Any, transcript: Any) -> None:
        self.transcript_control.cancel_finder_return()
        self._external_view_container = container
        self._external_view_transcript = transcript
        self._switch_transcript()

    def clear_external_view(self) -> None:
        self.transcript_control.cancel_finder_return()
        self._external_view_container = None
        self._external_view_transcript = None
        self._switch_transcript()

    def _switch_transcript(self) -> None:
        if on_view_change := getattr(self, "_on_view_change", None):
            on_view_change()
        if self._transcript_layout is None:
            return
        replacement = (
            self._external_view_container
            if self._external_view_container is not None
            else self.view_container if self.child_view_active else self._main_transcript
        )
        if self._main_transcript_parent is not None and self._main_transcript_index is not None:
            self._main_transcript_parent.children[self._main_transcript_index] = replacement
        else:
            self._transcript_layout.children[0] = replacement

    _path_signature = staticmethod(agent_path_signature)

    def _agent_tree_signature(self) -> tuple[object, ...]:
        running = (
            entry.path for entry in self.entries
            if entry.state not in _TERMINAL_AGENT_STATES
            and (entry.path != self.root_path or self.child_view_active)
        )
        return agent_tree_signature(
            self.current_path, self.selected_index, running, self._path_signature
        )

    def _schedule_refresh(self, delay: float) -> None:
        if self._invalidate is None or self._refresh_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._refresh_handle = loop.call_later(delay, self._refresh_after_debounce)

    def request_refresh(self) -> None:
        """Re-arm discovery promptly after an event that can create a child."""

        if self._refresh_handle is not None:
            self._refresh_handle.cancel()
            self._refresh_handle = None
        self._schedule_refresh(0)

    def _refresh_after_debounce(self) -> None:
        self._refresh_handle = None
        if self._invalidate is None:
            return
        if self.refresh():
            self._invalidate()
        delay = (
            _AGENT_REFRESH_INTERVAL_SECONDS
            if any(
                entry.state not in _TERMINAL_AGENT_STATES
                for entry in self.entries
            )
            else _AGENT_IDLE_REFRESH_INTERVAL_SECONDS
        )
        self._schedule_refresh(delay)

    def refresh(self, *, force: bool = False) -> bool:
        """Refresh at most once per second unless fresh state is required."""

        now = _monotonic()
        elapsed = now - self._last_refresh_at
        if not force and elapsed < _AGENT_REFRESH_INTERVAL_SECONDS:
            self._schedule_refresh(_AGENT_REFRESH_INTERVAL_SECONDS - elapsed)
            self._resize_list_window()
            return False
        self._last_refresh_at = now
        if self.transcript_control._root_source is not None:
            return self._refresh_owned(now, force)
        todo_changed = (
            self._todo_control.request(self.current_path, self._invalidate)
            if self.child_view_active
            else False
        )
        signature = self._agent_tree_signature()
        if not self._tree_changed(signature, force):
            return todo_changed
        was_list_focused = bool(self.entries) and self.list_focused()
        selected_path = self.entries[self.selected_index].path if self.entries else None
        previous_index = self.selected_index
        fallback = registered_child_markers(self.current_path)
        known = {
            entry.path
            for entry in self.entries
            if entry.path.parent == self.current_path / "agents"
        }
        candidates = candidate_paths(
            signature, self._refresh_signature, fallback, known, force
        )
        children = self._children(self.current_path, fallback, candidates=candidates)
        at_root = self.current_path == self.root_path
        main_entry = (
            [self._main_entry()] if self._fork_main_path is not None and at_root else []
        )
        if at_root and not children and not main_entry:
            self.entries = []
        else:
            self.entries = [self._root_entry(), *main_entry, *children]
        if selected_path is not None:
            self.selected_index = next(
                (index for index, entry in enumerate(self.entries) if entry.path == selected_path),
                min(previous_index, max(0, len(self.entries) - 1)),
            )
        else:
            default_index = 1 if children else 0
            self.selected_index = min(
                max(previous_index, default_index),
                max(0, len(self.entries) - 1),
            )
        self._resize_list_window()
        # Keep the pre-read signature: mutations during _children() must be
        # visible to the next refresh rather than being paired with stale data.
        self._refresh_signature = signature
        if was_list_focused and not self.entries:
            self.focus_composer()
        return True

    def _tree_changed(self, signature: tuple[object, ...], force: bool) -> bool:
        return force or signature != self._refresh_signature

    def _refresh_owned(self, now: float, force: bool) -> bool:
        """Sync the owned view; the root list re-reads only when its tree changed.

        A started sync publishes and invalidates from its own task, so only a
        synchronous todo change asks the caller to repaint.
        """

        at_root = not self.child_view_active
        signature = self._agent_tree_signature() if at_root else None
        if (
            signature is not None
            and not self._tree_changed(signature, force)
            # A periodic re-read bounds any change the stat signature cannot see.
            and now - self._reconciled_at < _AGENT_RECONCILE_INTERVAL_SECONDS
        ):
            self._resize_list_window()
            return False
        started = self.transcript_control.request_sync(self.current_path, self._invalidate)
        if signature is not None and started:
            # The pre-read signature: a change during the read shows at the next tick.
            self._refresh_signature = signature
            self._reconciled_at = now
        todo_changed = (
            self._todo_control.request(self.current_path, self._invalidate)
            if self.child_view_active
            else False
        )
        self._resize_list_window()
        return todo_changed

    def _resize_list_window(self) -> None:
        list_height = min(self.list_height, MAX_AGENT_LIST_ROWS)
        self.list_window.height = Dimension(
            min=list_height,
            preferred=list_height,
            max=MAX_AGENT_LIST_ROWS,
        )

    def _children(
        self, path: Path, fallback: dict[Path, dict[str, Any]], *,
        candidates: set[Path] | None = None,
    ) -> list[AgentEntry]:
        children = agent_child_paths(path, candidates)
        entries: list[AgentEntry] = []
        for child in children:
            metadata = self._cached_agent_metadata(child, fallback.get(child))
            entries.append(
                AgentEntry(
                    child,
                    str(metadata.get("description") or f"child {child.name}"),
                    str(metadata.get("agent_type") or "child"),
                    str(metadata.get("state") or "running"),
                )
            )
        candidate_set = set(children)
        self._metadata_cache = {
            child: cached
            for child, cached in self._metadata_cache.items()
            if child == self.root_path or child in candidate_set
        }
        return [
            entry for entry in entries if entry.state not in _TERMINAL_AGENT_STATES
        ]

    def _cached_agent_metadata(
        self, path: Path, fallback: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        lifecycle_path = path / "agent_lifecycle.json"
        try:
            stat = lifecycle_path.stat()
            key: tuple[object, ...] = (1, stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except OSError:
            # No lifecycle yet: the parent's marker, written later, supplies the label.
            try:
                stat = (path / "session_state.json").stat()
                key = (0, stat.st_mtime_ns, stat.st_size, stat.st_ino, fallback)
            except OSError:
                key = (0, 0, 0, 0, fallback)
        cached = self._metadata_cache.get(path)
        if cached is None or cached[0] != key:
            cached = (key, _durable_agent_metadata(path, fallback))
            self._metadata_cache[path] = cached
        return overlay_agent_progress(cached[1], live_agent_lifecycle(lifecycle_path))

    def _root_entry(self, metadata: dict[str, Any] | None = None) -> AgentEntry:
        if metadata is None:
            metadata = self._cached_agent_metadata(self.root_path)
        forked = self._fork_title is not None
        # A root has no lifecycle of its own: its live state comes from entry_state.
        return AgentEntry(
            self.root_path,
            f"discussion: {self._fork_title}" if forked else "main",
            str(metadata.get("agent_type") or ""),
            str(metadata.get("state") or ""),
        )

    def _main_entry(self) -> AgentEntry:
        assert self._fork_main_path is not None
        return AgentEntry(self._fork_main_path, "(main)", "orchestrator", "running")

    def set_fork_context(
        self, *, title: str, main_path: Path, on_return: Callable[[], None]
    ) -> None:
        """Teach the view that this session is a discussion fork of ``main_path``."""
        self._fork_title = title
        self._fork_main_path = main_path
        self._on_return_to_main = on_return
        self.refresh(force=True)

    def focus_composer(self) -> None:
        if self._layout is not None and self._composer_buffer is not None:
            self._layout.focus(self._composer_buffer)

    def list_focused(self) -> bool:
        return self._layout is not None and self._layout.has_focus(self.list_window)

    def focus_list(self) -> None:
        self.transcript_control.capture_root_view()
        if self.list_visible and self._layout is not None:
            self._layout.focus(self.list_window)
        else:
            self.focus_composer()
        self.refresh(force=True)
        self.selected_index = min(1, max(0, len(self.entries) - 1))

    def list_back(self) -> None:
        self.back_to_parent()

    def exit_navigation(self) -> None:
        if self.current_path == self.root_path:
            self.focus_composer()
            return
        self.transcript_control.activate(self.root_path)

    def focus_child_list(self) -> None:
        if self.list_visible and self._layout is not None:
            self._layout.focus(self.list_window)
        self.refresh(force=True)

    def move_selection(self, amount: int) -> None:
        if self.entries:  # The ends stop the selection; it does not wrap around.
            self.selected_index = max(0, min(self.selected_index + amount, len(self.entries) - 1))

    def open_selected(self) -> asyncio.Task[None] | None:
        if not self.entries:
            return None
        entry = self.entries[self.selected_index]
        if (
            self._fork_main_path is not None
            and entry.path == self._fork_main_path
            and self._on_return_to_main is not None
        ):
            self._on_return_to_main()
            return None
        if entry.path == self.current_path:
            self.focus_composer()
            return None
        if entry.path == self.root_path:
            self.exit_navigation()
            return None
        task = self.transcript_control.activate(entry.path)
        if task is None:
            self._todo_control.request(self.current_path, self._invalidate)
        return task

    def back_to_parent(self) -> None:
        if not self.child_view_active:
            self.focus_composer()
            return
        self._leave_current_view()

    def _leave_current_view(self) -> None:
        self.transcript_control.activate(self._path_stack[-2])

    def _begin_view_transition(self, generation: int) -> None:
        focused = self._layout.current_window if self._layout is not None else None
        self._navigation_generation = generation
        self._navigation_snapshot = _NavigationSnapshot(
            self.current_path,
            tuple(self._path_stack),
            tuple(self._breadcrumb_labels),
            tuple(self.entries),
            self.selected_index,
            focused,
            self._terminal_error_message,
        )

    def _rollback_view_transition(self, generation: int) -> None:
        if self._navigation_generation != generation:
            return
        snapshot = self._navigation_snapshot
        self._navigation_generation = None
        self._navigation_snapshot = None
        # The rolled-back read published nothing; the next tick must read again.
        self._refresh_signature = None
        if snapshot is None:
            return
        self.current_path = snapshot.current_path
        self._path_stack = list(snapshot.path_stack)
        self._breadcrumb_labels = list(snapshot.breadcrumb_labels)
        self._terminal_error_message = snapshot.terminal_error_message
        self.entries = list(snapshot.entries)
        self.selected_index = snapshot.selected_index
        self._resize_list_window()
        self._switch_transcript()
        if self._layout is not None and snapshot.focused is not None:
            self._layout.focus(snapshot.focused)

    def _finish_view_transition(self, generation: int) -> None:
        if self._navigation_generation != generation:
            return
        snapshot = self._navigation_snapshot
        self._navigation_generation = None
        self._navigation_snapshot = None
        if snapshot is not None and snapshot.current_path != self.current_path:
            self._todo_control.clear(self._invalidate)
            if self.child_view_active:
                self._todo_control.request(self.current_path, self._invalidate)

    def _prepare_view_path(self, path: Path) -> _PreparedNavigation:
        """Read one target's child discovery and metadata off the TUI loop."""

        fallback = registered_child_markers(path)
        children = []
        for child in agent_child_paths(path, None):
            metadata = _agent_metadata(child, fallback.get(child))
            entry = AgentEntry(
                child,
                str(metadata.get("description") or f"child {child.name}"),
                str(metadata.get("agent_type") or "child"),
                str(metadata.get("state") or "running"),
            )
            if entry.state not in _TERMINAL_AGENT_STATES:
                children.append(entry)
        entries = [self._root_entry(_agent_metadata(self.root_path))]
        if path == self.root_path and self._fork_main_path is not None:
            entries.append(self._main_entry())
        entries.extend(children)
        if path == self.root_path and not children and len(entries) == 1:
            entries.clear()
        metadata = _durable_agent_metadata(path) if path != self.root_path else {}
        model = child_model_label(metadata) if metadata else None
        return _PreparedNavigation(tuple(entries), child_breadcrumb_failure(metadata), model)

    def _commit_view_path(
        self, path: Path, prepared: _PreparedNavigation, generation: int
    ) -> bool:
        """Claim and publish prepared navigation state without filesystem access."""

        if self._navigation_generation != generation:
            return False
        previous = self.current_path
        previous_index = self.selected_index
        if path in self._path_stack:
            index = self._path_stack.index(path)
            self._path_stack = self._path_stack[: index + 1]
            self._breadcrumb_labels = self._breadcrumb_labels[: index + 1]
        else:
            label = next(
                (entry.label for entry in self.entries if entry.path == path),
                path.name,
            )
            self._path_stack.append(path)
            self._breadcrumb_labels.append(label)
        if prepared.model is not None:
            self._breadcrumb_labels[-1] = self._breadcrumb_labels[-1].partition(" · model: ")[0] + f" · model: {prepared.model}"
        # A refresh keeps the selected row; a return to root selects the child left.
        selected = (
            self.entries[previous_index].path
            if path == previous and previous_index < len(self.entries)
            else previous
        )
        self.current_path = path
        self.entries = list(prepared.entries)
        self._terminal_error_message = prepared.terminal_error_message
        if path == self.root_path or path == previous:
            self.selected_index = next(
                (
                    index
                    for index, entry in enumerate(self.entries)
                    if entry.path == selected
                ),
                min(previous_index, max(0, len(self.entries) - 1))
                if path == previous
                else 0,
            )
        else:
            self.selected_index = min(
                previous_index, max(0, len(self.entries) - 1)
            )
        self._resize_list_window()
        if path != previous:
            self._refresh_signature = None
        self._switch_transcript()
        if path == previous:
            # A refresh of the same view keeps the user's focus.
            if self.list_focused() and not self.entries:
                self.focus_composer()
        elif self.child_view_active and self._layout is not None:
            self._layout.focus(self.transcript_window)
        else:
            self.focus_composer()
        return True

    def child_scroll(self, amount: int) -> None:
        self.transcript_control.scroll(amount)

    def child_half_page(self, amount: int) -> None:
        self.transcript_control.half_page(amount)

    def child_top(self) -> None:
        self.transcript_control.top()

    def child_bottom(self) -> None:
        self.transcript_control.bottom()
