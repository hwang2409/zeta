"""Transcript presentation for the full-screen terminal UI."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.live import Live
from rich.padding import Padding
from rich.text import Text

from ...agent.child_stream import subscribe_child_stream
from ...core.agent_progress import register_child_run_sink
from ...protocol.types import StreamEvent, StreamEventType
from .. import theme
from ..cards.agent_message import (
    AgentIdentityIndex,
    ChildSuspensionPresentation,
    child_suspension_presentation,
    render_child_suspension_message,
)
from ..cards.agent_sync import refresh_agent_cards
from ..cards.base import compact_tool_card
from ..layout import CONTENT_MARGIN
from ..render import render_event
from .transcript import (
    ToolLifecycleKey,
    TranscriptWidget,
    _event_tool_lifecycle_key,
    _StreamingText,
    _ToolUnit,
    _TranscriptUnit,
)

if TYPE_CHECKING:
    from ..root_notices import RootNoticeRows


@dataclass(frozen=True)
class ToolEventPresentation:
    visible_output: bool = False
    stop_after_tool: bool = False


@dataclass
class _SuspensionNotice:
    event: StreamEvent
    card: RenderableType
    revision: int = 0

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield self.card


def _preview(method):
    @wraps(method)
    def paint(self, *args, **kwargs):
        return self._paint_preview(lambda: method(self, *args, **kwargs))

    return paint


class TranscriptPresenter:
    """Own transcript output and tool-card presentation for the TUI."""

    def __init__(
        self,
        transcript: TranscriptWidget,
        console: Console,
        full_screen_active: Callable[[], bool],
        print_callback: Callable[[RenderableType | None], None],
        agent_markers: Callable[[], dict[str, dict[str, object]]] | None = None,
        *,
        root_rows: RootNoticeRows | None = None,
    ) -> None:
        self.transcript = transcript
        self.console = console
        self._full_screen_active = full_screen_active
        self._print_callback = print_callback
        self._root_rows = root_rows
        self._agent_identities = AgentIdentityIndex(agent_markers)
        self._printed_units = False
        self._active_tool_calls: set[ToolLifecycleKey] = set()
        self._background_tool_ids: set[ToolLifecycleKey] = set()
        self._pending_tool_renders: list[RenderableType] = []
        self._tool_region_units: dict[ToolLifecycleKey, _ToolUnit] = {}
        self._tool_region: Live | None = None
        self._thinking_live: Live | None = None
        self._thinking_stream: _StreamingText | None = None
        self._thinking_unit: _TranscriptUnit | None = None
        self._assistant_live: Live | None = None
        self._assistant_stream: _StreamingText | None = None
        self._assistant_unit: _TranscriptUnit | None = None
        self._assistant_message_units: list[_TranscriptUnit] = []
        self._assistant_message_region: list[_TranscriptUnit] = []
        self._suspension_notices: dict[str, list[_SuspensionNotice]] = {}
        self._suspension_presentations: dict[str, ChildSuspensionPresentation] = {}

    @property
    def tool_region(self) -> Live | None:
        return self._tool_region

    @property
    def has_active_agent(self) -> bool:
        return self.transcript.has_active_agent or any(
            unit.active_card for unit in self._tool_region_units.values()
        )

    @_preview
    def append_blank(self) -> None:
        self.transcript.append_blank()

    def print(self, renderable: RenderableType | None) -> None:
        if renderable is not None:
            self._emit(renderable, lambda: self._print_callback(renderable), blank_before=None)

    def _emit(self, row, paint, *, entry_id=None, blank_before=False):
        if self._root_rows is None:
            return paint()
        return self._root_rows.emit(row, entry_id=entry_id, blank_before=blank_before, paint=paint)

    def print_unit(
        self,
        renderable: RenderableType | None,
        *,
        user: bool = False,
        blank_before: bool = False,
        entry_id: str | None = None,
    ) -> _TranscriptUnit | None:
        if renderable is None:
            return None
        return self._emit(
            renderable, lambda: self._paint_unit(renderable, user=user, blank_before=blank_before),
            blank_before=blank_before, entry_id=entry_id,
        )

    def _paint_unit(
        self, renderable: RenderableType, *, user: bool = False, blank_before: bool = False,
    ) -> _TranscriptUnit | None:
        if self._printed_units:
            if self._full_screen_active():
                if not blank_before or not (
                    self.transcript._units
                    and self.transcript._units[-1] is not None
                    and self.transcript._units[-1].value is None
                ):
                    self.transcript.append_blank()
            else:
                self.console.print()
        self._print_callback(renderable)
        self._printed_units = True
        if self._full_screen_active() and self.transcript._units:
            unit = self.transcript._units[-1]
            if user:
                self.transcript.mark_user(unit)
            return unit
        return None

    def print_user(self, renderable: RenderableType | None) -> None:
        # The submission echo precedes the store write; history owns the stored user row.
        if renderable is not None:
            self._paint_preview(lambda: self._paint_unit(renderable, user=True))

    def _paint_preview(self, paint):
        if self._root_rows is None:
            return paint()
        return self._root_rows.preview(paint)

    def _remember_assistant_region(self, unit_start: int) -> None:
        self._assistant_message_region.extend(self.transcript._units[unit_start:])

    @_preview
    def append_assistant(self, value: str) -> None:
        """Append a delta without rebuilding the active assistant renderable."""

        if self._assistant_stream is None:
            self._assistant_stream = _StreamingText(
                theme.BODY, palette_role="body"
            )
        self._assistant_stream.append(value)
        if self._full_screen_active():
            if self._assistant_unit is None:
                unit_start = len(self.transcript._units)
                self._assistant_unit = self.print_unit(self._assistant_stream)
                self._remember_assistant_region(unit_start)
                if self._assistant_unit is not None:
                    self._assistant_message_units.append(self._assistant_unit)
            else:
                self.transcript.touch(self._assistant_unit)
        else:
            self.update_assistant(self._assistant_stream)

    @_preview
    def update_assistant(self, rendered: RenderableType) -> None:
        """Replace the one mutable unit used by an in-flight assistant message."""

        if self._full_screen_active():
            if self._assistant_unit is None:
                unit_start = len(self.transcript._units)
                self._assistant_unit = self.print_unit(rendered)
                self._remember_assistant_region(unit_start)
                if self._assistant_unit is not None:
                    self._assistant_message_units.append(self._assistant_unit)
            else:
                self._assistant_unit = self.transcript.replace(
                    self._assistant_unit, rendered
                )
        else:
            if self._assistant_live is None:
                self._assistant_live = Live(
                    Padding(rendered, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN)),
                    console=self.console,
                    transient=True,
                    refresh_per_second=20,
                )
                self._assistant_live.start()
            else:
                self._assistant_live.update(
                    Padding(rendered, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN))
                )

    def finish_assistant(
        self, rendered: RenderableType, *, preserve_inline: bool = False,
        entry_id: str | None = None,
    ) -> None:
        if preserve_inline:
            self._emit(rendered, lambda: self._paint_assistant(rendered, preserve_inline=True), entry_id=entry_id)
        else:
            self._paint_preview(lambda: self._paint_assistant(rendered))

    def _paint_assistant(
        self,
        rendered: RenderableType,
        *,
        preserve_inline: bool = False,
    ) -> None:
        """Commit the completed assistant message into its existing unit."""

        if self._full_screen_active():
            if self._assistant_unit is None:
                self._assistant_unit = self._paint_unit(rendered)
            else:
                self._assistant_unit = self.transcript.replace(
                    self._assistant_unit, rendered
                )
        else:
            if self._assistant_live is not None:
                self._assistant_live.stop()
                self._assistant_live = None
            if preserve_inline:
                self._paint_unit(rendered)
        self._assistant_unit = None
        self._assistant_stream = None

    @_preview
    def finish_assistant_message(self, rendered: RenderableType | None) -> None:
        # MESSAGE_END finishes the preview before the runtime commits to history.
        self._paint_assistant_message(rendered)

    def _paint_assistant_message(self, rendered: RenderableType | None) -> None:
        """Render the complete assistant message in one transcript unit."""

        if self._full_screen_active():
            if rendered is not None:
                unit = next(
                    (
                        candidate
                        for candidate in self._assistant_message_units
                        if candidate in self.transcript._units
                    ),
                    None,
                )
                if unit is None:
                    unit = self._paint_unit(rendered)
                else:
                    unit = self.transcript.replace(unit, rendered)
                for candidate in self._assistant_message_units:
                    if candidate is not unit:
                        self.transcript.remove(candidate)
            else:
                for candidate in self._assistant_message_region:
                    self.transcript.remove(candidate)
        else:
            if self._assistant_live is not None:
                self._assistant_live.stop()
                self._assistant_live = None
            if rendered is not None:
                self._paint_unit(rendered)
        self._assistant_message_units.clear()
        self._assistant_message_region.clear()
        self._assistant_unit = None
        self._assistant_stream = None

    def reset_assistant_unit(self) -> None:
        self._assistant_unit = None
        self._assistant_stream = None

    def reset_assistant_message(self) -> None:
        """Forget ownership after a completed assistant message."""

        self._assistant_message_units.clear()
        self._assistant_message_region.clear()
        self.reset_assistant_unit()

    def discard_assistant_message(self) -> None:
        """Remove every visible unit owned by the current failed attempt."""

        if self._assistant_live is not None:
            self._assistant_live.update(Text(""))
            self._assistant_live.stop()
            self._assistant_live = None
        if self._thinking_live is not None:
            self._thinking_live.update(Text(""))
            self._thinking_live.stop()
            self._thinking_live = None
        for unit in tuple(self._assistant_message_region):
            self.transcript.remove(unit)
        self._thinking_unit = None
        self._thinking_stream = None
        self._assistant_message_units.clear()
        self._assistant_message_region.clear()
        self.reset_assistant_unit()
        self.discard_tool_region()

    @_preview
    def append_thinking(self, value: str) -> None:
        """Append a sanitized thinking delta without rebuilding prior text."""

        if self._thinking_stream is None:
            self._thinking_stream = _StreamingText(
                theme.THOUGHT, palette_role="thought"
            )
        self._thinking_stream.append(value)
        if self._full_screen_active():
            if self._thinking_unit is None:
                self.reset_assistant_unit()
                unit_start = len(self.transcript._units)
                self._thinking_unit = self.print_unit(self._thinking_stream)
                self._remember_assistant_region(unit_start)
            else:
                self.transcript.touch(self._thinking_unit)
        elif self._thinking_live is None:
            self.start_thinking(self._thinking_stream)
        else:
            self._thinking_live.update(
                Padding(self._thinking_stream, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN))
            )

    @_preview
    def start_thinking(self, rendered: RenderableType) -> None:
        self.reset_assistant_unit()
        if self._full_screen_active():
            unit_start = len(self.transcript._units)
            self._thinking_unit = self.print_unit(rendered)
            self._remember_assistant_region(unit_start)
        else:
            self._thinking_live = Live(
                Padding(rendered, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN)),
                console=self.console,
                transient=True,
                refresh_per_second=20,
            )
            self._thinking_live.start()

    @_preview
    def update_thinking(self, rendered: Text) -> None:
        if self._full_screen_active():
            if self._thinking_unit is None:
                unit_start = len(self.transcript._units)
                self._thinking_unit = self.print_unit(rendered)
                self._remember_assistant_region(unit_start)
            else:
                self._thinking_unit = self.transcript.replace(
                    self._thinking_unit, rendered
                )
        elif self._thinking_live is not None:
            self._thinking_live.update(
                Padding(rendered, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN))
            )

    def finish_thinking(self, rendered: Text) -> None:
        self._emit(rendered, lambda: self._paint_thinking(rendered))

    def _paint_thinking(self, rendered: Text) -> None:
        if self._full_screen_active():
            if self._thinking_unit is None:
                unit_start = len(self.transcript._units)
                self._thinking_unit = self._paint_unit(rendered)
                self._remember_assistant_region(unit_start)
            else:
                self._thinking_unit = self.transcript.replace(
                    self._thinking_unit, rendered
                )
            self._thinking_unit = None
            self._thinking_stream = None
        elif self._thinking_live is not None:
            self._thinking_live.stop()
            self._thinking_live = None
            self._paint_unit(rendered)
        self._thinking_stream = None
        self.reset_assistant_unit()

    def watch_child_activity(
        self, session_id: str, invalidate: Callable[[], None]
    ) -> Callable[[], None]:
        """Refresh visible child activity using the same feed as serve."""
        loop = asyncio.get_running_loop()
        watching = True

        def apply(run_id: str, row: dict[str, object]) -> None:
            if not watching:
                return
            notices = self._suspension_notices.get(run_id)
            previous = self._suspension_presentations.get(run_id)
            if previous is None and not notices and not (
                row.get("status") == "suspended"
                and row.get("suspension_reason") == "provider_unavailable"
            ):
                return
            presentation = child_suspension_presentation(row)
            if presentation == previous:
                return
            # Keep the latest copy even if delivery of the suspension notice trails recovery.
            self._suspension_presentations[run_id] = presentation
            if notices:
                for notice in notices:
                    notice.card = render_child_suspension_message(
                        notice.event, self._agent_identities, presentation
                    )
                    notice.revision += 1
                    self.transcript.touch_renderable(notice)
                invalidate()

        def sink(
            kind: str, run_id: str, row: dict[str, object], _number: int, _store: object
        ) -> None:
            if kind != "started" and row.get("session_id") == session_id:
                loop.call_soon_threadsafe(apply, run_id, row)

        def refresh() -> None:
            if watching:
                invalidate()

        def stream(run_id: str, _event: StreamEvent, _delta: str) -> None:
            if run_id.startswith(session_id + ":"):
                loop.call_soon_threadsafe(refresh)

        unregister = register_child_run_sink(sink)
        unsubscribe = subscribe_child_stream(stream)

        def stop() -> None:
            nonlocal watching
            watching = False
            unsubscribe()
            unregister()
            self._suspension_presentations.clear()
            self._suspension_notices.clear()

        return stop

    def render_event(self, event: StreamEvent) -> RenderableType | None:
        self._agent_identities.observe(event)
        run_id = (
            event.data.get("child_instance_id")
            if event.type is StreamEventType.AGENT_NOTIFICATION
            and event.data.get("kind") == "child_suspended"
            else None
        )
        presentation = (
            self._suspension_presentations.get(run_id) if isinstance(run_id, str) else None
        )
        rendered = (
            render_child_suspension_message(event, self._agent_identities, presentation)
            if presentation is not None else render_event(event, self._agent_identities)
        )
        if isinstance(run_id, str) and rendered is not None:
            notice = _SuspensionNotice(event, rendered)
            self._suspension_notices.setdefault(run_id, []).append(notice)
            return notice
        return rendered

    @_preview
    def update_tool_region(self, event: StreamEvent) -> bool:
        rendered = self.render_event(event)
        if not isinstance(rendered, Text):
            return False
        if self._full_screen_active():
            lifecycle_key = _event_tool_lifecycle_key(event)
            if event.tool_call is not None and lifecycle_key is not None:
                self.transcript.update_tool(lifecycle_key, rendered, event)
            return bool(event.delta and event.delta.strip())
        call = event.tool_call
        lifecycle_key = _event_tool_lifecycle_key(event)
        if (
            call is not None
            and lifecycle_key is not None
            and lifecycle_key not in self._tool_region_units
        ):
            self._tool_region_units[lifecycle_key] = _ToolUnit(call, rendered, event)
        unit = (
            self._tool_region_units.get(lifecycle_key)
            if lifecycle_key is not None
            else None
        )
        if unit is None:
            return False
        if self._tool_region is None:
            self._tool_region = Live(
                self._tool_region_renderable(),
                console=self.console,
                transient=True,
                refresh_per_second=20,
            )
        unit.update(rendered, event)
        self._tool_region.update(self._tool_region_renderable())
        return bool(event.delta and event.delta.strip())

    def _tool_region_renderable(self) -> Padding | Group:
        renderables = [unit.renderable for unit in self._tool_region_units.values()]
        content: RenderableType = (
            Group(*renderables) if len(renderables) > 1 else renderables[0]
        )
        return Padding(content, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN))

    def refresh_active_agents(self) -> None:
        """Refresh elapsed time without adding child events to the parent store."""

        self.transcript.refresh_active_agents()
        if self._tool_region is not None:
            for unit in self._tool_region_units.values():
                unit.refresh()
            self._tool_region.update(self._tool_region_renderable())

    async def refresh_active_agent_transcripts(self) -> None:
        """Refresh expanded child transcript tails outside the UI loop."""

        await self.transcript.refresh_agent_transcripts()
        if self._tool_region is not None:
            units = list(self._tool_region_units.values())
            refreshed = await refresh_agent_cards(unit.card for unit in units)
            for unit, changed in zip(units, refreshed):
                if changed:
                    unit.refresh()
            if any(refreshed):
                self._tool_region.update(self._tool_region_renderable())

    def handle_tool_event(
        self,
        event: StreamEvent,
        *,
        aborted: bool,
        entry_id: str | None = None,
    ) -> ToolEventPresentation | None:
        if event.type is StreamEventType.TOOL_EXECUTION_START:
            return self._start_tool(event)
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            return ToolEventPresentation(visible_output=bool(self.update_tool_region(event)))
        if event.type is not StreamEventType.TOOL_EXECUTION_END:
            return None
        rendered = self.render_event(event)
        presentation = self._emit(
            rendered, lambda: self._finish_tool(event, rendered, aborted=aborted),
            entry_id=entry_id,
        )
        return presentation or ToolEventPresentation(
            visible_output=rendered is not None, stop_after_tool=aborted,
        )

    @_preview
    def _start_tool(self, event: StreamEvent) -> ToolEventPresentation:
        self.reset_assistant_unit()
        lifecycle_key = _event_tool_lifecycle_key(event)
        if lifecycle_key is not None:
            self._active_tool_calls.add(lifecycle_key)
        rendered = self.render_event(event)
        if rendered is None:
            return ToolEventPresentation()
        if self._full_screen_active() and event.tool_call is not None:
            if self._printed_units:
                self.append_blank()
            self.transcript.start_tool(
                event.tool_call.id,
                event.tool_call,
                rendered,
                event,
            )
            self._printed_units = True
        else:
            self.print_unit(rendered)
        if (
            not self._full_screen_active()
            and event.tool_call is not None
            and lifecycle_key is not None
        ):
            self._tool_region_units[lifecycle_key] = _ToolUnit(
                event.tool_call, rendered, event
            )
        return ToolEventPresentation(visible_output=True)

    def _finish_tool(
        self, event: StreamEvent, rendered: RenderableType | None, *, aborted: bool,
    ) -> ToolEventPresentation:
        structured = (
            event.tool_result.structured_content
            if event.tool_result is not None
            else None
        )
        is_background_start = (
            structured is not None and structured.get("status") == "running"
        )
        if event.tool_call is not None:
            lifecycle_key = _event_tool_lifecycle_key(event)
            if lifecycle_key is not None:
                self._active_tool_calls.discard(lifecycle_key)
            if is_background_start:
                if lifecycle_key is not None:
                    self._background_tool_ids.add(lifecycle_key)
                if self._full_screen_active() and lifecycle_key is not None:
                    self.transcript.mark_tool_background(lifecycle_key)
                path = structured.get("child_session_path") if structured else None
                if isinstance(path, str) and path:
                    if self._full_screen_active():
                        if lifecycle_key is not None:
                            self.transcript.set_tool_child_session_path(
                                lifecycle_key, path
                            )
                    else:
                        unit = self._tool_region_units.get(lifecycle_key)
                        if unit is not None:
                            unit.card.set_child_session_path(path)
                return ToolEventPresentation(visible_output=True)
        if not self._full_screen_active() and event.tool_call is not None:
            lifecycle_key = _event_tool_lifecycle_key(event)
            unit = self._tool_region_units.get(lifecycle_key)
            if unit is not None and rendered is not None:
                unit.finish(
                    rendered,
                    event,
                    compact=event.tool_call.name == "code",
                    on_final_tail=lambda: self._tool_region.update(
                        self._tool_region_renderable()
                    ) if self._tool_region is not None else None,
                )
                rendered = unit.renderable
        if rendered is not None:
            if self._full_screen_active() and event.tool_call is not None:
                lifecycle_key = _event_tool_lifecycle_key(event)
                if lifecycle_key is not None:
                    self.transcript.finish_tool(lifecycle_key, rendered, event)
            else:
                self._pending_tool_renders.append(rendered)
        if event.tool_call is not None:
            lifecycle_key = _event_tool_lifecycle_key(event)
            if lifecycle_key is not None:
                self._background_tool_ids.discard(lifecycle_key)
        if not self._active_tool_calls:
            self.commit_tool_region()
        return ToolEventPresentation(
            visible_output=rendered is not None,
            stop_after_tool=aborted,
        )

    @_preview
    def replay_tool_result(self, event: StreamEvent) -> None:
        """Render a persisted tool result with the live card lifecycle."""


        call = event.tool_call
        if not self._full_screen_active():
            rendered = self.render_event(event)
            if rendered is not None and call is not None and call.name == "code":
                rendered = compact_tool_card(rendered)
            self.print_unit(rendered)
            return
        if call is None:
            self.print_unit(self.render_event(event))
            return
        start_event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=call,
            data=event.data,
        )
        lifecycle_key = _event_tool_lifecycle_key(event)
        if lifecycle_key not in self.transcript._tools:
            self.replay_tool_start(start_event)
        rendered = self.render_event(event)
        if rendered is not None:
            self.transcript.finish_tool(call.id, rendered, event)

    @_preview
    def replay_tool_start(self, event: StreamEvent) -> None:
        """Render a persisted tool start without marking it as live."""


        call = event.tool_call
        if call is None:
            return
        rendered = self.render_event(event)
        if rendered is None:
            return
        if not self._full_screen_active():
            self.print_unit(rendered)
            return
        if self._printed_units:
            self.append_blank()
        self.transcript.start_tool(call.id, call, rendered, event)
        self._printed_units = True

    def commit_tool_region(self) -> None:
        final_renders = self._pending_tool_renders
        self._pending_tool_renders = []
        if self._tool_region is not None:
            self._tool_region_units = {
                call_id: unit
                for call_id, unit in self._tool_region_units.items()
                if call_id in self._background_tool_ids
            }
            if self._background_tool_ids:
                self._tool_region.update(self._tool_region_renderable())
            else:
                if final_renders:
                    self._tool_region.update(Group(*final_renders))
                self._tool_region.stop()
                self._tool_region = None
        else:
            self._tool_region_units = {
                call_id: unit
                for call_id, unit in self._tool_region_units.items()
                if call_id in self._background_tool_ids
            }
        for rendered in final_renders:
            self.print(rendered)
        self.reset_assistant_unit()

    def discard_tool_region(self) -> None:
        self._pending_tool_renders.clear()
        if self._full_screen_active():
            self.transcript.discard_tools()
        if self._tool_region is not None:
            self._tool_region_units = {
                call_id: unit
                for call_id, unit in self._tool_region_units.items()
                if call_id in self._background_tool_ids
            }
            if not self._background_tool_ids:
                self._tool_region.stop()
                self._tool_region = None
        else:
            self._tool_region_units = {
                call_id: unit
                for call_id, unit in self._tool_region_units.items()
                if call_id in self._background_tool_ids
            }

    def clear_active_tool_calls(self) -> None:
        self._active_tool_calls.clear()

    def clear(self) -> None:
        """Reset presentation state before rebuilding the transcript."""

        self._tool_region = None
        self._tool_region_units.clear()
        self._pending_tool_renders.clear()
        self._active_tool_calls.clear()
        self._thinking_live = None
        self._assistant_live = None
        self._thinking_unit = None
        self._assistant_unit = None
        self._assistant_message_units.clear()
        self._assistant_message_region.clear()
        self._printed_units = False
        self.transcript.clear()
