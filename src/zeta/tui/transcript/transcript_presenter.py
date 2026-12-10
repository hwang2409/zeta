"""Transcript presentation for the full-screen terminal UI."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.padding import Padding
from rich.text import Text

from ...agent.child_stream import (
    subscribe_child_stream,
    subscribe_child_transcript_commits,
)
from ...protocol.types import StreamEvent, StreamEventType
from .. import theme
from ..cards.agent import is_background_agent_start
from ..cards.agent_message import AgentIdentityIndex
from ..cards.agent_sync import refresh_agent_cards
from ..layout import CONTENT_MARGIN
from ..render import NotificationDisposition, project_agent_notification, render_event
from .transcript import (
    ToolLifecycleKey,
    TranscriptWidget,
    _event_tool_lifecycle_key,
    _StreamingText,
    _tool_lifecycle_key,
    _ToolUnit,
    _TranscriptUnit,
)


@dataclass(frozen=True)
class ToolEventPresentation:
    visible_output: bool = False
    stop_after_tool: bool = False


class TranscriptPresenter:
    """Own transcript output and tool-card presentation for the TUI."""

    def __init__(
        self,
        transcript: TranscriptWidget,
        console: Console,
        full_screen_active: Callable[[], bool],
        print_callback: Callable[[RenderableType | None], None],
        agent_markers: Callable[[], dict[str, dict[str, object]]] | None = None,
    ) -> None:
        self.transcript = transcript
        self.console = console
        self._full_screen_active = full_screen_active
        self._print_callback = print_callback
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
        # The pager row keeps the stream a thought printed; a repaint shows its
        # finished form again. An entry lives as long as the row does.
        self._finished_thoughts: weakref.WeakKeyDictionary[
            _StreamingText, RenderableType
        ] = weakref.WeakKeyDictionary()
        self._assistant_live: Live | None = None
        self._assistant_stream: _StreamingText | None = None
        self._assistant_unit: _TranscriptUnit | None = None
        self._assistant_message_units: list[_TranscriptUnit] = []
        # What each message unit printed: a repaint shows that again in a new unit.
        self._assistant_message_printed: list[RenderableType] = []
        self._assistant_message_region: list[_TranscriptUnit] = []

    @property
    def tool_region(self) -> Live | None:
        return self._tool_region

    @property
    def has_active_agent(self) -> bool:
        return self.transcript.has_active_agent or any(
            unit.active_card for unit in self._tool_region_units.values()
        )

    def _append(self, renderable: RenderableType) -> None:
        self.transcript.append(renderable)

    def append_blank(self) -> None:
        self.transcript.append_blank()

    def print(self, renderable: RenderableType | None) -> None:
        if renderable is None:
            return
        self._print_callback(renderable)

    def print_unit(
        self,
        renderable: RenderableType | None,
        *,
        user: bool = False,
        blank_before: bool = False,
    ) -> _TranscriptUnit | None:
        if renderable is None:
            return None
        if self._printed_units:
            if self._full_screen_active():
                if not blank_before or not (
                    self.transcript._units
                    and self.transcript._units[-1] is not None
                    and self.transcript._units[-1].value is None
                ):
                    self.append_blank()
            else:
                self.console.print()
        self.print(renderable)
        self._printed_units = True
        if self._full_screen_active() and self.transcript._units:
            unit = self.transcript._units[-1]
            if user:
                self.transcript.mark_user(unit)
            return unit
        return None

    def print_user(self, renderable: RenderableType | None) -> None:
        self.print_unit(renderable, user=True)

    def _remember_assistant_region(self, unit_start: int) -> None:
        self._assistant_message_region.extend(self.transcript._units[unit_start:])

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
                    self._assistant_message_printed.append(self._assistant_stream)
            else:
                self.transcript.touch(self._assistant_unit)
        else:
            self.update_assistant(self._assistant_stream)

    def update_assistant(self, rendered: RenderableType) -> None:
        """Replace the one mutable unit used by an in-flight assistant message."""

        if self._full_screen_active():
            if self._assistant_unit is None:
                unit_start = len(self.transcript._units)
                self._assistant_unit = self.print_unit(rendered)
                self._remember_assistant_region(unit_start)
                if self._assistant_unit is not None:
                    self._assistant_message_units.append(self._assistant_unit)
                    self._assistant_message_printed.append(rendered)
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
        self,
        rendered: RenderableType,
        *,
        preserve_inline: bool = False,
    ) -> None:
        """Commit the completed assistant message into its existing unit."""

        if self._full_screen_active():
            if self._assistant_unit is None:
                self._assistant_unit = self.print_unit(rendered)
            else:
                self._assistant_unit = self.transcript.replace(
                    self._assistant_unit, rendered
                )
        else:
            if self._assistant_live is not None:
                self._assistant_live.stop()
                self._assistant_live = None
            if preserve_inline:
                self.print_unit(rendered)
        self._assistant_unit = None
        self._assistant_stream = None

    def finish_assistant_message(self, rendered: RenderableType | None) -> None:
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
                    unit = self.print_unit(rendered)
                else:
                    unit = self.transcript.replace(unit, rendered)
                for candidate in self._assistant_message_units:
                    if candidate is not unit:
                        self.transcript.remove(candidate)
            else:
                self._drop_textless_message_rows()
        else:
            if self._assistant_live is not None:
                self._assistant_live.stop()
                self._assistant_live = None
            if rendered is not None:
                self.print_unit(rendered)
        self._assistant_message_units.clear()
        self._assistant_message_printed.clear()
        self._assistant_message_region.clear()
        self._assistant_unit = None
        self._assistant_stream = None

    def _drop_textless_message_rows(self) -> None:
        """Drop the streamed rows of a message with no text.

        A finished thought stays, with the blank row before it: its stored row paints it.
        """

        region = self._assistant_message_region
        finished = tuple(self._finished_thoughts.values())

        def thought(unit: _TranscriptUnit | None) -> bool:
            return unit is not None and any(unit.value is value for value in finished)

        for candidate, after in zip(region, [*region[1:], None], strict=False):
            blank = candidate is not None and candidate.value is None
            if not (thought(candidate) or (blank and thought(after))):
                self.transcript.remove(candidate)

    @property
    def answer_rows(self) -> tuple[RenderableType, ...]:
        """What the in-flight assistant message printed: its text, no thought or tool rows."""

        return tuple(self._assistant_message_printed)

    @property
    def thought_rows(self) -> dict[_StreamingText, RenderableType]:
        """The finished thoughts whose rows are still printed, and what each shows."""

        return dict(self._finished_thoughts)

    def adopt_repainted_unit(self, unit: _TranscriptUnit) -> None:
        """After a repaint, the message still in flight owns the rows showing it again."""

        if isinstance(unit.value, _StreamingText) and unit.value in self._finished_thoughts:
            self.transcript.replace(unit, self._finished_thoughts[unit.value])
        elif unit.value is not None and unit.value is self._thinking_stream:
            self._thinking_unit = unit
            self._assistant_message_region.append(unit)
        elif any(unit.value is printed for printed in self._assistant_message_printed):
            self._assistant_message_units.append(unit)
            self._assistant_message_region.append(unit)
            if unit.value is self._assistant_stream:
                self._assistant_unit = unit

    def reset_assistant_unit(self) -> None:
        self._assistant_unit = None
        self._assistant_stream = None

    def reset_assistant_message(self) -> None:
        """Forget ownership after a completed assistant message."""

        self._assistant_message_units.clear()
        self._assistant_message_printed.clear()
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
        self._assistant_message_printed.clear()
        self._assistant_message_region.clear()
        self.reset_assistant_unit()
        self.discard_tool_region()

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

    def finish_thinking(self, rendered: RenderableType) -> None:
        if self._full_screen_active():
            if self._thinking_stream is not None:
                self._finished_thoughts[self._thinking_stream] = rendered
            if self._thinking_unit is None:
                unit_start = len(self.transcript._units)
                self._thinking_unit = self.print_unit(rendered)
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
            self.print_unit(rendered)
        self._thinking_stream = None
        self.reset_assistant_unit()

    def watch_child_activity(
        self, session_id: str, invalidate: Callable[[], None]
    ) -> Callable[[], None]:
        """Refresh visible child activity and committed transcript tails."""
        loop = asyncio.get_running_loop()
        watching = True

        def refresh() -> None:
            if watching:
                invalidate()

        def stream(run_id: str, _event: StreamEvent, _delta: str) -> None:
            if run_id.startswith(session_id + ":"):
                loop.call_soon_threadsafe(refresh)

        def refresh_committed(path: Path) -> None:
            if watching:
                self.transcript.request_child_tail(path)

        def committed(run_id: str, path: Path) -> None:
            if run_id.startswith(session_id + ":"):
                loop.call_soon_threadsafe(refresh_committed, path)

        self.transcript.invalidate_child_tails = invalidate
        unsubscribe = subscribe_child_stream(stream)
        unsubscribe_commits = subscribe_child_transcript_commits(committed)

        def stop() -> None:
            nonlocal watching
            watching = False
            self.transcript.invalidate_child_tails = None
            unsubscribe_commits()
            unsubscribe()

        return stop

    def project_agent_notification(
        self, event: StreamEvent
    ) -> RenderableType | NotificationDisposition | None:
        self._agent_identities.observe(event)
        # Scrollback prints the card only into an erasable live region: keep the box there.
        cards_for = self.transcript.card_units_for if self._full_screen_active() else None
        return project_agent_notification(event, self._agent_identities, cards_for=cards_for)

    def agent_label(self, handle: str) -> str:
        """Name a child as its agent cards do: description and short handle."""
        return self._agent_identities.resolve(handle).label

    def render_event(self, event: StreamEvent) -> RenderableType | None:
        self._agent_identities.observe(event)
        return render_event(event, self._agent_identities)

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
    ) -> ToolEventPresentation | None:
        if event.type is StreamEventType.TOOL_EXECUTION_START:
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
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            return ToolEventPresentation(visible_output=self.update_tool_region(event))
        if event.type is not StreamEventType.TOOL_EXECUTION_END:
            return None

        structured = (
            event.tool_result.structured_content
            if event.tool_result is not None
            else None
        )
        is_background_start = is_background_agent_start(event)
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
        rendered = self.render_event(event)
        if not self._full_screen_active() and event.tool_call is not None:
            lifecycle_key = _event_tool_lifecycle_key(event)
            unit = self._tool_region_units.get(lifecycle_key)
            if unit is not None and rendered is not None:
                unit.finish(rendered, event)

                def invalidate_region() -> None:
                    if self._tool_region is not None:
                        self._tool_region.update(self._tool_region_renderable())

                self.transcript._schedule_final_tail(
                    unit,
                    lambda: self._tool_region_units.get(lifecycle_key) is unit,
                    invalidate_region,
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

    def replay_tool_result(self, event: StreamEvent) -> None:
        """Render a persisted tool result with the live card lifecycle."""

        call = event.tool_call
        if not self._full_screen_active() or call is None:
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

    def print_approval_card(
        self, call_id: str, card: RenderableType
    ) -> _TranscriptUnit | None:
        """Print a call's approval card in place of its replayed start.

        A call that waits for its approval does not run yet, so the approval
        card is its only row.
        """

        transcript = self.transcript
        lifecycle_key = _tool_lifecycle_key(call_id)
        tool = transcript._tools.pop(lifecycle_key, None)
        if tool is not None:
            transcript._card_units.pop(lifecycle_key, None)
            tool.card.release_transcript_source()
            started = next((unit for unit in transcript._units if unit.value is tool), None)
            if started is not None:
                transcript.remove(started, leading_blank=True)
        return self.print_unit(card)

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
