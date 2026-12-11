"""tui-only remote view commands."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prompt_toolkit.document import Document
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from ...protocol.types import (
    MessageRole,
    StreamEvent,
    StreamEventType,
    ToolCall,
    assistant_text,
)
from ...remote.client import RemoteSessionClient
from ...remote.discovery import (
    RemoteSession,
    choose_session,
    configured_hosts,
    split_target,
)
from ...remote.wire import SERVER_CLOSED, RemoteWireError
from .. import theme
from ..cards.approval_card import approval_child_identity
from ..cards.base import call_detail, safe_text, truncate
from ..cards.picker_card import HINT_MARKER, SELECTED_MARKER
from ..checkpoints import render_replayed_message
from ..render import render_markdown, system_row
from ..transcript import TranscriptPresenter, TranscriptWidget
from ..user import rendered_user_text, user_message


@dataclass
class RemotePicker:
    rows: tuple[RemoteSession, ...]
    index: int = 0

    def move(self, delta: int) -> None:
        self.index = max(0, min(len(self.rows) - 1, self.index + delta))

    @property
    def selected(self) -> RemoteSession:
        return self.rows[self.index]

    def render(self) -> Panel:
        lines = [Text("select a remote session", style=theme.COMMAND)]
        for index, row in enumerate(self.rows):
            marker = SELECTED_MARKER if index == self.index else "  "
            lines.append(Text(f"{marker}{row.host} · {row.name or row.session_id[:8]} · {row.state or 'unknown'}"))
        lines.append(Text(f"{HINT_MARKER} move · enter select · esc cancel", style=theme.AFFORDANCE))
        return Panel(
            Group(*lines),
            border_style=theme.ACCENT,
            style=theme.CARD_BG,
            padding=(0, 1),
            expand=True,
        )


@dataclass
class RemoteViewState:
    host: str
    session_id: str
    session_name: str
    transcript: TranscriptWidget
    presenter: TranscriptPresenter
    header: Window
    banner: Window
    container: HSplit
    disconnected: bool = False
    # history tool results name their call by id; keep the calls so the card shows the tool name.
    tool_calls: dict[str, ToolCall] = field(default_factory=dict)
    # the deltas of the live assistant message being shown
    live_text: str = ""

    @classmethod
    def create(cls, app: Any, host: str, session_id: str, name: str) -> RemoteViewState:
        transcript = TranscriptWidget(max_lines=None)
        presenter = TranscriptPresenter(
            transcript, app.console, lambda: True, transcript.append
        )
        header = Window(FormattedTextControl(lambda: [
            ("class:header", f"remote · {host} · {name or session_id}")
        ]), height=1)
        state = cls(host, session_id, name, transcript, presenter, header, Window(
            FormattedTextControl(lambda: state._banner_text()), height=1
        ), HSplit([]))
        state.container.children[:] = [header, transcript.window()]
        return state

    def _banner_text(self) -> list[tuple[str, str]]:
        if not self.disconnected:
            return []
        return [("class:warning", f"disconnected from {self.host} · /detach or /remote to retry")]

    def show_disconnected(self) -> None:
        self.disconnected = True
        self.container.children[:] = [self.header, self.banner, self.transcript.window()]

    def render(self, event: StreamEvent) -> None:
        if event.type is StreamEventType.MESSAGE_START:
            self.presenter.reset_assistant_message()
            self.live_text = ""
        elif event.type is StreamEventType.ASSISTANT_RESET:
            # a retry drops the failed attempt, as in the local stream.
            self.presenter.discard_assistant_message()
            self.live_text = ""
        elif event.type is StreamEventType.MESSAGE_END:
            self._render_message_end(event)
        elif event.type in {StreamEventType.TOOL_APPROVAL_START, StreamEventType.TOOL_APPROVAL_END}:
            self.presenter.print_unit(_approval_row(event))
        elif event.type is StreamEventType.MESSAGE_UPDATE:
            if event.delta:
                self.live_text += event.delta
                self.presenter.append_assistant(event.delta)
        elif event.type in {
            StreamEventType.TOOL_EXECUTION_START,
            StreamEventType.TOOL_EXECUTION_UPDATE,
            StreamEventType.TOOL_EXECUTION_END,
        }:
            # child tool events belong to the child's view, as in the local stream.
            if event.data.get("agent_instance_id") is None:
                self.presenter.handle_tool_event(event, aborted=False)
        else:
            rendered = self.presenter.render_event(event)
            if rendered is not None:
                self.presenter.print_unit(rendered)

    def _render_message_end(self, event: StreamEvent) -> None:
        if event.message is None:
            return
        if not event.data.get("remote_history"):
            # live text arrives as deltas; a late assistant_message can follow the next
            # message's deltas, so only the message that matches the shown text is finished.
            text = assistant_text(event.message)
            if text and text == self.live_text:
                self.presenter.finish_assistant_message(render_markdown(text))
            # the truncation note follows the finished reply.
            rendered = self.presenter.render_event(event)
            if rendered is not None:
                self.presenter.print_unit(rendered)
        elif event.message.role is MessageRole.SYSTEM:
            self.presenter.print_unit(system_row(assistant_text(event.message)))
        else:
            render_replayed_message(
                event.message, presenter=self.presenter,
                print_user=lambda message: self.presenter.print_user(
                    user_message(rendered_user_text(message))
                ), print_unit=self.presenter.print_unit, tool_calls=self.tool_calls,
                replay_tool_start=lambda _call_id: True, replay_tool_results=True,
                # history rows carry no entry id; the viewer does not replay thoughts.
                entry_id=None,
            )


_APPROVAL_OUTCOMES = {"allow": "approved", "deny": "denied", "abort": "aborted"}


def _approval_row(event: StreamEvent) -> Text:
    # the host answers its own approvals; the viewer only sees that the turn waits.
    call = event.tool_call
    target = ""
    if call is not None:
        target = f" · {call.name} {call_detail(call.arguments)}"
    child = event.data.get("agent_instance_id")
    if isinstance(child, str):
        harness = event.data.get("harness")
        identity = approval_child_identity(child, harness if isinstance(harness, str) else None)
        target = f" · {truncate(identity, 120)}{target}"
    if event.type is StreamEventType.TOOL_APPROVAL_START:
        return safe_text(f"approval pending on host{target}", style=theme.DIM)
    outcome = _APPROVAL_OUTCOMES.get(str(event.data.get("decision")), "closed")
    reason = event.data.get("reason")
    if isinstance(reason, str):
        outcome += f" ({reason})"
    return safe_text(f"approval {outcome} on host{target}", style=theme.DIM)


class RemoteViewMixin:
    def _composer_placeholder(self) -> str:
        if self._remote_view is not None:
            return "view only · /detach to return"
        if self._agent_navigation.child_view_active:
            return "viewing child · esc to return"
        if self._submissions.active_submission_id is not None:
            return "enter queues · shift+enter steers"
        return "type a message..."

    def _init_remote_view(self) -> None:
        self._remote_view = None
        self._remote_session_client = None
        self._remote_event_task = None
        self._remote_select_task = None
        self._remote_picker = None
        self._remote_saved_composer = None
        self._remote_attaching = False

    async def _close_remote_view(self) -> None:
        self.remote_picker_cancel()
        if self._remote_select_task is not None:
            self._remote_select_task.cancel()
            await asyncio.gather(self._remote_select_task, return_exceptions=True)
        await self.slash_detach("")
        self._remote_session_client = None

    def _print_on_screen(self, text: str) -> None:
        """Print into the transcript the user sees: the remote view hides the local one."""
        if self._remote_view is None:
            self._print_system(text)
        else:
            self._remote_view.presenter.print_unit(system_row(text))

    def _echo_in_child_view(self, text: str) -> None:
        """A child view hides the root transcript: show a reply printed there in the bar too."""
        if self._agent_navigation.child_view_active:
            self.show_status_notice(text)

    @property
    def remote_picker_active(self) -> bool:
        return self._remote_picker is not None

    def remote_picker_move(self, delta: int) -> None:
        if self._remote_picker is not None:
            self._remote_picker.move(delta)
            self._invalidate_prompt()

    def remote_picker_cancel(self) -> None:
        self._remote_picker = None
        self._invalidate_prompt()

    def remote_picker_select(self) -> None:
        # The attach replaces the view that startup still draws into: Enter
        # acts once startup ends, and the picker stays open until then.
        if self._startup_replay_active:
            return
        picker = self._remote_picker
        self.remote_picker_cancel()
        if picker is not None:
            self._remote_select_task = asyncio.create_task(self._select_remote(picker.selected))

    async def _select_remote(self, chosen: RemoteSession) -> None:
        try:
            await self._open_remote(self._remote_client(), chosen)
        except (RemoteWireError, ValueError) as exc:
            self._print_on_screen(str(exc))
            self._invalidate_prompt()

    async def _open_remote(self, client: RemoteSessionClient, chosen: RemoteSession) -> None:
        if self._remote_view is not None:
            # a second attach must stop the old consumer and restore the saved composer first.
            await self.slash_detach("")
        self._remote_attaching = True
        try:
            await client.attach(chosen.host, chosen)
        finally:
            self._remote_attaching = False
        self._save_remote_composer()
        state = RemoteViewState.create(self, chosen.host, chosen.session_id, chosen.name)
        self._remote_view = state
        self._agent_navigation.show_external_view(state.container, state.transcript)
        self._remote_event_task = asyncio.create_task(self._consume_remote_events(state, client))
        self._invalidate_prompt()

    def _remote_client(self) -> RemoteSessionClient:
        if self._remote_session_client is None:
            self._remote_session_client = RemoteSessionClient(
                Path(self._zeta_home or Path.home() / ".zeta")
            )
        return self._remote_session_client

    def _save_remote_composer(self) -> None:
        session = self._active_session
        if session is None:
            return
        buffer = session.default_buffer
        self._remote_saved_composer = (
            Document(buffer.text, buffer.cursor_position),
            tuple(self._pending_attachments),
            self._next_image_token,
        )

    def _restore_remote_composer(self) -> None:
        saved = self._remote_saved_composer
        self._remote_saved_composer = None
        session = self._active_session
        if saved is None or session is None:
            return
        document, attachments, next_image_token = saved
        session.default_buffer.set_document(document, bypass_readonly=True)
        self._pending_attachments[:] = attachments
        self._next_image_token = next_image_token

    async def slash_remote(self, args: str) -> str:
        target = args.strip()
        client = self._remote_client()
        try:
            if target:
                host, prefix = split_target(target)
                configured = configured_hosts(Path(self._zeta_home or Path.home() / ".zeta"))
                configured_target = next(
                    (item for item in configured if item.name == host or item.host == host),
                    None,
                )
                rows, errors = await client.discover((configured_target or host,))
            else:
                rows, errors = await client.discover()
                host, prefix = None, None
            for error in errors:
                self._print_on_screen(error)
            if not rows:
                return self._remote_result("no remote sessions found")
            if prefix is not None:
                chosen = choose_session(rows, prefix)
            elif len(rows) == 1:
                chosen = rows[0]
            else:
                self._remote_picker = RemotePicker(tuple(rows))
                self._invalidate_prompt()
                return ""
            await self._open_remote(client, chosen)
        except (RemoteWireError, ValueError) as exc:
            return self._remote_result(str(exc))
        return ""

    def _remote_result(self, text: str) -> str:
        # the slash result prints to the local transcript; while attached, print it on screen instead.
        if self._remote_view is None:
            return text
        self._print_on_screen(text)
        return ""

    async def _consume_remote_events(self, state: RemoteViewState, client: RemoteSessionClient) -> None:
        while self._remote_view is state:
            event = await client.next_event()
            if isinstance(event, str):
                # the client sends a string only when the link has ended.
                if event.startswith("fatal: "):
                    state.presenter.print_unit(Text(event.removeprefix("fatal: "), style=theme.ERROR))
                elif event == SERVER_CLOSED:
                    state.presenter.print_unit(Text(event, style=theme.NOTICE))
                state.show_disconnected()
                self._invalidate_prompt()
                return
            state.render(event)
            self._invalidate_prompt()

    async def slash_detach(self, args: str) -> str:
        task = self._remote_event_task
        self._remote_event_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._remote_view is not None:
            await self._remote_view.transcript.drain_final_tails()
        if self._remote_session_client is not None:
            await self._remote_session_client.detach()
        self._agent_navigation.clear_external_view()
        self._restore_remote_composer()
        self._remote_view = None
        self._invalidate_prompt()
        return ""
