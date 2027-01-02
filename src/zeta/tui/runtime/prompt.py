"""prompt and terminal runtime lifecycle for the full-screen UI."""
from __future__ import annotations

import asyncio
import time
import weakref
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.filters import to_filter
from prompt_toolkit.layout.controls import BufferControl
from rich.text import Text

from ...core.session import env_home
from ...diagnostics.tui_stalls import start_tui_stall_watchdog
from ...subscription_proxy.status import read_process_status
from ...upgrade.hooks import tui_startup
from ...watch.polling import RateLimited
from ...watch.reader import list_watches
from .. import theme
from ..cards.picker_card import PickerCardControl
from ..composer import FullScreenPromptSession
from ..fork_session import RuntimeResult
from ..layout import detach_completion_menus, full_screen_content
from ..loop_errors import (
    cancel_activation,
    run_prompt_toolkit,
    start_prompt_during_activation,
)
from ..render import display_state
from .upgrade_host import start_watch as start_upgrade_watch


class PromptRuntimeMixin:
    """Own prompt input, full-screen layout, and app lifecycle."""

    def _proxy_status_text(self) -> str | None:
        snapshot = self._proxy_process_status
        now = time.monotonic_ns()
        return snapshot.display(now) if snapshot is not None and snapshot.deadline_ns > now else None

    def _viewed_watch_rows(self) -> tuple[dict[str, Any], ...]:
        """Render only the last status published for this view owner."""
        revision = self._agent_navigation.view_owner_revision
        if getattr(self, "_watch_view_requested", None) != revision:
            self._watch_view_requested = revision
            self._schedule_watch_projection_refresh()
        published_revision, rows = getattr(self, "_watch_view_projection", (None, ()))
        return rows if published_revision == revision else ()

    async def _refresh_viewed_watch_projection(self) -> bool:
        nav = self._agent_navigation
        revision = nav.view_owner_revision
        sequence = self._watch_read_sequence = getattr(self, "_watch_read_sequence", 0) + 1
        rows = ()
        run = nav.published_child_handle if nav.child_view_active else None
        if not nav.child_view_active or run is not None:
            store = self.loop.store
            try:
                rows = await list_watches(
                    store, store.session_id, run,
                    owner=getattr(self.loop, "_background_owner", None),
                )
            except (OSError, ValueError, RateLimited):
                pass
        # A slower read (including one failed or revoked) cannot replace a more
        # recent request, and a view change invalidates every old-owner read.
        if sequence != self._watch_read_sequence or revision != nav.view_owner_revision:
            return False
        published = (revision, rows)
        if published == getattr(self, "_watch_view_projection", None):
            return False
        self._watch_view_projection = published
        return True

    def _schedule_watch_projection_refresh(self) -> None:
        if getattr(self, "_exit_requested", False):
            return
        # Invalidate any in-flight read immediately so a stale snapshot cannot
        # publish after a change notice and before its replacement starts.
        self._watch_read_sequence = getattr(self, "_watch_read_sequence", 0) + 1
        task = getattr(self, "_watch_projection_task", None)
        if task is not None and not task.done():
            self._watch_projection_dirty = True
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def run_refresh() -> None:
            while not getattr(self, "_exit_requested", False):
                self._watch_projection_dirty = False
                if await self._refresh_viewed_watch_projection():
                    self._invalidate_prompt()
                if not getattr(self, "_watch_projection_dirty", False):
                    break

        self._watch_projection_task = loop.create_task(run_refresh())

    async def _watch_proxy_status(self) -> None:
        if not self._codex_proxy_configured:
            return  # only a configured `zeta subscription-proxy codex` writes this status
        home = self._zeta_home or env_home()
        previous = None
        while True:
            self._proxy_process_status = await asyncio.to_thread(read_process_status, home)
            current = self._proxy_status_text()
            watches_changed = await self._refresh_viewed_watch_projection()
            if current != previous or watches_changed:
                if current != previous and self.status_card_active:
                    self._set_status_card(self._status_values)
                self._invalidate_prompt()
                previous = current
            await asyncio.sleep(1)

    async def _read_prompt(self, session: PromptSession[str]) -> str | None:
        app = weakref.proxy(self)

        def insert_pending_tokens() -> None:
            if app._composer_insertions:
                session.app.current_buffer.insert_text(
                    "".join(app._composer_insertions)
                )
                app._composer_insertions.clear()

        try:
            value = await session.prompt_async(
                [("class:prompt", " › ")],
                bottom_toolbar=lambda: app._status_toolbar(),
                placeholder=lambda: [("class:placeholder", app._composer_placeholder())],
                pre_run=insert_pending_tokens,
            )
        except EOFError:
            return None
        return value

    async def _run_full_screen(self, session: FullScreenPromptSession, prompt_task: asyncio.Task[object] | None = None) -> None:
        prompt_task = prompt_task or asyncio.create_task(run_prompt_toolkit(session, self))
        self._input_loop_active = True
        try:
            while not self._exit_requested:
                try:
                    await prompt_task
                except EOFError:
                    pass
                except asyncio.CancelledError:
                    # Absorb only the prompt's own cancel; a cancel of this run propagates.
                    current = asyncio.current_task()
                    if not prompt_task.cancelled() or (current is not None and current.cancelling()):
                        raise
                break
        finally:
            self._input_loop_active = False
            if not prompt_task.done():
                prompt_task.cancel()
                await asyncio.gather(prompt_task, return_exceptions=True)

    def _install_full_screen_layout(self, session: FullScreenPromptSession) -> None:
        root = session.layout.container
        composer_rows = list(root.children)
        footer = composer_rows.pop()
        # The command menu leaves the composer's own float container so it
        # can open upward over the transcript with room for a dozen rows.
        for row in composer_rows:
            detach_completion_menus(row)
        self._status_card_window = self._status_card.window()
        self._tasks_panel_window = self._tasks_panel_control.window()
        self._decisions_panel_window = self._decisions_panel_control.window()
        self._telemetry_panel_window = self._telemetry_panel_control.window()
        app = weakref.proxy(self)
        root.children[:] = [
            full_screen_content(
                self._transcript.window(),
                composer_rows,
                footer,
                self._todo_widget,
                agent_navigation=self._agent_navigation,
                on_scroll_up=self._transcript.scroll_up,
                on_scroll_down=self._transcript.scroll_down,
                status_window=self._status_card_window,
                status_active=lambda: app.status_card_active,
                tasks_window=self._tasks_panel_window,
                tasks_active=lambda: app.tasks_panel_active,
                decisions_window=self._decisions_panel_window,
                decisions_active=lambda: app.decisions_panel_active,
                telemetry_window=self._telemetry_panel_window,
                telemetry_active=lambda: app.telemetry_panel_active,
                finder_window=self._finder_control.window(),
                finder_active=lambda: app._active_finder.finder_active,
                queued_messages=lambda: app.queued_messages,
                watch_card_rows=lambda: app._viewed_watch_rows(),
                decisions_answer_window=app._decisions_answer_field.window,
                overlay_field_windows=(app._finder_field.window,),
                picker_card=PickerCardControl(lambda: app._picker_card()),
                modal=app._key_prompt.container,
                resume_rows=app.resume_choices.container(lambda: app.composer_empty),
            )
        ]
        self._agent_navigation.bind_layout(
            session.layout, session.default_buffer, self._invalidate_prompt,
            root_state=lambda: display_state(app._root_loop_state()),
        )
        # A click returns to the composer from the agent list or a child transcript.
        for window in session.layout.find_all_windows():
            if (
                isinstance(window.content, BufferControl)
                and window.content.buffer is session.default_buffer
            ):
                window.content.focus_on_click = to_filter(True)
        self._bind_fork_navigation()

    def _bind_restart_idle_buffer(self, session: PromptSession[str]) -> None:
        buffer = getattr(getattr(session, "app", None), "current_buffer", None)
        if buffer is not None and id(buffer) not in self._restart_idle_buffers:
            buffer.on_text_changed += lambda changed: (
                self._maybe_restart_when_idle(),
                self._close_picker_for_composer_text(changed),
            )
            self._restart_idle_buffers.add(id(buffer))

    async def _start_observer(self) -> None:
        if error := await self.observer_host.start_or_close():
            self.observer_host = None  # optional endpoint: never stops the TUI or a fork
            self._handle_background_notice(f"remote observer unavailable: {error}")

    async def run(
        self,
        session: PromptSession[str] | None = None,
        *,
        resume_ui: bool = False,
    ) -> RuntimeResult:
        """Run the alternate-screen app until it requests a stack transition.

        Re-entrant: the fork controller re-shows a suspended main runtime by
        calling this again without replaying its transcript.
        """
        set_notice_loop = getattr(self._draft, "set_notice_loop", None)
        if set_notice_loop is not None:
            set_notice_loop(asyncio.get_running_loop())
        self._exit_requested = False
        self._run_result = RuntimeResult.EXIT
        self._decisions_switching = False
        proxy_status = asyncio.create_task(self._watch_proxy_status())
        unregister_watch = self.loop._background_owner.register_watch_change_listener(
            self._schedule_watch_projection_refresh
        )
        if not resume_ui:
            self.resume_choices.start(self._invalidate_prompt)
        watchdog = start_tui_stall_watchdog(
            asyncio.get_running_loop(),
            zeta_home=self._zeta_home or env_home(),
            session_id=self.loop.store.session_id,
        )
        try:
            if self._stop_child_activity_watch is None:
                self._stop_child_activity_watch = self._presenter.watch_child_activity(
                    self.loop.store.session_id, self._invalidate_background_prompt
                )
            if not resume_ui:
                self._begin_startup_replay()
            if (
                getattr(self, "observer_host", None) is not None
                and getattr(self, "_observer_start", None) is None
            ):
                # Optional endpoint: it starts beside first paint; close() cancels it.
                self._observer_start = asyncio.create_task(self._start_observer())
            self.loop.set_mcp_notice_sink(self._handle_background_notice)
            session = session or self._session or self._make_session()
            self._active_session = session
            self._bind_restart_idle_buffer(session)
            self._attach_draft(session)
            activation_task, prompt_task, exited = (
                await start_prompt_during_activation(self, session, run_prompt_toolkit)
            )
            try:
                if exited:
                    return self._run_result
                await activation_task
                await tui_startup()
                if getattr(self, "_upgrade_watch", None) is None:
                    self._upgrade_watch = start_upgrade_watch(self, self._zeta_home or env_home())
                startup_task = asyncio.create_task(self._prepare_prompt(resume_ui=resume_ui))
                try:
                    if prompt_task is not None:
                        done, _ = await asyncio.wait(
                            (prompt_task, startup_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if prompt_task in done:
                            # A failed first paint must not wait on replay or MCP.
                            await self._run_full_screen(session, prompt_task)
                            return self._run_result
                    if not await startup_task:
                        return self._run_result
                finally:
                    if not startup_task.done():
                        startup_task.cancel()
                    await asyncio.gather(startup_task, return_exceptions=True)
                if isinstance(session, FullScreenPromptSession):
                    await self._run_full_screen(session, prompt_task)
                    return self._run_result
                prompt_task = asyncio.create_task(self._read_prompt(session))
                self._input_loop_active = True
                while prompt_task is not None and not self._exit_requested:
                    value = await prompt_task
                    if value is None:
                        break
                    self._submit_input(value)
                    if self._exit_requested:
                        break
                    prompt_task = asyncio.create_task(self._read_prompt(session))
                return self._run_result
            finally:
                self._input_loop_active = False
                # Any exit before startup drained its queue keeps accepted input as
                # the draft; this runs before cleanup detaches the session.
                self._restore_startup_submissions()
                await cancel_activation(activation_task)
                await self._prepare_ui_session_change()
                if prompt_task is not None:
                    if not prompt_task.done():
                        prompt_task.cancel()
                    await asyncio.gather(prompt_task, return_exceptions=True)
                if isinstance(session, FullScreenPromptSession):
                    self._key_prompt.finish(session.layout)
                    picker_load = self._picker_loading
                    if self._picker_loading_name != "key import":
                        self._stop_picker_load()
                    if picker_load is not None:
                        await asyncio.gather(picker_load, return_exceptions=True)
                # Suspending for a discussion fork keeps the runtime's work
                # alive: do not cancel the turn or drop the session reference.
                if self._suspending_for_fork:
                    self._cancel_background_invalidation()
                    try:
                        await self._draft.flush_pending()
                    except Exception:  # noqa: BLE001, S110 - notice already reported
                        pass
                    self._session = None
                    if isinstance(session, FullScreenPromptSession):
                        self._release_ui_ownership()
                        self._detach_ui_notice_sinks()
                        session.restore_terminal()
                        self._terminal_restored = True
                else:
                    if self._active_task is not None and not self._active_task.done():
                        self._active_task.cancel()
                        await asyncio.gather(self._active_task, return_exceptions=True)
                    await self._cancel_observer_start()
                    if isinstance(session, FullScreenPromptSession):
                        self._release_ui_ownership()
                        self._detach_ui_notice_sinks()
                        before_restore = getattr(
                            self, "_before_terminal_restore", None
                        )
                        if before_restore is not None:
                            await before_restore()
                        session.restore_terminal()
                        self._active_session = None
                        self._terminal_restored = True
        finally:
            # Covers failures before the inner cleanup (a prompt crash during
            # activation); a no-op once the inner cleanup restored the queue.
            self._restore_startup_submissions()
            unregister_watch()
            proxy_status.cancel()
            watch_refresh = getattr(self, "_watch_projection_task", None)
            if watch_refresh is not None and not watch_refresh.done():
                watch_refresh.cancel()
                await asyncio.gather(watch_refresh, return_exceptions=True)
            await asyncio.gather(proxy_status, return_exceptions=True)
            if not self._suspending_for_fork:
                await self.resume_choices.aclose()
            if watchdog is not None:
                await watchdog.close()
            if not self._suspending_for_fork:
                await self.close()

    def _present_startup_output(self) -> None:
        for warning in self._startup_warnings:
            self._print_notice(Text(warning, style=theme.WARNING))
        # After the MCP mount so dropped argument-scoped rules report too (ZETA-86).
        if self._approval_policy is not None:
            for notice in self._approval_policy.notices:
                self._print_notice(Text(notice, style=theme.WARNING))
        for alert in self._startup_alerts:
            self._print_notice(Text(alert, style=theme.COMMAND))
        for notice in self._startup_notices:
            self._print_notice(Text(notice, style=theme.DIM))
        for notice in self._slash_commands.notices:
            style = (
                theme.COMMAND
                if notice in self._slash_commands.warning_notices
                else theme.DIM
            )
            self._print_notice(Text(f"command · {notice}", style=style))
        header = self.fork_header_notice
        if header is not None:
            self._print_notice(Text(header, style=theme.DIM))
