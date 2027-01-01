"""Prompt-toolkit lifecycle for the in-TUI decisions popup.

``TUIApp`` mixes this in. The mixin owns everything that touches live state: it
reads open attention decisions for the shown session's project (off the event loop), feeds
the pure :class:`DecisionsPanel` view model, delivers a quick answer to the
asking orchestrator's inbox, and starts a discussion fork and switches the TUI
to it. The read also drives the status-bar decisions count, which a bounded
poller keeps fresh while the app is open.
"""

from __future__ import annotations

import asyncio
import threading
import time
import weakref
from pathlib import Path

from prompt_toolkit.document import Document

from ...attention_decisions import (
    DecisionsScanGate,
    decisions_scan_stamp,
    format_closed_decisions,
    format_open_decisions,
)
from ...attention_records import Broken, broken_record_refusal
from ...mcp.forms.schema import FormError
from ...protocol.types import StreamEvent, StreamEventType
from ...runtime.project_registry_state import (
    ProjectRegistryState,
    available_project_registry,
)
from ..cards.decisions import DecisionsPanel
from ..composer import FullScreenPromptSession
from ..overlay import OverlayControl
from ..overlay_text_field import OverlayTextField

# The scan touches the filesystem (a directory flock per session plus its
# attention records); a few-second cadence keeps the status-bar count fresh
# without busy-polling.
_POLL_INTERVAL = 2.0
_SCAN_TIMEOUT = 10.0
_SCAN_RETRY_LIMIT = 3
_SCAN_RETRY_BASE = 0.5


def _registry_state(app: object) -> ProjectRegistryState:
    loop = app.loop
    tool_registry = getattr(loop, "tool_registry", None)
    state = getattr(tool_registry, "project_registry_state", None)
    if state is not None:
        return state
    registry = getattr(loop, "project_registry", None)
    return (
        ProjectRegistryState(registry)
        if registry is not None
        else available_project_registry(app._home / "projects")
    )


def _scan_decisions(
    home: Path,
    session_id: str,
    registry_state: ProjectRegistryState,
    loop: asyncio.AbstractEventLoop,
    work: asyncio.Future[tuple],
) -> None:
    from ...attention_decisions import (
        closed_by_reply,
        open_decisions,
        read_attention_owners,
    )

    attention_dir = home / "sessions" / session_id / "attention"

    def signature() -> tuple[tuple[str, int, int], ...]:
        try:
            return tuple(
                sorted(
                    (
                        path.name,
                        path.stat().st_mtime_ns,
                        path.stat().st_size,
                    )
                    for path in attention_dir.iterdir()
                    if path.is_file()
                )
            )
        except OSError:
            return ()

    try:
        for attempt in range(_SCAN_RETRY_LIMIT + 1):
            signature_before = signature()
            # One owner walk feeds both views (three filters).
            owners = read_attention_owners(home)
            result = (
                open_decisions(home, session_id, registry_state, owners=owners),
                closed_by_reply(home, session_id, owners=owners),
            )
            # Keep the projection and its validation on the worker.
            if signature() == signature_before or attempt == _SCAN_RETRY_LIMIT:
                break
    except Exception as exc:  # noqa: BLE001 - publish scan failures
        result = exc
    if loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(
            _deliver_decisions_scan, work, result
        )
    except RuntimeError:
        pass  # The loop closed after the check.


def _deliver_decisions_scan(
    work: asyncio.Future[tuple], result: tuple | Exception
) -> None:
    if work.done():
        return
    if isinstance(result, Exception):
        work.set_exception(result)
    else:
        work.set_result(result)


class _DecisionsScanOwner:
    """Share scans while accepting only work at the requested generation."""

    def __init__(self) -> None:
        self._generation = 0
        self._work: tuple[asyncio.Future[tuple], int] | None = None

    def advance(self) -> int:
        self._generation += 1
        return self._generation

    def _start_scan(
        self, app: object, generation: int
    ) -> tuple[asyncio.Future[tuple], int]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        threading.Thread(
            target=_scan_decisions,
            args=(
                app._home,
                app._decisions_session_id,
                _registry_state(app),
                loop,
                future,
            ),
            name="zeta-decisions-scan",
            daemon=True,
        ).start()
        return future, generation

    async def read(
        self,
        app: object,
        timeout: float | None,
        generation: int | None = None,
    ) -> tuple:
        requested = self.advance() if generation is None else generation
        while True:
            if requested != self._generation:
                requested = self._generation
            work = self._work
            if work is None or work[0].done():
                if work is not None and work[0].done() and not work[0].cancelled():
                    work[0].exception()
                work = self._start_scan(app, requested)
                self._work = work
            future, work_generation = work
            try:
                result = await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
            finally:
                if future.done() and self._work is work:
                    self._work = None
            if requested == self._generation and requested == work_generation:
                return result


class DecisionsMixin:
    """Serve the interactive decisions popup and its status-bar count."""

    def _init_decisions_panel(self) -> None:
        panel_ref = weakref.ref(self)
        self._decisions_answer_field = OverlayTextField(
            "DECISIONS_ANSWER",
            on_text_changed=lambda _text: (
                target._decisions_answer_input()
                if (target := panel_ref()) is not None
                else None
            ),
        )
        self._decisions_panel = DecisionsPanel(self._decisions_answer_field)
        self._decisions_panel_control = OverlayControl()
        self._decisions_panel_open = False
        self._decisions_count = 0
        self._decisions_elsewhere_count = 0
        self._decisions_fyi_count = 0
        self._decisions_staged_count = 0
        self._decisions_error: str | None = None
        self._decisions_scan_task: asyncio.Task[None] | None = None
        self._decisions_scan_owner = _DecisionsScanOwner()
        self._decisions_scan_gate = DecisionsScanGate()
        self._decisions_scan_requested = asyncio.Event()
        self._decisions_stopping = False
        self._decisions_restore_text = ""
        self._decisions_restore_cursor = 0
        self._decisions_switching = False
        self._decisions_ops_lock = asyncio.Lock()
        self._decisions_flush_tasks: set[asyncio.Task[None]] = set()

    @property
    def _home(self) -> Path:
        # home/sessions/<id> -> home. Robust for ephemeral and default homes.
        return self.loop.store.session_dir.parent.parent

    @property
    def decisions_count(self) -> int:
        return self._decisions_count

    @property
    def decisions_elsewhere_count(self) -> int:
        return self._decisions_elsewhere_count

    @property
    def decisions_fyi_count(self) -> int:
        return self._decisions_fyi_count

    @property
    def decisions_error(self) -> str | None:
        return self._decisions_error

    @property
    def decisions_staged_count(self) -> int:
        return self._decisions_staged_count

    @property
    def _decisions_session_id(self) -> str:
        fork_context = getattr(self, "_fork_context", None)
        if fork_context is not None:
            return fork_context.source_session_id
        return self.loop.store.session_id

    @property
    def decisions_panel_active(self) -> bool:
        return self._decisions_panel_open and self._full_screen_active()

    async def slash_decisions(self, args: str) -> str:
        full_screen_active = getattr(self, "_full_screen_active", lambda: False)
        command = args.strip()
        if command in {"", "fyi"} and full_screen_active():
            self._consume_overlay_submission()
            await self._open_decisions_panel(fyi=command == "fyi")
            return ""
        parts = args.split(maxsplit=2)
        if not parts or parts[0] not in {"reply", "dismiss"}:
            await DecisionsMixin._recover_decisions(self, self._decisions_session_id)
        items, closed = await DecisionsMixin._read_decisions(self, _SCAN_TIMEOUT)
        if command == "closed":
            return format_closed_decisions(closed)
        if parts and parts[0] in {"reply", "dismiss"}:
            if len(parts) < 2:
                return "usage: /decisions reply <id> <text> or /decisions dismiss <id>"
            attention_id = parts[1]
            record = next(
                (item.record for item in items if item.record.id == attention_id), None
            )
            if record is None:
                return "attention item not found"
            if isinstance(record, Broken):
                return broken_record_refusal(record)
            replies = self._attention_replies(record.session_id)
            if parts[0] == "dismiss":
                return await self._run_attention_operation(replies.dismiss_item, record)
            if len(parts) < 3 or not parts[2].strip():
                return "reply text must be nonempty"
            await self._run_attention_operation(
                replies.reply,
                record.id,
                parts[2],
                self.loop.store.session_id,
            )
            return f"replied to {attention_id}"
        forms = self._viewed_forms()
        return format_open_decisions(
            items, fyi=command == "fyi", forms=forms.list() if forms is not None and command != "fyi" else (),
        )

    # -- status-bar count scan ----------------------------------------------

    def _viewed_forms(self):
        root = self.loop.tool_registry.mcp_forms
        path = self._viewed_session_path()
        if path == self.loop.store.session_dir:
            return root
        return root.viewed_child(path)

    def _decisions_viewed_session_changed(self) -> None:
        self._viewed_session_changed()
        self._form_rows_changed()

    def _form_rows_changed(self) -> None:
        forms = self._viewed_forms()
        rows = forms.list() if forms is not None else ()
        panel = self._decisions_panel
        editing = panel.mode == "form"
        old_count = len(panel.forms)
        panel.set_forms(rows)
        self._decisions_count += len(rows) - old_count
        if editing and panel.mode != "form":
            self._exit_decisions_answer()
        self._refresh_decisions_panel(keep_offset=True)
        self._invalidate_prompt()

    def start_decisions_poll(self) -> None:
        self._decisions_stopping = False
        self.loop.tool_registry.mcp_forms.set_tui(self._form_rows_changed)
        self._form_rows_changed()
        self.request_decisions_refresh()

    async def stop_decisions_poll(self) -> None:
        self._decisions_stopping = True
        self.loop.tool_registry.mcp_forms.set_tui(None)
        task = self._decisions_scan_task
        self._decisions_scan_task = None
        self._decisions_scan_requested.clear()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _refresh_decisions_for_event(self, event: StreamEvent) -> None:
        if (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_call is not None
            and event.tool_call.name == "resolve_attention"
            and event.tool_result is not None
            and not event.tool_result.is_error
        ) or (
            # A close-hook notice carries no event name live; any harness notice
            # costs one coalesced off-loop scan.
            event.type is StreamEventType.AGENT_NOTIFICATION
            and event.data.get("kind") == "harness_notice"
        ):
            self.request_decisions_refresh()

    def _advance_decisions_generation(self) -> int:
        return self._decisions_scan_owner.advance()

    def request_decisions_refresh(self) -> None:
        if self._decisions_stopping:
            return
        self._advance_decisions_generation()
        self._decisions_scan_requested.set()
        if self._decisions_scan_task is None or self._decisions_scan_task.done():
            self._decisions_scan_task = asyncio.create_task(
                self._decisions_scan_loop(), name="zeta-decisions-scan"
            )

    async def _decisions_scan_loop(self) -> None:
        # A requested refresh always scans; only a plain poll may reuse.
        poll = False
        while True:
            self._decisions_scan_requested.clear()
            scanned = await self._scan_decisions_with_retries(poll=poll)
            if not scanned:
                await self._decisions_scan_requested.wait()
                poll = False
                continue
            # The completed scan includes every request received while it ran.
            self._decisions_scan_requested.clear()
            try:
                await asyncio.wait_for(
                    self._decisions_scan_requested.wait(), timeout=_POLL_INTERVAL
                )
                poll = False
            except TimeoutError:
                poll = True

    async def _scan_decisions_with_retries(self, *, poll: bool = False) -> bool:
        for attempt in range(_SCAN_RETRY_LIMIT + 1):
            try:
                await self._decisions_tick(poll=poll)
                return True
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - projection failures stay visible
                if attempt == _SCAN_RETRY_LIMIT:
                    self._set_decisions_error(exc)
                    return False
                await asyncio.sleep(_SCAN_RETRY_BASE * 2**attempt)
        return False

    def _set_decisions_error(self, error: BaseException) -> None:
        reason = str(error).strip() or type(error).__name__
        self._decisions_error = reason[:80]
        self._invalidate_prompt()

    async def _read_decisions(
        self, timeout: float | None, generation: int | None = None
    ) -> tuple:
        return await self._decisions_scan_owner.read(self, timeout, generation)

    async def _decisions_tick(self, *, poll: bool = False) -> None:
        # Stat before the scan, so a write during it changes the next stamp.
        stamped_at = time.monotonic()
        stamp = await asyncio.to_thread(
            decisions_scan_stamp, self._home, self._decisions_session_id
        )
        gate = self._decisions_scan_gate
        if (
            poll
            and not self._decisions_panel_open
            and self._decisions_error is None
            and gate.reusable(stamp, now=time.monotonic())
        ):
            return
        gate.clear()
        generation = self._advance_decisions_generation()
        try:
            items, closed = await self._read_decisions(_SCAN_TIMEOUT, generation)
        except TimeoutError as exc:
            self._set_decisions_error(exc)
            items, closed = await self._read_decisions(timeout=None, generation=generation)
        action_items = {
            (item.session_id, item.record.id) for item in items
            if not isinstance(item.record, Broken) and not item.is_fyi
        }
        elsewhere = {(item.session_id, item.record.id) for item in items if item.other_project}
        here = action_items - elsewhere
        staged = await asyncio.to_thread(
            lambda: {
                item_id: reply
                for owner in {owner for owner, _ in action_items}
                for item_id, reply in self._attention_replies(owner).staged()
                if (owner, item_id) in action_items
            }
        )
        counts = (
            len(here) + len(self._decisions_panel.forms),
            len(elsewhere),
            sum(item.is_fyi and item.record.status == "open" for item in items),
            sum(item_id in staged for _, item_id in here),
        )
        changed = counts != (
            self._decisions_count,
            self._decisions_elsewhere_count,
            self._decisions_fyi_count,
            self._decisions_staged_count,
        ) or self._decisions_error is not None
        (
            self._decisions_count,
            self._decisions_elsewhere_count,
            self._decisions_fyi_count,
            self._decisions_staged_count,
        ) = counts
        self._decisions_error = None
        gate.record(stamp, now=stamped_at)
        if self._decisions_panel_open:
            self._decisions_panel.set_items(items, staged, closed=closed)
            self._decisions_panel_control.set_lines(
                self._decisions_panel.render_lines(loading=self.overlay_loading),
                keep_offset=True,
                overflow_hint=True,
            )
            self._invalidate_prompt()
        elif changed:
            self._invalidate_prompt()

    # -- open / close -------------------------------------------------------

    def _attention_replies(self, session_id: str):
        from ...attention_replies import AttentionReplies

        on_visible = (
            self.loop.notify_project_inbox_publication
            if session_id == self.loop.store.session_id
            else None
        )
        return AttentionReplies(
            self._home,
            session_id,
            registry_state=_registry_state(self),
            on_inbox_visible=on_visible,
        )

    async def _recover_decisions(self, session_id: str):
        return await self._run_attention_operation(
            self._attention_replies(session_id).recover
        )

    async def _run_attention_operation(self, operation, *args, **kwargs):
        # FIFO owner: key-press tasks (stage, dismiss) and the escape flush each
        # run in a worker thread, ordered only by a non-FIFO flock. Serialize
        # them in task-creation order so the flush sees every reply a key press
        # staged before escape. asyncio.Lock wakes waiters in FIFO order.
        async with self._decisions_ops_lock:
            return await asyncio.to_thread(operation, *args, **kwargs)

    def open_decisions_panel(self, *, fyi: bool = False) -> asyncio.Future[None] | None:
        return self._open_overlay(
            lambda: self._show_decisions_panel(fyi=fyi),
            self._load_decisions_panel,
            on_loaded=self._refresh_decisions_panel,
        )

    async def _open_decisions_panel(self, *, fyi: bool = False) -> None:
        load = self.open_decisions_panel(fyi=fyi)
        if load is not None:
            await load

    def _show_decisions_panel(self, *, fyi: bool = False) -> bool:
        session = self._active_session
        if not isinstance(session, FullScreenPromptSession) or self._decisions_panel_open:
            return False
        buffer = session.default_buffer
        self._decisions_restore_text = buffer.text
        self._decisions_restore_cursor = buffer.cursor_position
        self._decisions_panel.show_fyi(fyi)
        self._decisions_panel_open = True
        self._decisions_panel_control.set_lines(
            self._decisions_panel.render_lines(loading=True), overflow_hint=True
        )
        session.layout.focus(self._decisions_panel_window)
        return True

    async def _load_decisions_panel(self) -> None:
        await self._recover_decisions(self._decisions_session_id)
        await self._decisions_tick()
        self.request_decisions_refresh()

    def close_decisions_panel(self) -> None:
        if not self._decisions_panel_open:
            return
        self._decisions_panel_open = False
        flush_task = asyncio.create_task(self._flush_staged_decisions())
        self._decisions_flush_tasks.add(flush_task)
        flush_task.add_done_callback(self._decisions_flush_tasks.discard)
        self._decisions_panel.exit_answer()
        session = self._active_session
        if isinstance(session, FullScreenPromptSession):
            session.default_buffer.set_document(
                Document(self._decisions_restore_text, self._decisions_restore_cursor)
            )
            session.layout.focus(session.default_buffer)
        self._invalidate_prompt()

    async def _flush_staged_decisions(self) -> None:
        try:
            for session_id in self._decisions_panel.session_ids():
                outcome = await self._run_attention_operation(
                    self._attention_replies(session_id).flush,
                    self.loop.store.session_id,
                )
                self._print_broken_outcomes(outcome)
        except (OSError, ValueError) as exc:
            self._print_system(f"decisions not delivered: {exc}")

    def _print_broken_outcomes(self, outcome) -> None:
        for item in outcome.items:
            if item.detail is not None:  # broken record or a reply too large to close it
                self._print_system(f"decision not delivered: {item.detail}")

    # -- keyboard -----------------------------------------------------------

    def _decisions_key(self, key: str) -> None:
        panel = self._decisions_panel
        if self.overlay_loading and key != "escape":
            # No answer or dismiss on decisions that are still being recovered.
            return
        if key == "pageup":
            self._decisions_panel_control.page(-1)
        elif key == "pagedown":
            self._decisions_panel_control.page(1)
        elif panel.mode == "form":
            self._decisions_form_key(key)
            return
        elif panel.mode == "answer":
            self._decisions_answer_key(key)
            return
        elif key == "escape":
            self.close_decisions_panel()
            return
        if key == "f":
            panel.show_fyi(not panel.fyi)
        elif key in {"up", "k"}:
            panel.move(-1)
        elif key in {"down", "j"}:
            panel.move(1)
        elif panel.selected_form is not None and key in {"enter", "a", "d", "x"}:
            self._decisions_form_key(key)
            return
        elif (
            key == "d"
            and panel.selected is not None
            and not isinstance(panel.selected.record, Broken)
            and panel.selected.record.kind != "decision"
            and panel.selected.record.status == "open"
        ):
            self._dismiss_selected()
            return
        elif panel.fyi:
            pass  # FYI notes can be read or dismissed, not answered.
        elif key == "a":
            panel.enter_answer()
            self._decisions_answer_field.reset()
            session = self._active_session
            if isinstance(session, FullScreenPromptSession):
                self._decisions_answer_field.focus(session.layout)
        elif key == "enter":
            self._discuss_selected()
            return
        elif key.isdigit():
            option = panel.pick_option(int(key))
            if option is not None:
                self._deliver_quick_answer(option)
                return
        self._refresh_decisions_panel(keep_offset=key in {"pageup", "pagedown"})

    def _decisions_form_key(self, key: str) -> None:
        panel = self._decisions_panel
        row = panel.selected_form
        forms = self._viewed_forms()
        if row is None or forms is None:
            self._exit_decisions_answer()
            return
        try:
            if panel.mode == "form":
                if key == "escape":
                    self._exit_decisions_answer()
                elif key in {"tab", "s-tab", "enter"}:
                    panel.move_field(-1 if key == "s-tab" else 1)
                elif key == "c-s":
                    forms.submit(row["id"], "accept", panel.answer_values())
                    self._exit_decisions_answer()
            elif key in {"d", "x"}:
                forms.submit(row["id"], "decline" if key == "d" else "cancel")
            else:
                panel.edit_form(forms.detail(row["id"]))
                if panel.fields() and isinstance(self._active_session, FullScreenPromptSession):
                    self._decisions_answer_field.focus(self._active_session.layout)
        except FormError as exc:
            panel.form_error = str(exc)
        self._refresh_decisions_panel()

    def _decisions_answer_key(self, key: str) -> None:
        if key == "escape":
            self._exit_decisions_answer()
        elif key == "enter":
            text = self._decisions_answer_field.text.strip()
            if text:
                self._deliver_quick_answer(text)
                return
            self._exit_decisions_answer()
        self._refresh_decisions_panel(keep_offset=True)

    def _exit_decisions_answer(self) -> None:
        """Leave answer mode and return focus to the panel list."""
        self._decisions_panel.exit_answer()
        session = self._active_session
        if isinstance(session, FullScreenPromptSession):
            session.layout.focus(self._decisions_panel_window)

    def _decisions_answer_input(self) -> None:
        if self._decisions_panel.mode not in {"answer", "form"}:
            return
        self._decisions_panel.bound_form_input()
        self._refresh_decisions_panel(keep_offset=True)

    def _refresh_decisions_panel(self, *, keep_offset: bool = False) -> None:
        if not self._decisions_panel_open:
            return
        self._decisions_panel_control.set_lines(
            self._decisions_panel.render_lines(loading=self.overlay_loading),
            keep_offset=keep_offset,
            overflow_hint=True,
        )
        self._invalidate_prompt()

    # -- actions ------------------------------------------------------------

    def _deliver_quick_answer(self, decision: str) -> None:
        item = self._decisions_panel.selected
        if item is None:
            return
        record = item.record
        if isinstance(record, Broken):
            self._print_system(f"attention record is broken: {record.reason}")
            return

        async def run() -> None:
            item_ids = {
                panel_item.record.id
                for panel_item in self._decisions_panel.items
                if panel_item.session_id == record.session_id
                and not isinstance(panel_item.record, Broken) and not panel_item.is_fyi
            }
            try:
                replies = self._attention_replies(record.session_id)
                outcome = await self._run_attention_operation(
                    replies.stage,
                    record.id,
                    decision,
                    flush_ids=item_ids,
                    from_session=self.loop.store.session_id,
                )
                self._print_broken_outcomes(outcome)
            except (OSError, RuntimeError, ValueError) as exc:
                self._print_system(f"decision not delivered: {exc}")
            self.request_decisions_refresh()
            self._refresh_decisions_panel()

        self._exit_decisions_answer()
        asyncio.create_task(run())

    def _dismiss_selected(self) -> None:
        item = self._decisions_panel.selected
        if item is None:
            return

        async def run() -> None:
            try:
                replies = self._attention_replies(item.session_id)
                await self._run_attention_operation(replies.dismiss, item.record.id)
            except (OSError, RuntimeError, ValueError) as exc:
                self._print_system(f"attention not dismissed: {exc}")
            await self._decisions_tick()

        asyncio.create_task(run())

    def _discuss_selected(self) -> None:
        item = self._decisions_panel.selected
        if (
            item is None
            or self._decisions_switching
            or self._reject_during_startup_replay("discussion")
        ):
            return
        self._decisions_switching = True
        source_id, attention_id = item.session_id, item.record.id
        # Close the popup now so the main runtime re-shows a clean composer
        # when the discussion returns.
        self.close_decisions_panel()

        async def run() -> None:
            from ...attention_forks import create_discussion_fork_async

            try:
                fork_id = await create_discussion_fork_async(
                    self._home,
                    source_id,
                    attention_id,
                    _registry_state(self),
                )
            except (OSError, ValueError) as exc:
                self._decisions_switching = False
                self._print_system(f"could not open discussion: {exc}")
                self._refresh_decisions_panel()
                return
            self.request_open_fork(fork_id)

        asyncio.create_task(run())


__all__ = ["DecisionsMixin"]
