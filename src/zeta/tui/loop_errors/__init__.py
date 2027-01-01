"""Keep unexpected asyncio errors visible inside the terminal UI."""

from __future__ import annotations

import asyncio
import queue
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession

from ...core.session import env_home
from ...diagnostics.tui_stalls import write_tui_diagnostic

_DIAGNOSTIC_QUEUE: queue.Queue[tuple[Path, dict[str, Any]]] = queue.Queue(maxsize=32)
_DIAGNOSTIC_WORKER_LOCK = threading.Lock()
_DIAGNOSTIC_WORKER_STARTED = False


def _write_diagnostics() -> None:
    while True:
        path, record = _DIAGNOSTIC_QUEUE.get()
        try:
            write_tui_diagnostic(path, record)
        except Exception:  # noqa: BLE001, S110 - diagnostics must never affect the TUI
            pass
        finally:
            _DIAGNOSTIC_QUEUE.task_done()


def _schedule_diagnostic(path: Path, record: dict[str, Any]) -> None:
    global _DIAGNOSTIC_WORKER_STARTED
    try:
        with _DIAGNOSTIC_WORKER_LOCK:
            if not _DIAGNOSTIC_WORKER_STARTED:
                threading.Thread(
                    target=_write_diagnostics,
                    name="zeta-tui-diagnostics",
                    daemon=True,
                ).start()
                _DIAGNOSTIC_WORKER_STARTED = True
        _DIAGNOSTIC_QUEUE.put_nowait((path, record))
    except Exception:  # noqa: BLE001 - diagnostics must never affect the TUI
        return
from ...protocol.types import ErrorInfo, StreamEvent, StreamEventType
from ..composer import FullScreenPromptSession
from ..render import render_event

_TUI_ERROR_LOG = "tui-errors.jsonl"
def tui_error_log() -> Path:
    return env_home() / "logs" / _TUI_ERROR_LOG


def _error_record(kind: str, stack: str, app: Any) -> dict[str, Any]:
    time = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    # Failure paths can see a partly built app (or none): the record must not raise.
    try:
        session_id = app.loop.store.session_id
    except AttributeError:
        session_id = None
    return {"type": kind, "time": time, "session_id": session_id, "traceback": stack}


def log_tui_crash(error: BaseException, app: Any) -> Path:
    """Log a fatal TUI error and return the log path for one short exit line."""

    path = tui_error_log()
    stack = "".join(traceback.format_exception(error))
    write_tui_diagnostic(path, _error_record("crash", stack, app))
    return path



async def start_prompt_during_activation(
    app: Any,
    session: PromptSession[Any],
    prompt_runner: Any,
) -> tuple[asyncio.Task[None], asyncio.Task[object] | None, bool]:
    """Start TUI input first and report whether it exited during activation."""

    prompt_task: asyncio.Task[object] | None = None
    activation_task: asyncio.Task[None] | None = None
    try:
        if getattr(app.loop, "_role_opened", None) is not None:
            # Full-screen input can invoke commands before startup finishes.
            activation_task = asyncio.create_task(app.loop.activate())
            await activation_task
        if isinstance(session, FullScreenPromptSession):
            app._install_full_screen_layout(session)
            prompt_task = asyncio.create_task(prompt_runner(session, app))
            app._input_loop_active = True
            await asyncio.sleep(0)
        if activation_task is None:
            activation_task = asyncio.create_task(app.loop.activate())
        if prompt_task is None:
            return activation_task, None, False
        done, _ = await asyncio.wait(
            (prompt_task, activation_task), return_when=asyncio.FIRST_COMPLETED
        )
        if prompt_task not in done:
            return activation_task, prompt_task, False
        await app._run_full_screen(session, prompt_task)
        return activation_task, prompt_task, True
    except BaseException:
        # The caller never received these handles, so this helper must stop them.
        app._input_loop_active = False
        started = [task for task in (prompt_task, activation_task) if task is not None]
        for task in started:
            task.cancel()
        await asyncio.gather(*started, return_exceptions=True)
        raise


async def cancel_activation(task: asyncio.Task[None]) -> None:
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def run_prompt_toolkit(
    session: PromptSession[Any],
    app: Any,
) -> object:
    """Run prompt-toolkit while routing background errors to the TUI."""
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()

    def handle_exception(
        _loop: asyncio.AbstractEventLoop, context: dict[str, Any]
    ) -> None:
        error = context.get("exception")
        log_path = tui_error_log()
        if isinstance(error, BaseException):
            message = f"unexpected ui error: {type(error).__name__}"
            stack = "".join(traceback.format_exception(error))
        else:
            message = "unexpected ui error"
            stack = message
        message = f"{message} (details in {log_path})"
        event = StreamEvent(StreamEventType.ERROR, error=ErrorInfo("ui_error", message))
        app._print_event_row(event, render_event(event), blank_before=False)
        app._invalidate_prompt()
        _schedule_diagnostic(log_path, _error_record("ui_error", stack, app))

    loop.set_exception_handler(handle_exception)
    try:
        return await session.app.run_async(set_exception_handler=False)
    finally:
        loop.set_exception_handler(previous_handler)
