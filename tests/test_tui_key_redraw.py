"""A key's redraw does not wait behind background loop work (ZETA-625)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.application.current import set_app
from prompt_toolkit.eventloop import utils as eventloop_utils
from prompt_toolkit.input import PipeInput
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput

from tests.support.owned import await_or_fail
from zeta.tui.key_bindings import FullScreenPromptSession

# Each spin is one event-loop pass with this coroutine ready, so the loop is
# never idle. A postponed redraw waits for an idle loop or its deadline.
BUSY_SPINS = 200


@asynccontextmanager
async def _running_prompt(
    monkeypatch: pytest.MonkeyPatch, key_bindings: KeyBindings | None = None
) -> AsyncIterator[tuple[Application[str], PipeInput]]:
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe, output=DummyOutput(), key_bindings=key_bindings
        )
        app = session.app
        rendered = asyncio.Event()
        app.after_render += lambda _app: rendered.set()
        task = asyncio.ensure_future(session.prompt_async())
        try:
            await await_or_fail(rendered.wait(), what="first render")
            # Freeze prompt-toolkit's postpone clock: a postponed redraw now
            # runs only when the loop has nothing else ready.
            monkeypatch.setattr(eventloop_utils, "time", SimpleNamespace(time=lambda: 0.0))
            yield app, pipe
        finally:
            if not app.is_done:
                app.exit(result="")
            await await_or_fail(task, what="prompt exit")


async def test_key_redraw_renders_while_loop_is_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _running_prompt(monkeypatch) as (app, pipe):
        before = app.render_counter
        pipe.send_text("a")
        for _ in range(BUSY_SPINS):
            await asyncio.sleep(0)
            if app.current_buffer.text == "a" and app.render_counter > before:
                break

        assert app.render_counter > before, "the key's redraw waited for an idle loop"
        assert app.current_buffer.text == "a"
        assert app.max_render_postpone_time == 0.01


async def test_background_invalidate_still_postpones(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _running_prompt(monkeypatch) as (app, _pipe):
        before = app.render_counter
        app.invalidate()
        for _ in range(BUSY_SPINS):
            await asyncio.sleep(0)

        assert app.render_counter == before, "a background redraw ran while the loop was busy"

        rendered = asyncio.Event()
        app.after_render += lambda _app: rendered.set()
        await await_or_fail(rendered.wait(), what="postponed redraw on an idle loop")
        assert app.render_counter == before + 1


async def test_postpone_is_restored_after_a_failing_key_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[float | None] = []
    bindings = KeyBindings()

    @bindings.add("c-t")
    def _fail(event) -> None:
        seen.append(event.app.max_render_postpone_time)
        raise RuntimeError("handler failed")

    async with _running_prompt(monkeypatch, bindings) as (app, _pipe):
        processor = app.key_processor
        with set_app(app):
            processor.feed(KeyPress(Keys.ControlT))
            with pytest.raises(RuntimeError, match="handler failed"):
                processor.process_keys()

        assert seen == [None]
        assert app.max_render_postpone_time == 0.01
