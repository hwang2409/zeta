"""Scripted TUI with the CI-load ordering of ZETA-130 made deterministic.

The retention card is published while the observer host starts (before the
full screen is active), and prompt-toolkit's patched-stdout flush thread is held
until the first full-screen paint, as a loaded machine can schedule it.
"""

from __future__ import annotations

import asyncio
import threading

from prompt_toolkit import patch_stdout, renderer

from zeta.remote.host import ObserverHost
from zeta.tui.cards import retention

from .scripted_tui import main

_painted = threading.Event()
_published = asyncio.Event()

_render = renderer.Renderer.render


def _render_then_signal(self, *args, **kwargs):
    result = _render(self, *args, **kwargs)
    _painted.set()
    return result


_write_and_flush = patch_stdout.StdoutProxy._write_and_flush


def _write_after_first_paint(self, loop, text):
    _painted.wait(10)
    return _write_and_flush(self, self._get_app_loop(), text)


_render_card = retention.render_retention_card


def _render_card_then_signal(projection):
    _published.set()
    return _render_card(projection)


_start_or_close = ObserverHost.start_or_close


async def _start_then_wait_for_card(self):
    error = await _start_or_close(self)
    await asyncio.wait_for(_published.wait(), 10)
    return error


renderer.Renderer.render = _render_then_signal
patch_stdout.StdoutProxy._write_and_flush = _write_after_first_paint
retention.render_retention_card = _render_card_then_signal
ObserverHost.start_or_close = _start_then_wait_for_card

if __name__ == "__main__":
    raise SystemExit(main())
