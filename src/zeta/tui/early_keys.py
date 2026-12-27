"""Keep the keys a user types while the TUI starts (ZETA-613).

Until prompt_toolkit puts the terminal in raw mode, the terminal is cooked: the
line discipline echoes each key and turns Enter (CR) into LF, which the TUI then
reads as ctrl+j (insert newline), so an early ``/status`` + Enter never ran.

``hold`` turns off echo and line buffering for the whole startup but keeps the
CR-to-LF translation, so every Enter typed before the TUI owns the terminal is
an LF, whether it came before or after ``hold``. ``hand_over`` stops the
translation, reads what is waiting, and gives it to prompt_toolkit as typeahead
with each LF as Enter. A ctrl+j typed during startup is an Enter too; once the
TUI owns the terminal, ctrl+j is unchanged. Keys typed before ``hold`` were
already echoed by the terminal.
"""

from __future__ import annotations

import os
import select
import termios
import tty
from collections.abc import Iterator
from contextlib import contextmanager

from prompt_toolkit.application.current import get_app_session
from prompt_toolkit.input.typeahead import store_typeahead
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.key_binding import KeyPress

_STDIN = 0
_cooked: list | None = None


@contextmanager
def hold(interactive: bool) -> Iterator[None]:
    """Keep startup keys unechoed and unbuffered; restore the terminal on every exit."""

    global _cooked
    if not interactive:
        yield
        return
    cooked = termios.tcgetattr(_STDIN)
    held = termios.tcgetattr(_STDIN)
    # ISIG stays on: ctrl+c during startup still interrupts.
    held[tty.LFLAG] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN)
    held[tty.CC][termios.VMIN] = 1
    held[tty.CC][termios.VTIME] = 0
    termios.tcsetattr(_STDIN, termios.TCSANOW, held)
    _cooked = cooked
    try:
        yield
    finally:
        _cooked = None
        termios.tcsetattr(_STDIN, termios.TCSANOW, cooked)


@contextmanager
def cooked() -> Iterator[None]:
    """Give a line prompt (``input()``) the normal terminal inside ``hold``."""

    if _cooked is None:
        yield
        return
    held = termios.tcgetattr(_STDIN)
    termios.tcsetattr(_STDIN, termios.TCSANOW, _cooked)
    try:
        yield
    finally:
        termios.tcsetattr(_STDIN, termios.TCSANOW, held)


def hand_over() -> None:
    """Queue the keys typed during startup for the TUI's first prompt."""

    if _cooked is None:
        return
    attrs = termios.tcgetattr(_STDIN)
    if not attrs[tty.IFLAG] & termios.ICRNL:
        return  # Already handed over: a later LF is a real ctrl+j.
    attrs[tty.IFLAG] &= ~termios.ICRNL
    termios.tcsetattr(_STDIN, termios.TCSANOW, attrs)
    pending = _read_pending()
    if not pending:
        return
    keys: list[KeyPress] = []
    parser = Vt100Parser(keys.append)
    parser.feed(pending.replace(b"\n", b"\r").decode("utf-8", "surrogateescape"))
    parser.flush()
    store_typeahead(get_app_session().input, keys)


def _read_pending() -> bytes:
    # select, not O_NONBLOCK: the terminal's file description is shared with the shell.
    chunks: list[bytes] = []
    while select.select([_STDIN], [], [], 0)[0]:
        chunk = os.read(_STDIN, 4096)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)
