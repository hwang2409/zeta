"""Best-effort OSC 9 + BEL on the TUI's terminal, never on the event loop.

The signal goes through a separate open of the terminal device, written by one
daemon thread. prompt-toolkit's output buffer and file are never touched, so a
backpressured or disconnected terminal can block or fail only this thread:
never a turn, an approval wait, or a render. At most ``MAX_PENDING`` signals
wait; more are dropped. The first write error stops signaling for the session.

Ordering: the bytes are an OSC 9 notice and a BEL, which move no cursor and set
no attribute, so where they fall between prompt-toolkit's writes does not change
the screen.
"""

from __future__ import annotations

import os
import queue
import threading

from ...agent.notifications import OPERATOR_NOTIFY_TEXT, OperatorNotifyKind


def terminal_signal(kind: OperatorNotifyKind) -> str:
    """OSC 9 desktop notification (BEL terminated) followed by a standalone BEL."""

    return f"\x1b]9;{OPERATOR_NOTIFY_TEXT[kind]}\x07\x07"


MAX_PENDING = 4
_write = os.write  # the one terminal write; tests stand a stuck or broken terminal in for it


class TerminalSignaler:
    def __init__(self, fd: int) -> None:
        # The device path, resolved now: the thread opens its own file description.
        self._path = os.ttyname(fd) if os.isatty(fd) else None
        self._pending: queue.Queue[str | None] = queue.Queue(MAX_PENDING)
        self._thread: threading.Thread | None = None
        self._closed = False

    @classmethod
    def for_output(cls, output: object) -> TerminalSignaler:
        try:
            fd = output.fileno()  # type: ignore[attr-defined]
        except (AttributeError, NotImplementedError, OSError, ValueError):
            fd = -1
        try:
            return cls(fd)
        except OSError:
            return cls(-1)

    def signal(self, kind: OperatorNotifyKind) -> None:
        """Queue one fixed signal; returns at once and never raises for terminal state."""

        if self._closed or self._path is None or kind not in OPERATOR_NOTIFY_TEXT:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="zeta-terminal-signal", daemon=True)
            self._thread.start()
        try:
            self._pending.put_nowait(terminal_signal(kind))
        except queue.Full:
            pass

    def close(self) -> None:
        """Stop without waiting: a thread blocked on a stuck terminal exits with the process."""

        self._closed = True
        try:
            self._pending.put_nowait(None)
        except queue.Full:
            pass

    def _run(self) -> None:
        assert self._path is not None
        try:
            fd = os.open(self._path, os.O_WRONLY | os.O_NOCTTY | os.O_CLOEXEC)
        except OSError:
            self._closed = True
            return
        try:
            while (item := self._pending.get()) is not None and not self._closed:
                data = item.encode("ascii")
                while data:
                    data = data[_write(fd, data):]
        except OSError:
            self._closed = True
        finally:
            os.close(fd)
