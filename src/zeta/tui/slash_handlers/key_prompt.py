"""Masked account input, isolated from composer history, paste, and editing."""

from __future__ import annotations

import asyncio

from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import (
    ConditionalKeyBindings,
    KeyBindings,
    KeyBindingsBase,
)
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout
from prompt_toolkit.widgets import Dialog, Label, TextArea

from ...accounts.static import MAX_API_KEY_LENGTH


class KeyPrompt:
    def __init__(self) -> None:
        self.result: asyncio.Future[str | None] | None = None
        self.field = TextArea(multiline=False, wrap_lines=False, height=1, password=True)
        # Do not use composer paste, clipboard, undo, history or external editor.
        bindings = KeyBindings()
        self.field.control.key_bindings = bindings

        def insert(event) -> None:
            buffer = event.current_buffer
            # Keep one overflow cell so the credential owner rejects an oversized key.
            room = MAX_API_KEY_LENGTH + 1 - len(buffer.text)
            if room:
                buffer.insert_text(event.data[:room])

        @bindings.add(Keys.Any, eager=True, save_before=lambda _: False)
        def type_character(event) -> None:
            if len(event.data) == 1 and event.data.isprintable():
                insert(event)

        @bindings.add(Keys.Vt100MouseEvent, eager=True, save_before=lambda _: False)
        @bindings.add(Keys.WindowsMouseEvent, eager=True, save_before=lambda _: False)
        def ignore_mouse(event) -> None:
            pass

        @bindings.add(Keys.BracketedPaste, eager=True, save_before=lambda _: False)
        def paste(event) -> None:
            insert(event)

        @bindings.add(Keys.Backspace, eager=True, save_before=lambda _: False)
        @bindings.add(Keys.ControlH, eager=True, save_before=lambda _: False)
        def erase(event) -> None:
            event.current_buffer.delete_before_cursor()

        @bindings.add(Keys.Enter, eager=True, save_before=lambda _: False)
        def submit(event) -> None:
            self.finish(event.app.layout, self.field.text)

        @bindings.add(Keys.Escape, eager=True, save_before=lambda _: False)
        @bindings.add(Keys.SIGINT, eager=True, save_before=lambda _: False)
        @bindings.add(Keys.ControlC, eager=True, save_before=lambda _: False)
        def cancel(event) -> None:
            self.finish(event.app.layout)

        panel = Dialog(
            title="API key (hidden)",
            body=HSplit([self.field, Label("enter save · esc cancel")]),
            modal=True,
        )
        self.container = ConditionalContainer(panel, filter=Condition(lambda: self.active))

    @property
    def active(self) -> bool:
        return self.result is not None and not self.result.done()

    def gate(self, bindings: KeyBindingsBase) -> ConditionalKeyBindings:
        """Disable composer bindings while the masked prompt owns input."""
        return ConditionalKeyBindings(bindings, Condition(lambda: not self.active))

    def open(self, layout: Layout) -> asyncio.Future[str | None]:
        self.result = asyncio.get_running_loop().create_future()
        layout.focus(self.field)
        return self.result

    def finish(self, layout: Layout, key: str | None = None) -> None:
        self.field.buffer.reset()
        if self.active:
            assert self.result is not None
            layout.focus_last()
            self.result.set_result(key)
