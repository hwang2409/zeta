"""Prompt-toolkit sessions and key bindings for the TUI.

The action-name → key remap layer lives at the top of this file (users author
it via the ``[keybindings]`` table in ``settings.toml`` — see ZETA-73).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Final

from prompt_toolkit import PromptSession
from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.cursor_shapes import CursorShape, CursorShapeConfig
from prompt_toolkit.enums import DEFAULT_BUFFER, EditingMode
from prompt_toolkit.filters import (
    Condition,
    emacs_mode,
    has_completions,
    has_focus,
    to_filter,
    vi_insert_mode,
    vi_navigation_mode,
)
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.bindings.vi import load_vi_bindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent, KeyProcessor
from prompt_toolkit.key_binding.vi_state import InputMode
from prompt_toolkit.keys import ALL_KEYS, Keys
from prompt_toolkit.layout import Dimension
from prompt_toolkit.output import Output

from ..input_redaction import redact_oauth_callbacks
from . import hyperlinks, scroll_diff
from .errors import TerminalRenderError
from .word_wrap import WordWrapWindow

# --- keybinding remap layer ------------------------------------------------


class KeybindingError(Exception):
    """Raised when a remap file names an unknown action or an unparseable key."""


# Canonical action names, in the order they appear in ``build_key_bindings``.
# The value is the default key sequence prompt-toolkit expects for the action;
# the same map doubles as the "valid actions" set for error messages.
DEFAULTS: Final[Mapping[str, tuple[str, ...]]] = {
    "submit": ("enter",),
    "insert-newline": ("c-j",),
    "interrupt": ("c-c",),
    "exit": ("c-d",),
    "retry": ("c-y",),
    "undo": ("c-u",),
    "paste": ("c-v",),
    "page-up": ("pageup",),
    "page-down": ("pagedown",),
    "search-start": ("c-f",),
    "history-search": ("c-r",),
    "transcript-previous-user": ("c-up",),
    "transcript-next-user": ("c-down",),
    # Folds or opens the lowest foldable card on screen (the name predates
    # folding; renaming it would break remap files). A click toggles any card.
    "toggle-agent": ("c-x", "c-o"),
    # Opens every loaded card, or folds them all when all are open. c-x c-a
    # would clash with the common tmux prefix c-a.
    "toggle-all-folds": ("c-x", "c-w"),
    "plan-mode-toggle": ("s-tab",),
    # Bash-style external-editor chord: opens $EDITOR (fallback vi) on the
    # composer buffer via prompt-toolkit's ``Buffer.open_in_editor``, which
    # handles terminal state around the round-trip. Works in both vi and
    # emacs editing modes; the vi ``v``-in-normal shortcut still applies.
    "open-editor": ("c-x", "c-e"),
    "voice-toggle": ("c-x", "c-v"),
    # Opens the attention-decisions popup. The default c-t shadows the Emacs
    # transpose-char editing chord; remap it (``open-decisions = "c-b"`` etc.)
    # to keep transpose. ``/decisions`` opens the same popup regardless.
    "open-decisions": ("c-t",),
}

ACTIONS: Final[frozenset[str]] = frozenset(DEFAULTS)


_MODIFIER_ALIASES: Final[Mapping[str, str]] = {
    "ctrl": "c",
    "control": "c",
    "c": "c",
    "shift": "s",
    "s": "s",
}


def parse_key_spec(spec: str) -> tuple[str, ...]:
    """Turn ``spec`` into a prompt-toolkit key tuple.

    Accepts ``c-r`` / ``ctrl-r`` / ``ctrl+r`` / ``Ctrl-R``, chords like
    ``c-x c-o``, and named keys such as ``pageup`` / ``f5`` / ``escape``.
    Raises :class:`KeybindingError` when any segment does not resolve.
    """

    if not isinstance(spec, str) or not spec.strip():
        raise KeybindingError("empty key spec")
    normalized: list[str] = []
    for segment in spec.split():
        canonical = _normalize_key_segment(segment)
        if canonical not in ALL_KEYS:
            raise KeybindingError(f"unknown key {segment!r}")
        normalized.append(canonical)
    return tuple(normalized)


def _normalize_key_segment(segment: str) -> str:
    lowered = segment.lower().replace("+", "-").replace("_", "-")
    if not lowered:
        raise KeybindingError("empty key segment")
    parts = lowered.split("-")
    if any(part == "" for part in parts):
        raise KeybindingError(f"invalid key spec {segment!r}")
    if len(parts) == 1:
        return parts[0]
    canonical: list[str] = []
    for modifier in parts[:-1]:
        if modifier not in _MODIFIER_ALIASES:
            raise KeybindingError(
                f"unknown modifier {modifier!r} in {segment!r}"
            )
        canonical.append(_MODIFIER_ALIASES[modifier])
    canonical.append(parts[-1])
    return "-".join(canonical)


def resolve_keybindings(
    user_map: Mapping[str, str] | None,
) -> dict[str, tuple[str, ...]]:
    """Return the final ``action -> key tuple`` map.

    Defaults from :data:`DEFAULTS` apply first; each user entry replaces the
    default for that action. Unknown action names or unparseable key specs
    raise :class:`KeybindingError` naming the valid actions so a typo does
    not silently disable a shortcut.
    """

    resolved: dict[str, tuple[str, ...]] = dict(DEFAULTS)
    if user_map:
        for action, spec in user_map.items():
            if action not in ACTIONS:
                valid = ", ".join(sorted(ACTIONS))
                raise KeybindingError(
                    f"keybindings: unknown action {action!r}; valid: {valid}"
                )
            try:
                resolved[action] = parse_key_spec(spec)
            except KeybindingError as exc:
                raise KeybindingError(
                    f"keybindings: {action!r} = {spec!r}: {exc}"
                ) from exc
    # Collision detection: a remap that lands on a key already owned by
    # another action means prompt-toolkit registers two handlers on the same
    # key and fires both — silent shadowing the user has no way to spot.
    # Fail loudly so a one-line typo does not turn `ctrl-y` into a coin flip
    # between submit and retry.
    reverse: dict[tuple[str, ...], list[str]] = {}
    for action, key_tuple in resolved.items():
        reverse.setdefault(key_tuple, []).append(action)
    for key_tuple, actions in reverse.items():
        if len(actions) > 1:
            a, b = sorted(actions)[:2]
            key_display = " ".join(key_tuple)
            raise KeybindingError(
                f"keybindings: {key_display!r} is bound to both "
                f"{a!r} and {b!r}; each key may only bind one action"
            )
    return resolved


# --- prompt-toolkit session/key wiring -------------------------------------

# Shift+Enter, Ctrl+Enter and Ctrl+Shift+Enter as xterm modifyOtherKeys
# reports them. prompt-toolkit parses all three as Enter (Keys.ControlM), so the
# submit binding tells them apart by the raw bytes: they steer the running turn.
STEER_ENTER_SEQUENCES = frozenset(
    {
        "\x1b[27;2;13~",
        "\x1b[27;5;13~",
        "\x1b[27;6;13~",
    }
)


# Mouse reporting modes prompt-toolkit turns on, cleared again by hand so a
# hard exit cannot leave the shell swallowing clicks.
MOUSE_OFF = b"\x1b[?1000l\x1b[?1003l\x1b[?1015l\x1b[?1006l"

# modifyOtherKeys level 1 makes a terminal report keys that have no legacy
# encoding (Shift+Enter) as CSI 27;mod;key~ and leaves every other key as is.
# Level 2 would turn Ctrl+letters into sequences prompt-toolkit cannot parse.
MODIFY_OTHER_KEYS_ON = "\x1b[>4;1m"
MODIFY_OTHER_KEYS_OFF = "\x1b[>4m"


def _enable_wheel_reporting(output: Output) -> None:
    """Report clicks and wheel ticks, but not pointer motion.

    prompt-toolkit's own `enable_mouse_support` also turns on ?1003h, which
    streams an event for every step of pointer motion across the terminal.
    The transcript only needs clicks and the wheel.
    """

    output.write_raw("\x1b[?1000h")  # click and wheel reporting
    output.write_raw("\x1b[?1015h")  # urxvt extended coordinates
    output.write_raw("\x1b[?1006h")  # SGR extended coordinates


def _report_modified_keys_with_paste(output: Output) -> None:
    """Switch modifyOtherKeys on and off together with bracketed paste.

    prompt-toolkit enables bracketed paste on the first render and disables it
    whenever it gives the terminal away (exit, Ctrl+Z, $EDITOR,
    run_in_terminal), so the other program always gets the default keys.
    """

    enable, disable = output.enable_bracketed_paste, output.disable_bracketed_paste

    def enable_both() -> None:
        enable()
        output.write_raw(MODIFY_OTHER_KEYS_ON)

    def disable_both() -> None:
        output.write_raw(MODIFY_OTHER_KEYS_OFF)
        disable()

    output.enable_bracketed_paste = enable_both
    output.disable_bracketed_paste = disable_both


# A key's own follow-up tasks (completer, suggestion, validation) finish within
# a few fast loop passes and invalidate again. This short postpone lets them
# join the key's draw (one draw per key; with no postpone a held key draws
# twice per key), but stops the 10 ms wait behind child streams or a history
# scan.
KEY_REDRAW_POSTPONE: Final = 0.0005


class _InputFirstKeyProcessor(KeyProcessor):
    """Draw what the user typed without waiting behind background work.

    prompt-toolkit postpones a redraw for up to `max_render_postpone_time`
    while other loop callbacks are ready, so a key's glyph can wait 10 ms.
    Invalidations made while keys are processed use `KEY_REDRAW_POSTPONE`;
    background invalidations keep the default postpone and its coalescing.
    """

    def process_keys(self) -> None:
        app = get_app()
        postpone = app.max_render_postpone_time
        app.max_render_postpone_time = KEY_REDRAW_POSTPONE
        try:
            super().process_keys()
        finally:
            app.max_render_postpone_time = postpone


def _guard_redraw(application: Application[str]) -> None:
    """Stop painting after a failure, including prompt-toolkit's final redraw."""

    redraw = application._redraw
    failed = False

    def redraw_or_exit(render_as_done: bool = False) -> None:
        nonlocal failed
        if failed:
            return
        try:
            redraw(render_as_done=render_as_done)
        except Exception as exc:
            failed = True
            error = TerminalRenderError(
                f"terminal rendering failed: {type(exc).__name__}: {exc}"
            )
            error.__cause__ = exc
            if application.future is not None and not application.future.done():
                # Resolve run_async instead of entering the event loop's
                # Enter-to-continue handler, which would redraw the broken UI.
                application.exit(exception=error)
            else:
                # The first failure can also occur during the final repaint.
                raise error from exc

    application._redraw = redraw_or_exit


class FullScreenPromptSession(PromptSession[str]):
    """Prompt session that owns the alternate screen for the whole app."""

    def _create_layout(self):
        layout = super()._create_layout()
        composer_window = next(
            window
            for window in layout.find_all_windows()
            if getattr(window.content, "buffer", None) is self.default_buffer
        )
        # PromptSession creates this Window internally. Keep its identity so
        # the layout focus and conditional containers remain valid.
        composer_window.__class__ = WordWrapWindow
        composer_window.height = Dimension(
            min=1, max=WordWrapWindow.MAX_COMPOSER_ROWS
        )
        composer_window.dont_extend_height = to_filter(True)
        return layout

    def _create_application(
        self, editing_mode: EditingMode, erase_when_done: bool
    ) -> Application[str]:
        application = super()._create_application(editing_mode, erase_when_done)
        application.ttimeoutlen, application.timeoutlen, application.cursor = (
            0.02,
            0.5,
            VimCursorShapeConfig(),
        )
        (
            application.full_screen,
            application.renderer.full_screen,
            application.erase_when_done,
        ) = True, True, False
        hyperlinks.install(application.output, application.layout.container)
        scroll_diff.install(application.output)
        application.output.enable_mouse_support = partial(
            _enable_wheel_reporting, application.output
        )
        _report_modified_keys_with_paste(application.output)
        _guard_redraw(application)
        application.key_processor.__class__ = _InputFirstKeyProcessor
        return application

    def restore_terminal(self) -> None:
        """Restore the shell viewport after prompt-toolkit exits."""

        import os
        import sys

        self.app.output.disable_mouse_support()
        self.app.output.write_raw(MODIFY_OTHER_KEYS_OFF)
        # A draw that died mid-write must not leave a scroll region behind.
        # This runs on the main screen (prompt-toolkit has already left the
        # alternate screen), and DECSTBM homes the cursor, so save and restore it.
        self.app.output.write_raw(f"\x1b7{scroll_diff.RESET_SCROLL_REGION}\x1b8")
        self.app.output.quit_alternate_screen()
        self.app.output.show_cursor()
        self.app.output.flush()
        stdout = sys.__stdout__
        if stdout.isatty():
            try:
                os.write(
                    stdout.fileno(),
                    MOUSE_OFF
                    + MODIFY_OTHER_KEYS_OFF.encode()
                    + b"\x1b[?1049l\x1b[?25h",
                )
            except OSError:
                pass


class VimCursorShapeConfig(CursorShapeConfig):
    """Use a beam in insert mode and a block in every other vi mode.

    ``ZETA_VERTICAL_BAR=0`` (or ``false``/``no``/``off``) keeps the block in
    insert mode too.
    """

    def __init__(self) -> None:
        value = os.environ.get("ZETA_VERTICAL_BAR", "1").strip().lower()
        self._insert_beam = value not in {"0", "false", "no", "off"}

    def get_cursor_shape(self, application: Application[Any]) -> CursorShape:
        if getattr(application, "editing_mode", None) is not EditingMode.VI:
            return CursorShape._NEVER_CHANGE
        if self._insert_beam and getattr(application.vi_state, "input_mode", None) in {
            InputMode.INSERT,
            InputMode.INSERT_MULTIPLE,
        }:
            return CursorShape.BEAM
        return CursorShape.BLOCK


def build_key_bindings(
    *,
    on_interrupt: Callable[[], None],
    on_exit: Callable[[], None],
    on_submit: Callable[[str, bool], bool | None] | None = None,
    on_paste: Callable[[KeyPressEvent], None] | None = None,
    on_status_close: Callable[[], None] | None = None,
    status_active: Callable[[], bool] | None = None,
    on_status_scroll: Callable[[int], None] | None = None,
    on_status_page: Callable[[int], None] | None = None,
    on_status_top: Callable[[], None] | None = None,
    on_status_bottom: Callable[[], None] | None = None,
    on_status_action: Callable[[str], None] | None = None,
    tasks_active: Callable[[], bool] | None = None,
    on_tasks_key: Callable[[str], None] | None = None,
    decisions_active: Callable[[], bool] | None = None,
    decisions_answering: Callable[[], bool] | None = None,
    on_decisions_open: Callable[[], None] | None = None,
    on_decisions_key: Callable[[str], None] | None = None,
    telemetry_active: Callable[[], bool] | None = None,
    on_telemetry_key: Callable[[str], None] | None = None,
    on_page_up: Callable[[], None] | None = None,
    on_page_down: Callable[[], None] | None = None,
    on_history_bottom: Callable[[], None] | None = None,
    on_finder_open: Callable[[], None] | None = None,
    on_history_previous: Callable[[Buffer], None],
    on_history_next: Callable[[Buffer], None],
    history_navigation_active: Callable[[], bool] | None = None,
    on_history_detach: Callable[[], None] | None = None,
    on_history_finder_open: Callable[[Buffer], None] | None = None,
    finder_active: Callable[[], bool] | None = None,
    history_finder_active: Callable[[], bool] | None = None,
    on_finder_move: Callable[[int], None] | None = None,
    on_finder_accept: Callable[[], None] | None = None,
    on_finder_cancel: Callable[[], None] | None = None,
    on_finder_toggle_preview: Callable[[], None] | None = None,
    search_active: Callable[[], bool] | None = None,
    on_search_next: Callable[[], None] | None = None,
    on_search_previous: Callable[[], None] | None = None,
    on_search_end: Callable[[], None] | None = None,
    on_previous_user: Callable[[], None] | None = None,
    on_next_user: Callable[[], None] | None = None,
    on_toggle_agent: Callable[[], None] | None = None,
    on_toggle_all_folds: Callable[[], None] | None = None,
    on_voice_toggle: Callable[[], None] | None = None,
    on_voice_cancel: Callable[[], None] | None = None,
    voice_active: Callable[[], bool] | None = None,
    on_retry: Callable[[], None] | None = None,
    retry_available: Callable[[], bool] | None = None,
    on_undo: Callable[[], None] | None = None,
    append_history: bool = True,
    on_approve: Callable[[], None] | None = None,
    on_deny: Callable[[], None] | None = None,
    approval_active: Callable[[], bool] | None = None,
    on_plan_toggle: Callable[[], None] | None = None,
    on_scroll_up: Callable[[], None] | None = None,
    on_scroll_down: Callable[[], None] | None = None,
    on_picker_move: Callable[[int], None] | None = None,
    on_picker_select: Callable[[], None] | None = None,
    on_picker_cancel: Callable[[], None] | None = None,
    on_picker_default: Callable[[], None] | None = None,
    on_picker_login: Callable[[], None] | None = None,
    on_picker_logout: Callable[[], None] | None = None,
    on_picker_rename: Callable[[], None] | None = None,
    on_picker_refresh: Callable[[], None] | None = None,
    picker_active: Callable[[], bool] | None = None,
    picker_loading: Callable[[], bool] | None = None,
    on_agent_list_down: Callable[[], None] | None = None,
    agent_list_active: Callable[[], bool] | None = None,
    on_agent_list_move: Callable[[int], None] | None = None,
    on_agent_list_open: Callable[[], None] | None = None,
    on_agent_list_back: Callable[[], None] | None = None,
    on_agent_navigation_exit: Callable[[], None] | None = None,
    child_view_active: Callable[[], bool] | None = None,
    child_view_focused: Callable[[], bool] | None = None,
    on_child_view_back: Callable[[], None] | None = None,
    on_child_view_down: Callable[[], None] | None = None,
    child_view_has_list: Callable[[], bool] | None = None,
    on_child_view_scroll: Callable[[int], None] | None = None,
    on_child_view_half_page: Callable[[int], None] | None = None,
    on_child_view_top: Callable[[], None] | None = None,
    on_child_view_bottom: Callable[[], None] | None = None,
    composer_agent_navigation_ready: Callable[[], bool] | None = None,
    interaction_ready: Callable[[], bool] | None = None,
    uncancellable_step: Callable[[], bool] | None = None,
    on_uncancellable_key: Callable[[], None] | None = None,
    resume_choice_count: Callable[[], int] | None = None,
    on_resume_choice: Callable[[int], None] | None = None,
    key_remap: Mapping[str, str] | None = None,
) -> KeyBindings:
    """Build the small key map used by the full-screen composer."""

    resolved_keys = resolve_keybindings(key_remap)
    bindings = KeyBindings()
    escape_chord_pending = False
    escape_chord_cursor_position: int | None = None
    history_navigation_buffer: Buffer | None = None

    def track_history_buffer(buffer: Buffer) -> None:
        nonlocal history_navigation_buffer
        if history_navigation_buffer is buffer:
            return
        history_navigation_buffer = buffer

        def detach_history_navigation(_buffer: Buffer) -> None:
            if on_history_detach is not None:
                on_history_detach()

        buffer.on_text_changed += detach_history_navigation

    @Condition
    def vi_insert_history_navigation() -> bool:
        app = get_app()
        buffer = app.current_buffer
        track_history_buffer(buffer)
        return vi_insert_mode()

    @Condition
    def emacs_history_navigation() -> bool:
        app = get_app()
        track_history_buffer(app.current_buffer)
        return app.editing_mode is EditingMode.EMACS

    @Condition
    def full_screen_mode() -> bool:
        return get_app().full_screen

    @Condition
    def interactions_enabled() -> bool:
        return interaction_ready is None or interaction_ready()

    @Condition
    def retry_ready() -> bool:
        return (
            interactions_enabled()
            and on_retry is not None
            and (retry_available is None or retry_available())
        )

    @Condition
    def status_card_mode() -> bool:
        return full_screen_mode() and status_active is not None and status_active()

    @Condition
    def tasks_panel_mode() -> bool:
        return full_screen_mode() and tasks_active is not None and tasks_active()

    @Condition
    def decisions_panel_mode() -> bool:
        return (
            full_screen_mode()
            and decisions_active is not None
            and decisions_active()
        )

    @Condition
    def decisions_answer_mode() -> bool:
        return (
            decisions_panel_mode()
            and decisions_answering is not None
            and decisions_answering()
        )

    @Condition
    def telemetry_panel_mode() -> bool:
        return (
            full_screen_mode()
            and telemetry_active is not None
            and telemetry_active()
        )

    @Condition
    def finder_mode() -> bool:
        # Not gated on startup: ctrl+f and ctrl+r open it then, and while it is
        # open Enter must stay its own, never the composer's submit.
        return (
            full_screen_mode()
            and finder_active is not None
            and finder_active()
        )

    @Condition
    def history_finder_mode() -> bool:
        return (
            finder_mode()
            and history_finder_active is not None
            and history_finder_active()
        )

    @Condition
    def panel_mode() -> bool:
        # Any transient overlay that owns the keyboard. Composer keys stay
        # suppressed for all of them; each overlay then adds its own bindings.
        return (
            status_card_mode()
            or tasks_panel_mode()
            or decisions_panel_mode()
            or telemetry_panel_mode()
            or finder_mode()
        )

    @Condition
    def transcript_search_mode() -> bool:
        # The post-jump highlight navigation: active after the finder lands on a
        # match, where the next/previous keys step through occurrences.
        return (
            interactions_enabled()
            and full_screen_mode()
            and search_active is not None
            and search_active()
        )

    @Condition
    def composer_focused() -> bool:
        return has_focus(DEFAULT_BUFFER)()

    @Condition
    def composer_vi_navigation_mode() -> bool:
        return (
            has_focus(DEFAULT_BUFFER)()
            and get_app().editing_mode is EditingMode.VI
            and get_app().vi_state.input_mode is InputMode.NAVIGATION
        )

    # prompt_toolkit's built-in search remains disabled; Zeta owns history
    # search in Emacs and vi insert modes through the remappable action below.
    @bindings.add("c-s", filter=composer_focused, eager=True)
    def disable_forward_history_search(_event: KeyPressEvent) -> None:
        pass

    if resolved_keys["history-search"] != ("c-r",):

        @bindings.add(
            "c-r",
            filter=composer_focused & ~composer_vi_navigation_mode,
            eager=True,
        )
        def disable_default_history_search(_event: KeyPressEvent) -> None:
            pass

    @bindings.add(
        *resolved_keys["history-search"],
        filter=composer_focused & ~composer_vi_navigation_mode & ~panel_mode,
        eager=True,
    )
    def open_history_finder(event: KeyPressEvent) -> None:
        event.current_buffer.cancel_completion()
        if on_history_finder_open is not None and get_app().full_screen:
            on_history_finder_open(event.current_buffer)

    # Vi navigation ctrl+r is redo; keep it once the search binding is gone.
    # save_before=False: the default undo snapshot would clear the redo stack.
    @bindings.add(
        "c-r",
        filter=composer_vi_navigation_mode,
        eager=True,
        save_before=lambda _event: False,
    )
    def vi_redo(event: KeyPressEvent) -> None:
        for _ in range(event.arg):
            event.current_buffer.redo()

    @bindings.add("/", filter=composer_vi_navigation_mode, eager=True)
    @bindings.add("?", filter=composer_vi_navigation_mode, eager=True)
    def disable_vi_history_search(_event: KeyPressEvent) -> None:
        pass

    @Condition
    def transcript_search_navigation_mode() -> bool:
        return transcript_search_mode()

    @Condition
    def agent_list_mode() -> bool:
        return interactions_enabled() and agent_list_active is not None and agent_list_active()

    @Condition
    def child_view_mode() -> bool:
        if not interactions_enabled():
            return False
        if child_view_focused is not None:
            return child_view_focused()
        return child_view_active is not None and child_view_active()

    @Condition
    def composer_in_child_view() -> bool:
        return (
            interactions_enabled()
            and has_focus(DEFAULT_BUFFER)()
            and child_view_active is not None
            and child_view_active()
        )

    @Condition
    def composer_agent_list_down() -> bool:
        return (
            interactions_enabled()
            and full_screen_mode()
            and has_focus(DEFAULT_BUFFER)()
            and composer_agent_navigation_ready is not None
            and composer_agent_navigation_ready()
            and not has_completions()
        )

    def insert_newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add(Keys.BracketedPaste, filter=has_focus(DEFAULT_BUFFER) & ~panel_mode)
    def paste_text(event: KeyPressEvent) -> None:
        text = event.data.replace("\r\n", "\n").replace("\r", "\n")
        event.current_buffer.insert_text(redact_oauth_callbacks(text))

    @bindings.add(*resolved_keys["submit"], filter=~panel_mode)
    def submit(event: KeyPressEvent) -> None:
        nonlocal escape_chord_cursor_position, escape_chord_pending
        if escape_chord_pending:
            escape_chord_pending = False
            if escape_chord_cursor_position is not None:
                event.current_buffer.cursor_position = escape_chord_cursor_position
            escape_chord_cursor_position = None
            event.app.vi_state.input_mode = InputMode.INSERT
            insert_newline(event)
            return
        if on_submit is not None:
            buffer = event.current_buffer
            if append_history:
                buffer.append_to_history()
            accepted = on_submit(
                buffer.text, event.data in STEER_ENTER_SEQUENCES
            )
            if accepted is not False:
                buffer.reset()
        else:
            event.current_buffer.validate_and_handle()

    @bindings.add(*resolved_keys["insert-newline"], filter=~panel_mode)
    def newline(event: KeyPressEvent) -> None:
        insert_newline(event)

    if on_retry is not None:

        @bindings.add(*resolved_keys["retry"], filter=retry_ready & ~panel_mode, eager=True)
        def retry(event: KeyPressEvent) -> None:
            del event
            on_retry()

    if on_undo is not None:

        @bindings.add(*resolved_keys["undo"], filter=~panel_mode, eager=True)
        def undo(event: KeyPressEvent) -> None:
            del event
            on_undo()

    if on_paste is not None:

        @bindings.add(
            *resolved_keys["paste"], filter=~interactions_enabled, eager=True
        )
        def blocked_paste(event: KeyPressEvent) -> None:
            del event

        @bindings.add(
            *resolved_keys["paste"], filter=interactions_enabled & ~panel_mode
        )
        def paste(event: KeyPressEvent) -> None:
            on_paste(event)

    @bindings.add("escape", "enter", filter=~panel_mode)
    def alt_enter(event: KeyPressEvent) -> None:
        insert_newline(event)

    if on_status_close is not None:
        @bindings.add(Keys.Escape, filter=status_card_mode, eager=True)
        def close_status(event: KeyPressEvent) -> None:
            del event
            on_status_close()

    if on_status_scroll is not None:
        @bindings.add("up", filter=status_card_mode, eager=True)
        def status_up(event: KeyPressEvent) -> None:
            del event
            on_status_scroll(-1)

        @bindings.add("down", filter=status_card_mode, eager=True)
        def status_down(event: KeyPressEvent) -> None:
            del event
            on_status_scroll(1)

        @bindings.add("j", filter=status_card_mode, eager=True)
        def status_j(event: KeyPressEvent) -> None:
            del event
            on_status_scroll(1)

        @bindings.add("k", filter=status_card_mode, eager=True)
        def status_k(event: KeyPressEvent) -> None:
            del event
            on_status_scroll(-1)

    if on_status_action is not None:
        for action_key in ("enter", "a", "e", "t", "l", "o", "d", "T"):
            @bindings.add(action_key, filter=status_card_mode, eager=True)
            def status_action(event: KeyPressEvent, key: str = action_key) -> None:
                del event
                on_status_action(key)

    if on_status_page is not None:
        @bindings.add("pageup", filter=status_card_mode, eager=True)
        def status_page_up(event: KeyPressEvent) -> None:
            del event
            on_status_page(-1)

        @bindings.add("pagedown", filter=status_card_mode, eager=True)
        def status_page_down(event: KeyPressEvent) -> None:
            del event
            on_status_page(1)

    if on_status_top is not None:
        @bindings.add("home", filter=status_card_mode, eager=True)
        def status_home(event: KeyPressEvent) -> None:
            del event
            on_status_top()

    if on_status_bottom is not None:
        @bindings.add("end", filter=status_card_mode, eager=True)
        def status_end(event: KeyPressEvent) -> None:
            del event
            on_status_bottom()

    if on_tasks_key is not None:
        # One dispatch for the whole panel keeps the view model the single owner
        # of mode-dependent behavior (list selection vs. detail scroll, the
        # one-key kill confirm, and escape-as-back-or-close).
        for tasks_key_name in (
            "up", "down", "j", "enter", "k", "n",
            "pageup", "pagedown", "home", "end",
        ):
            @bindings.add(tasks_key_name, filter=tasks_panel_mode, eager=True)
            def tasks_key(event: KeyPressEvent, key: str = tasks_key_name) -> None:
                del event
                on_tasks_key(key)

        @bindings.add(Keys.Escape, filter=tasks_panel_mode, eager=True)
        def tasks_escape(event: KeyPressEvent) -> None:
            del event
            on_tasks_key("escape")

    if on_telemetry_key is not None:
        for telemetry_key_name in (
            "up", "down", "j", "k", "pageup", "pagedown", "home", "end", "f", "g",
        ):
            @bindings.add(telemetry_key_name, filter=telemetry_panel_mode, eager=True)
            def telemetry_key(event: KeyPressEvent, key: str = telemetry_key_name) -> None:
                del event
                on_telemetry_key(key)

        @bindings.add(Keys.Escape, filter=telemetry_panel_mode, eager=True)
        def telemetry_escape(event: KeyPressEvent) -> None:
            del event
            on_telemetry_key("escape")

    if on_decisions_open is not None:

        @bindings.add(
            *resolved_keys["open-decisions"],
            filter=full_screen_mode & ~panel_mode,
            eager=True,
        )
        def open_decisions(event: KeyPressEvent) -> None:
            del event
            on_decisions_open()

    if on_decisions_key is not None:
        for decisions_key_name in (
            "up", "down", "j", "k", "pageup", "pagedown", "enter", "a", "d", "x", "f", "backspace",
            "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ):

            @bindings.add(
                decisions_key_name,
                filter=decisions_panel_mode & ~decisions_answer_mode,
                eager=True,
            )
            def decisions_key(event: KeyPressEvent, key: str = decisions_key_name) -> None:
                del event
                on_decisions_key(key)

        for decisions_page_key in ("pageup", "pagedown", "tab", "s-tab", "c-s"):
            @bindings.add(decisions_page_key, filter=decisions_answer_mode, eager=True)
            def decisions_answer_page(
                event: KeyPressEvent, key: str = decisions_page_key
            ) -> None:
                del event
                on_decisions_key(key)

        @bindings.add(Keys.Escape, filter=decisions_panel_mode, eager=True)
        def decisions_escape(event: KeyPressEvent) -> None:
            if (
                decisions_answering is not None
                and decisions_answering()
                and get_app().editing_mode is EditingMode.VI
                and get_app().vi_state.input_mode is InputMode.INSERT
            ):
                get_app().vi_state.input_mode = InputMode.NAVIGATION
                return
            del event
            on_decisions_key("escape")

        @bindings.add("enter", filter=decisions_answer_mode, eager=True)
        def decisions_answer_submit(event: KeyPressEvent) -> None:
            del event
            on_decisions_key("enter")

    @Condition
    def slash_popup_open() -> bool:
        app = get_app()
        state = app.current_buffer.complete_state
        if state is None or not state.completions:
            return False
        prefix = state.original_document.text_before_cursor
        return (
            prefix.startswith("/")
            and not any(char.isspace() for char in prefix)
            and not app.key_processor.input_queue
        )

    @bindings.add(
        Keys.Escape,
        filter=full_screen_mode & composer_focused & emacs_mode & slash_popup_open & ~panel_mode,
        eager=True,
        save_before=lambda _: False,
    )
    def dismiss_slash_popup(event: KeyPressEvent) -> None:
        # Keep the current document; cancel_completion would revert a selected row.
        event.current_buffer.complete_state = None

    native_escape = next(
        binding
        for binding in load_vi_bindings().bindings
        if binding.keys == (Keys.Escape,)
    )

    bindings.add(Keys.Escape, filter=native_escape.filter & ~full_screen_mode)(native_escape)

    @bindings.add(
        Keys.Escape,
        filter=full_screen_mode
        & ~panel_mode
        & (native_escape.filter | child_view_mode | agent_list_mode | transcript_search_mode),
        eager=True,
    )
    def escape(event: KeyPressEvent) -> None:
        nonlocal escape_chord_cursor_position, escape_chord_pending
        if child_view_mode():
            if on_agent_navigation_exit is not None:
                on_agent_navigation_exit()
            return
        if agent_list_mode():
            if on_agent_navigation_exit is not None:
                on_agent_navigation_exit()
            return
        if transcript_search_mode():
            if on_search_end is not None:
                on_search_end()
            return
        # Plain NORMAL only: VISUAL or a pending operator first only clears itself.
        leaves_child_view = (
            composer_in_child_view() and composer_vi_navigation_mode() and vi_navigation_mode()
        )
        escape_chord_cursor_position = event.current_buffer.cursor_position
        native_escape.call(event)
        next_key = next(iter(event.key_processor.input_queue), None)
        escape_chord_pending = next_key is not None and next_key.key == Keys.Enter
        if not escape_chord_pending:
            escape_chord_cursor_position = None
            # Vim NORMAL Escape in a child view's composer returns to root.
            if leaves_child_view and on_agent_navigation_exit is not None:
                on_agent_navigation_exit()

    @Condition
    def lone_escape() -> bool:
        # A terminal sends Alt+key as Escape and the key in one read, so that key
        # is already queued here; an Escape typed on its own has nothing behind it.
        return not get_app().key_processor.input_queue

    # Eager, so an Emacs Escape typed on its own acts at once instead of waiting
    # timeoutlen as a meta prefix that turns the next typed key into Alt+key
    # (Escape then "/help" ran Alt+/ and left "help"). Alt chords still match.
    @bindings.add(
        Keys.Escape,
        filter=full_screen_mode
        & ~panel_mode
        & emacs_mode
        & composer_focused
        & ~has_completions
        & ~transcript_search_mode
        & lone_escape,
        eager=True,
    )
    def emacs_escape(event: KeyPressEvent) -> None:
        del event
        if composer_in_child_view() and on_agent_navigation_exit is not None:
            on_agent_navigation_exit()

    if uncancellable_step is not None and on_uncancellable_key is not None:

        # A workspace restore or snapshot cannot stop: Escape says so instead of
        # switching the vim mode or dismissing anything under the running step.
        @bindings.add(
            Keys.Escape,
            filter=full_screen_mode
            & ~panel_mode
            & composer_focused
            & ~child_view_mode
            & ~agent_list_mode
            & ~transcript_search_mode
            & Condition(uncancellable_step),
            eager=True,
        )
        def escape_during_uncancellable_step(event: KeyPressEvent) -> None:
            del event
            on_uncancellable_key()

    if on_agent_list_down is not None:

        @bindings.add("down", filter=composer_agent_list_down & ~panel_mode, eager=True)
        def focus_agent_list(event: KeyPressEvent) -> None:
            del event
            on_agent_list_down()

    if on_agent_list_move is not None:

        @bindings.add("j", filter=agent_list_mode & ~panel_mode, eager=True)
        def agent_list_next(event: KeyPressEvent) -> None:
            del event
            on_agent_list_move(1)

        @bindings.add("k", filter=agent_list_mode & ~panel_mode, eager=True)
        def agent_list_previous(event: KeyPressEvent) -> None:
            del event
            on_agent_list_move(-1)

        @bindings.add("down", filter=agent_list_mode & ~panel_mode, eager=True)
        def agent_list_down(event: KeyPressEvent) -> None:
            del event
            on_agent_list_move(1)

        @bindings.add("up", filter=agent_list_mode & ~panel_mode, eager=True)
        def agent_list_up(event: KeyPressEvent) -> None:
            del event
            on_agent_list_move(-1)

    if on_agent_list_open is not None:

        @bindings.add("enter", filter=agent_list_mode & ~panel_mode, eager=True)
        def open_agent_list_entry(event: KeyPressEvent) -> None:
            del event
            on_agent_list_open()

        @bindings.add("l", filter=agent_list_mode & ~panel_mode, eager=True)
        def open_agent_list_entry_vim(event: KeyPressEvent) -> None:
            del event
            on_agent_list_open()

    if on_agent_list_back is not None:

        @bindings.add("h", filter=agent_list_mode & ~panel_mode, eager=True)
        def back_from_agent_list(event: KeyPressEvent) -> None:
            del event
            on_agent_list_back()

    @Condition
    def printable_key() -> bool:
        keys = get_app().key_processor.key_buffer
        if len(keys) != 1 or isinstance(keys[0].key, Keys):
            return False
        key = keys[0].key
        # y and n stay approval keys: typed into the composer while a card is off
        # the screen, they would keep the next y from answering it.
        return len(key) == 1 and key.isprintable() and key not in ("y", "n")

    # A printable key the child transcript or the agent list does not bind is
    # typed into the composer, never dropped. Vim i and a only enter INSERT.
    @bindings.add(
        Keys.Any,
        filter=(child_view_mode | agent_list_mode) & ~panel_mode & printable_key,
        eager=True,
    )
    def compose_from_navigation(event: KeyPressEvent) -> None:
        event.app.layout.focus(DEFAULT_BUFFER)
        event.app.vi_state.input_mode = InputMode.INSERT
        if not (event.app.editing_mode is EditingMode.VI and event.data in ("i", "a")):
            event.app.current_buffer.insert_text(event.data)

    if on_child_view_back is not None:

        @bindings.add("h", filter=child_view_mode & ~panel_mode, eager=True)
        def back_from_child_view(event: KeyPressEvent) -> None:
            del event
            on_child_view_back()

    if on_child_view_scroll is not None:

        @bindings.add("j", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_next(event: KeyPressEvent) -> None:
            del event
            on_child_view_scroll(1)

        @bindings.add("k", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_previous(event: KeyPressEvent) -> None:
            del event
            on_child_view_scroll(-1)

        @bindings.add("up", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_up(event: KeyPressEvent) -> None:
            del event
            on_child_view_scroll(-1)

    if on_child_view_down is not None:

        @bindings.add("down", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_down(event: KeyPressEvent) -> None:
            del event
            if (
                child_view_has_list is not None
                and not child_view_has_list()
                and on_child_view_scroll is not None
            ):
                on_child_view_scroll(1)
                return
            on_child_view_down()

    if on_child_view_half_page is not None:

        @bindings.add("c-d", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_page_down(event: KeyPressEvent) -> None:
            del event
            on_child_view_half_page(1)

        @bindings.add("c-u", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_page_up(event: KeyPressEvent) -> None:
            del event
            on_child_view_half_page(-1)

        @bindings.add("pagedown", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_full_page_down(event: KeyPressEvent) -> None:
            del event
            on_child_view_half_page(2)

        @bindings.add("pageup", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_full_page_up(event: KeyPressEvent) -> None:
            del event
            on_child_view_half_page(-2)

    if on_child_view_top is not None:

        @bindings.add("g", filter=child_view_mode & ~panel_mode, eager=True)
        @bindings.add("home", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_top_key(event: KeyPressEvent) -> None:
            del event
            on_child_view_top()

    if on_child_view_bottom is not None:

        @bindings.add("G", filter=child_view_mode & ~panel_mode, eager=True)
        @bindings.add("end", filter=child_view_mode & ~panel_mode, eager=True)
        def child_view_bottom_key(event: KeyPressEvent) -> None:
            del event
            on_child_view_bottom()

    history_navigation_filter = (
        vi_insert_history_navigation | emacs_history_navigation
    ) & ~has_completions

    @bindings.add("up", filter=history_navigation_filter & ~panel_mode)
    def history_up(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        navigating = (
            history_navigation_active is not None and history_navigation_active()
        )
        if (
            not navigating
            and buffer.text
            and buffer.document.cursor_position_row > 0
        ):
            buffer.auto_up()
            return
        on_history_previous(buffer)

    @bindings.add("down", filter=history_navigation_filter & ~panel_mode)
    def history_down(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        navigating = (
            history_navigation_active is not None and history_navigation_active()
        )
        if not navigating:
            if buffer.document.cursor_position_row < buffer.document.line_count - 1:
                buffer.auto_down()
            return
        on_history_next(buffer)

    @bindings.add(Keys.SIGINT, filter=~panel_mode)
    @bindings.add(*resolved_keys["interrupt"], filter=~panel_mode)
    def interrupt(event: KeyPressEvent) -> None:
        on_interrupt()
        event.current_buffer.reset()

    @bindings.add(*resolved_keys["exit"], filter=~panel_mode)
    def exit_prompt(event: KeyPressEvent) -> None:
        event.app.output.reset_cursor_shape()
        event.app.output.flush()
        on_exit()
        if event.app.future is not None and not event.app.future.done():
            event.app.exit(exception=EOFError())

    if on_page_up is not None:

        @bindings.add(*resolved_keys["page-up"], filter=~panel_mode)
        def page_up(event: KeyPressEvent) -> None:
            del event
            on_page_up()

    if on_page_down is not None:

        @bindings.add(*resolved_keys["page-down"], filter=~panel_mode)
        def page_down(event: KeyPressEvent) -> None:
            del event
            on_page_down()

    if on_history_bottom is not None:
        # At the composer's end these keys have nothing to edit, so they go to the transcript tail.
        composer_at_end = Condition(lambda: get_app().current_buffer.document.is_cursor_at_the_end)

        @bindings.add("end", filter=composer_at_end & ~panel_mode)
        @bindings.add("c-end", filter=composer_at_end & ~panel_mode)
        def history_bottom(event: KeyPressEvent) -> None:
            del event
            on_history_bottom()

    if on_finder_open is not None:

        @bindings.add(*resolved_keys["search-start"], filter=full_screen_mode & ~panel_mode, eager=True)
        def open_message_finder(event: KeyPressEvent) -> None:
            event.current_buffer.cancel_completion()
            on_finder_open()

    if on_finder_move is not None:

        @bindings.add(
            *resolved_keys["history-search"],
            filter=history_finder_mode,
            eager=True,
        )
        def history_finder_older(event: KeyPressEvent) -> None:
            del event
            on_finder_move(1)

    if on_finder_move is not None:

        @bindings.add("down", filter=finder_mode, eager=True)
        @bindings.add("c-n", filter=finder_mode, eager=True)
        @bindings.add("c-j", filter=finder_mode, eager=True)
        def finder_next(event: KeyPressEvent) -> None:
            del event
            on_finder_move(1)

        @bindings.add("up", filter=finder_mode, eager=True)
        @bindings.add("c-p", filter=finder_mode, eager=True)
        @bindings.add("c-k", filter=finder_mode, eager=True)
        def finder_previous(event: KeyPressEvent) -> None:
            del event
            on_finder_move(-1)

    if on_finder_accept is not None:

        @bindings.add("enter", filter=finder_mode, eager=True)
        def finder_accept(event: KeyPressEvent) -> None:
            del event
            on_finder_accept()

    if on_finder_cancel is not None:

        @bindings.add(Keys.Escape, filter=finder_mode, eager=True)
        @bindings.add("c-c", filter=finder_mode, eager=True)
        @bindings.add("c-g", filter=finder_mode, eager=True)
        def finder_cancel(event: KeyPressEvent) -> None:
            if (
                get_app().editing_mode is EditingMode.VI
                and get_app().vi_state.input_mode is InputMode.INSERT
                and event.key_sequence[0].key == Keys.Escape
            ):
                get_app().vi_state.input_mode = InputMode.NAVIGATION
                return
            del event
            on_finder_cancel()

    if on_finder_toggle_preview is not None:

        @bindings.add("tab", filter=finder_mode, eager=True)
        def finder_toggle_preview(event: KeyPressEvent) -> None:
            del event
            on_finder_toggle_preview()

    if on_search_next is not None:

        @bindings.add("n", filter=transcript_search_navigation_mode, eager=True)
        def next_transcript_match(event: KeyPressEvent) -> None:
            del event
            on_search_next()

        @bindings.add("enter", filter=transcript_search_navigation_mode, eager=True)
        def next_transcript_match_enter(event: KeyPressEvent) -> None:
            del event
            on_search_next()

    if on_search_previous is not None:

        @bindings.add("N", filter=transcript_search_navigation_mode, eager=True)
        def previous_transcript_match(event: KeyPressEvent) -> None:
            del event
            on_search_previous()

    if on_search_end is not None:

        @bindings.add(Keys.Escape, filter=transcript_search_navigation_mode & ~panel_mode, eager=True)
        def end_transcript_search(event: KeyPressEvent) -> None:
            del event
            on_search_end()

    if on_previous_user is not None:

        @bindings.add(*resolved_keys["transcript-previous-user"], filter=full_screen_mode & ~panel_mode, eager=True)
        def previous_user(event: KeyPressEvent) -> None:
            del event
            on_previous_user()

    if on_next_user is not None:

        @bindings.add(*resolved_keys["transcript-next-user"], filter=full_screen_mode & ~panel_mode, eager=True)
        def next_user(event: KeyPressEvent) -> None:
            del event
            on_next_user()

    if on_toggle_agent is not None:

        @bindings.add(*resolved_keys["toggle-agent"], filter=~panel_mode)
        def toggle_agent(event: KeyPressEvent) -> None:
            del event
            on_toggle_agent()

    if on_toggle_all_folds is not None:

        @bindings.add(*resolved_keys["toggle-all-folds"], filter=~panel_mode)
        def toggle_all_folds(event: KeyPressEvent) -> None:
            del event
            on_toggle_all_folds()

    if resume_choice_count is not None and on_resume_choice is not None:
        # First-screen resume rows: ctrl+x then the row number; digits alone type.
        for index in range(3):
            @bindings.add(
                "c-x", str(index + 1), eager=True,
                filter=full_screen_mode & composer_focused & ~panel_mode
                & Condition(lambda index=index: resume_choice_count() > index),
            )
            def resume_choice(event: KeyPressEvent, index: int = index) -> None:
                del event
                on_resume_choice(index)

    if on_voice_toggle is not None:

        @bindings.add(*resolved_keys["voice-toggle"], filter=~panel_mode, eager=True)
        def toggle_voice(event: KeyPressEvent) -> None:
            del event
            on_voice_toggle()

    if on_voice_cancel is not None and voice_active is not None:

        # added after the general escape handler so it wins while voice is busy
        @bindings.add("escape", filter=Condition(voice_active) & ~panel_mode, eager=True)
        def cancel_voice(event: KeyPressEvent) -> None:
            del event
            on_voice_cancel()

    if on_approve is not None and on_deny is not None:

        @Condition
        def approval_pending() -> bool:
            # Only while the composer is empty: "y" and "n" in normal text
            # must reach the buffer instead of activating approval shortcuts.
            return (
                interactions_enabled()
                and approval_active is not None
                and approval_active()
                and not get_app().current_buffer.text
            )

        # Transcript search owns n and N while it is open.
        answering = approval_pending & ~transcript_search_mode

        @bindings.add("y", filter=answering & ~panel_mode, eager=True)
        def approve(event: KeyPressEvent) -> None:
            del event
            on_approve()

        @bindings.add("n", filter=answering & ~panel_mode, eager=True)
        def deny(event: KeyPressEvent) -> None:
            del event
            on_deny()

    if (
        on_picker_move is not None
        and on_picker_select is not None
        and on_picker_cancel is not None
    ):

        @Condition
        def picker_open() -> bool:
            # Only while the composer is empty: a typed message or a full
            # "/model <name>" keeps its own enter and arrow keys. Not gated on
            # startup: /model opens the picker then, and its keys must not
            # reach the composer.
            return (
                picker_active is not None
                and picker_active()
                and not get_app().current_buffer.text
            )

        picking = (
            picker_open & ~transcript_search_mode & ~has_completions
        )

        @bindings.add("up", filter=picking & ~panel_mode, eager=True)
        def picker_up(event: KeyPressEvent) -> None:
            del event
            on_picker_move(-1)

        @bindings.add("down", filter=picking & ~panel_mode, eager=True)
        def picker_down(event: KeyPressEvent) -> None:
            del event
            on_picker_move(1)

        @bindings.add("enter", filter=picking & ~panel_mode, eager=True)
        def picker_select(event: KeyPressEvent) -> None:
            del event
            on_picker_select()

        @bindings.add(Keys.Escape, filter=picking & ~panel_mode, eager=True)
        def picker_cancel(event: KeyPressEvent) -> None:
            del event
            on_picker_cancel()

        if picker_loading is not None:
            loading = Condition(picker_loading) & ~panel_mode

            # A picker whose rows load owns every key: a typed letter or a paste
            # would wait in the composer and an Enter would send it as a prompt.
            # Esc stops the load (its own eager binding is more specific).
            @bindings.add(Keys.Any, filter=loading, eager=True)
            @bindings.add(Keys.BracketedPaste, filter=loading, eager=True)
            def picker_loading_drop(event: KeyPressEvent) -> None:
                del event

            # Interrupt and exit still act: eager and more specific than the drop.
            bindings.add(Keys.SIGINT, filter=loading, eager=True)(interrupt)
            bindings.add(*resolved_keys["interrupt"], filter=loading, eager=True)(interrupt)
            bindings.add(*resolved_keys["exit"], filter=loading, eager=True)(exit_prompt)

        picker_actions = (
            ("d", on_picker_default),
            ("l", on_picker_login),
            ("x", on_picker_logout),
            ("n", on_picker_rename),
            ("r", on_picker_refresh),
        )
        for key, action in picker_actions:
            if action is not None:
                bindings.add(key, filter=picking & ~panel_mode, eager=True)(
                    lambda _event, callback=action: callback()
                )

    @bindings.add(*resolved_keys["open-editor"], filter=interactions_enabled & ~panel_mode, eager=True)
    def open_external_editor(event: KeyPressEvent) -> None:
        event.current_buffer.open_in_editor()

    if on_plan_toggle is not None:
        # Shift+Tab cycles modes in the harnesses people arrive from, so it
        # toggles plan mode here. It stands down while the completion menu is
        # open, where the terminal's own back-tab walks the list, and during
        # either search, which takes the keyboard whole. (``s-tab`` is
        # prompt-toolkit's alias for ``BackTab``.)
        @bindings.add(
            *resolved_keys["plan-mode-toggle"],
            filter=interactions_enabled & ~has_completions & ~transcript_search_mode & ~panel_mode,
            eager=True,
        )
        def toggle_plan_mode(event: KeyPressEvent) -> None:
            del event
            on_plan_toggle()

    # Terminals report the wheel as mouse events, which the transcript window
    # handles itself; these keys only exist for the few that send \x1b[62~ and
    # \x1b[63~ instead. They still earn their place: prompt-toolkit's own
    # binding for them feeds `up`/`down` back in, which the composer would
    # take as history navigation.
    if on_scroll_up is not None:

        @bindings.add(Keys.ScrollUp, filter=~panel_mode & ~child_view_mode)
        def scroll_up(event: KeyPressEvent) -> None:
            del event
            on_scroll_up()

    if on_scroll_down is not None:

        @bindings.add(Keys.ScrollDown, filter=~panel_mode & ~child_view_mode)
        def scroll_down(event: KeyPressEvent) -> None:
            del event
            on_scroll_down()

    if on_child_view_scroll is not None:

        @bindings.add(Keys.ScrollUp, filter=child_view_mode & ~panel_mode, eager=True)
        def child_scroll_up(event: KeyPressEvent) -> None:
            del event
            on_child_view_scroll(-3)

        @bindings.add(Keys.ScrollDown, filter=child_view_mode & ~panel_mode, eager=True)
        def child_scroll_down(event: KeyPressEvent) -> None:
            del event
            on_child_view_scroll(3)

    return bindings
