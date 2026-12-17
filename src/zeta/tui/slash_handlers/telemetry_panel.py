"""Off-loop worker and full-screen overlay lifecycle for ``/telemetry``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

from prompt_toolkit.document import Document

from ...core.session import env_home
from ...read_page import InvalidParams, TooLarge
from ...server.protocol import FrameCodec
from ..cards.telemetry import (
    TelemetryCommandInput,
    TelemetryCommandOutput,
    TelemetryViewScope,
    parse_telemetry_args,
    plain_lines_text,
    render_telemetry_error,
    render_telemetry_page,
)
from ..composer import FullScreenPromptSession
from ..overlay import FragmentLine, OverlayControl

STALE_RESULT_MESSAGE = "telemetry result discarded: viewed session changed"
_FRAME_CODEC = FrameCodec()


def run_telemetry_worker(inputs: object) -> TelemetryCommandOutput:
    """Read scalar session detail and format overlay lines off the TUI event loop."""

    if not isinstance(inputs, TelemetryCommandInput):
        raise TypeError("expected TelemetryCommandInput")
    if inputs.usage_error is not None:
        return TelemetryCommandOutput(
            inputs.scope, inputs.full_screen, usage_error=inputs.usage_error
        )

    from ...telemetry.receiver import reader

    def fits(result: object) -> bool:
        return _FRAME_CODEC.response_fits("tui", result)

    try:
        page = reader.TelemetryDetailReader(inputs.home).session_detail(
            inputs.scope.params, fits
        )
    except reader.OperationNotFound as exc:
        lines = render_telemetry_error(
            f"operation not found: {exc.operation_id[:8]}",
            "run /telemetry to list retained operations for this source root",
            inputs.scope,
        )
    except reader.Unavailable:
        lines = render_telemetry_error(
            "telemetry off: no telemetry database exists",
            "enable telemetry and run a turn before inspecting /telemetry",
            inputs.scope,
            warning=True,
        )
    except reader.SchemaMismatch:
        lines = render_telemetry_error(
            "telemetry schema mismatch: database schema is unsupported",
            "restart zeta so the built-in receiver migrates the database",
            inputs.scope,
        )
    except TooLarge:
        lines = render_telemetry_error(
            "result too large: one operation exceeds the frame budget",
            "retry with a narrower filter or inspect /status",
            inputs.scope,
        )
    except InvalidParams:
        lines = render_telemetry_error(
            "invalid telemetry query or stale cursor",
            "run /telemetry without --cursor to start a fresh page",
            inputs.scope,
        )
    else:
        lines = render_telemetry_page(page, inputs.scope)

    plain = "" if inputs.full_screen else plain_lines_text(lines)
    return TelemetryCommandOutput(
        inputs.scope, inputs.full_screen, lines=lines, plain_text=plain
    )


class TelemetryPanelMixin:
    """Manage the distinct read-only ``/telemetry`` overlay and scope checks."""

    def _init_telemetry_panel(self) -> None:
        self._telemetry_panel_control = OverlayControl()
        self._telemetry_panel_open = False
        self._telemetry_view_generation = 0
        self._telemetry_restore_text = ""
        self._telemetry_restore_cursor = 0

    @property
    def telemetry_panel_active(self) -> bool:
        return self._telemetry_panel_open and self._full_screen_active()

    def _telemetry_scope_tuple(self) -> tuple[str, Path, bool, int]:
        return (
            self.loop.store.session_id,
            self._viewed_session_path(),
            self._agent_navigation.child_view_active,
            self._telemetry_view_generation,
        )

    def prepare_slash_telemetry(self, args: str) -> TelemetryCommandInput:
        root_session_id, viewed_path, child_view_active, view_generation = (
            self._telemetry_scope_tuple()
        )
        params, usage_error = parse_telemetry_args(args, root_session_id)
        full_screen = self._full_screen_active()
        if usage_error is None and full_screen:
            self._consume_overlay_submission()
        scope = TelemetryViewScope(
            root_session_id=root_session_id,
            viewed_path=viewed_path,
            child_view_active=child_view_active,
            view_generation=view_generation,
            params=params if params is not None else MappingProxyType({}),
        )
        home = Path(self._zeta_home or env_home())
        return TelemetryCommandInput(
            home=home, scope=scope, full_screen=full_screen, usage_error=usage_error
        )

    def publish_slash_telemetry(self, output: object) -> str:
        if not isinstance(output, TelemetryCommandOutput):
            raise TypeError("expected TelemetryCommandOutput")
        if output.usage_error is not None:
            return output.usage_error
        captured = (
            output.scope.root_session_id,
            output.scope.viewed_path,
            output.scope.child_view_active,
            output.scope.view_generation,
        )
        if captured != self._telemetry_scope_tuple():
            return STALE_RESULT_MESSAGE
        if output.full_screen and self._full_screen_active():
            self.open_telemetry_panel(output.lines)
            return ""
        return output.plain_text

    def open_telemetry_panel(self, lines: Sequence[FragmentLine]) -> None:
        session = self._active_session
        if not isinstance(session, FullScreenPromptSession):
            return
        if not self._telemetry_panel_open:
            buffer = session.default_buffer
            self._telemetry_restore_text = buffer.text
            self._telemetry_restore_cursor = buffer.cursor_position
        self._telemetry_panel_control.set_lines(lines, overflow_hint=True)
        self._telemetry_panel_open = True
        session.layout.focus(self._telemetry_panel_window)
        self._invalidate_prompt()

    def close_telemetry_panel(self) -> None:
        if not self._telemetry_panel_open:
            return
        self._telemetry_panel_open = False
        session = self._active_session
        if isinstance(session, FullScreenPromptSession):
            session.default_buffer.set_document(
                Document(self._telemetry_restore_text, self._telemetry_restore_cursor)
            )
            session.layout.focus(session.default_buffer)
        self._invalidate_prompt()

    def _telemetry_key(self, key: str) -> None:
        control = self._telemetry_panel_control
        if key == "escape":
            self.close_telemetry_panel()
            return
        if key in {"up", "k"}:
            control.scroll(-1)
        elif key in {"down", "j"}:
            control.scroll(1)
        elif key == "pageup":
            control.page(-1)
        elif key == "pagedown":
            control.page(1)
        elif key == "home":
            control.top()
        elif key == "end":
            control.bottom()
        self._invalidate_prompt()


__all__ = [
    "STALE_RESULT_MESSAGE",
    "TelemetryPanelMixin",
    "run_telemetry_worker",
]
