"""Off-loop worker and full-screen overlay lifecycle for ``/telemetry``."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from prompt_toolkit.document import Document

from ...core.session import env_home
from ...protocol import MAX_FRAME_BYTES
from ...protocol.framing import result_fits
from ...read_page import InvalidParams, TooLarge
from ...storage_format import StorageFeature, feature_enabled, storage_upgrade
from ...telemetry.health import freeze_live
from ..cards.telemetry import (
    CONTENT_METHOD,
    DETAIL_METHOD,
    EVIDENCE_METHOD,
    TelemetryCommandOutput,
    TelemetryViewScope,
    parse_telemetry_args,
    plain_lines_text,
    render_telemetry_error,
    render_telemetry_page,
)
from ..cards.telemetry_evidence import render_content_chunk, render_evidence_page
from ..composer import FullScreenPromptSession
from ..layout import STATUS_CARD_MAX_WIDTH, status_card_frame_limit
from ..overlay import FragmentLine, OverlayControl

STALE_RESULT_MESSAGE = "telemetry result discarded: viewed session changed"

_VERSION_ACTIONS = {
    "stop_receiver": "captures are not recorded; stop `zeta otel receiver` and a zeta session restarts it from the installed build",
    "wait_idle": "captures are not recorded; replaces it when older sessions are idle",
    "restart_session": "captures from this session are not recorded; restart this session",
}


def version_action(version: Mapping[str, Any] | None) -> str | None:
    """What fixes a receiver of another capture protocol, or None when there is no mismatch."""
    if version is None or version["state"] in ("compatible", "replacing"):
        return None
    if version["relaunched"]:
        theirs = version["receiver_protocol"]
        return f"the receiver this process launched ({sys.executable}) still speaks protocol {theirs}; restart this session"
    return _VERSION_ACTIONS[version["action"]]


def version_notes(version: Mapping[str, Any] | None) -> list[str]:
    """What the operator must do about a receiver of another protocol and stale producers."""
    if version is None:
        return []
    action = version_action(version)
    notes = [] if action is None else [action]
    for producer in version["stale_producers"]:
        notes.append(
            f"at least {producer['unsent']} captures not recorded by {producer['kind']} pid {producer['pid']} "
            f"(protocol {producer['producer_protocol']}); restart it"
        )
    if version["stale_producers_omitted"]:
        notes.append(f"{version['stale_producers_omitted']} more stale producers")
    return notes


@dataclass(frozen=True, slots=True)
class TelemetryCommandInput:
    """Frozen input passed from prepare to the off-loop slash worker."""

    home: Path
    home_epoch: int
    scope: TelemetryViewScope
    full_screen: bool
    width: int
    receiver_version: Mapping[str, Any] | None = None
    usage_error: str | None = None

    def run(self) -> TelemetryCommandOutput:
        return _run_telemetry_worker(self)


def _run_telemetry_worker(inputs: TelemetryCommandInput) -> TelemetryCommandOutput:
    """Read scalar detail, operation evidence, or content and format overlay lines off the TUI event loop."""

    if inputs.usage_error is not None:
        return TelemetryCommandOutput(
            inputs.scope, inputs.full_screen, usage_error=inputs.usage_error
        )

    from ...telemetry.receiver import reader
    from ...telemetry.receiver.evidence import TelemetryEvidenceReader
    from ...telemetry.viewer.evidence import EvidenceNotFound

    def fits(result: object) -> bool:
        return result_fits("tui", result, MAX_FRAME_BYTES)

    try:
        if inputs.scope.method == EVIDENCE_METHOD:
            page = TelemetryEvidenceReader(inputs.home).operation_evidence(inputs.scope.params, fits)
        elif inputs.scope.method == CONTENT_METHOD:
            page = TelemetryEvidenceReader(inputs.home).content(inputs.scope.params, fits)
        else:
            page = reader.TelemetryDetailReader(inputs.home).session_detail(
                inputs.scope.params, fits
            )
    except reader.OperationNotFound as exc:
        lines = render_telemetry_error(
            f"operation not found: {exc.operation_id[:8]}",
            "run /telemetry to list retained operations for this source root",
            inputs.scope,
            width=inputs.width,
        )
    except EvidenceNotFound as exc:
        lines = render_telemetry_error(
            "evidence not found",
            f"run /telemetry evidence {exc.operation_id} to list readable evidence",
            inputs.scope,
            width=inputs.width,
        )
    except reader.Unavailable:
        lines = render_telemetry_error(
            "telemetry off: no telemetry database exists",
            "enable telemetry and run a turn before inspecting /telemetry",
            inputs.scope,
            width=inputs.width,
            warning=True,
        )
    except reader.SchemaMismatch:
        # a receiver of another capture protocol keeps its own schema; restarting zeta does not migrate it
        lines = render_telemetry_error(
            "telemetry schema mismatch: database schema is unsupported",
            version_action(inputs.receiver_version) or "restart zeta so the built-in receiver migrates the database",
            inputs.scope,
            width=inputs.width,
        )
    except TooLarge:
        lines = render_telemetry_error(
            "result too large: one operation exceeds the frame budget",
            "retry with a narrower filter or inspect /status",
            inputs.scope,
            width=inputs.width,
        )
    except InvalidParams:
        lines = render_telemetry_error(
            "invalid telemetry query or stale cursor",
            "run /telemetry without --cursor to start a fresh page",
            inputs.scope,
            width=inputs.width,
        )
    else:
        upgrade = storage_upgrade(inputs.home_epoch)
        if page["owner_state"] == "deleted" and upgrade is not None and not feature_enabled(
            inputs.home_epoch, StorageFeature.SESSION_INCARNATION,
        ):
            # Below this epoch no session has an incarnation, so none is captured.
            lines = render_telemetry_error(
                f"telemetry content off: this zeta home is at storage epoch {inputs.home_epoch}",
                f"stop every zeta process that uses this home, then run: {upgrade.command}",
                inputs.scope,
                width=inputs.width,
                warning=True,
            )
        elif inputs.scope.method == EVIDENCE_METHOD:
            lines = render_evidence_page(page, inputs.scope, width=inputs.width)
        elif inputs.scope.method == CONTENT_METHOD:
            lines = render_content_chunk(page, inputs.scope, width=inputs.width)
        else:
            lines = render_telemetry_page(page, inputs.scope, width=inputs.width)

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
        query, usage_error = parse_telemetry_args(args, root_session_id)
        method, params = query if query is not None else (DETAIL_METHOD, MappingProxyType({}))
        session = self._active_session
        full_screen = isinstance(session, FullScreenPromptSession)
        frame_width = (
            status_card_frame_limit(session.app.output.get_size().columns)
            if full_screen else STATUS_CARD_MAX_WIDTH
        )
        if usage_error is None and full_screen:
            self._consume_overlay_submission()
        scope = TelemetryViewScope(
            root_session_id=root_session_id,
            viewed_path=viewed_path,
            child_view_active=child_view_active,
            view_generation=view_generation,
            method=method,
            params=params,
        )
        home = Path(self._zeta_home or env_home())
        receiver = self.telemetry.receiver()
        return TelemetryCommandInput(
            home=home, home_epoch=self.loop.store.observed_storage_epoch,
            scope=scope, full_screen=full_screen,
            width=max(1, frame_width - 2),
            receiver_version=None if receiver is None or receiver.version is None else freeze_live(receiver.version),
            usage_error=usage_error,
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
]
