"""Install the process telemetry and session recorder on the runtime's call paths."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...telemetry import Telemetry

if TYPE_CHECKING:
    from ...telemetry.recorder import ObservationRecorder
    from .agent import AgentLoop


class SessionTelemetryMixin:
    telemetry: Telemetry
    capture_recorder: ObservationRecorder | None

    def _configure_session_telemetry(
        self: AgentLoop,
        telemetry: Telemetry | None,
        recorder: ObservationRecorder | None,
    ) -> None:
        # the process owner's telemetry (TUI app or zeta serve); disabled is a no-op
        self.telemetry = telemetry or Telemetry.disabled()
        self.capture_recorder = recorder
        self.tool_registry.capture_recorder = recorder
        self.context_assembler.telemetry = self.telemetry
        self.context_assembler.capture_recorder = recorder
        if (capture_home := self.telemetry.capture_home()) is not None:
            self._background_owner.provider_recovery.set_capture_home(capture_home)
