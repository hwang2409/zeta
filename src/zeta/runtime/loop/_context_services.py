"""Wire session telemetry, capture, and notification lifecycle into context assembly."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...telemetry import Telemetry

if TYPE_CHECKING:
    from ...telemetry.recorder import ObservationRecorder
    from .agent import AgentLoop


class ContextServicesMixin:
    telemetry: Telemetry
    capture_recorder: ObservationRecorder | None

    def _configure_context_services(
        self: AgentLoop,
        telemetry: Telemetry | None,
        recorder: ObservationRecorder | None,
    ) -> None:
        # the process owner's telemetry (TUI app or zeta serve); disabled is a no-op
        self.telemetry = telemetry or Telemetry.disabled()
        self.capture_recorder = recorder
        self.context_assembler.telemetry = self.telemetry
        self.context_assembler.capture_recorder = recorder
        if (capture_home := self.telemetry.capture_home()) is not None:
            self._background_owner.provider_recovery.set_capture_home(capture_home)
        self.context_assembler.notification_lifecycle = lambda full: self._background_owner.pending_for_view(
            self.store, full
        )
