"""Runtime ownership for composed completion backends."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from ...accounts.model_admission import serving_refusal
from ...models.catalog import OpenAIModelMetadata
from ...protocol.terminal_error import MODEL_NOT_FOUND
from ...protocol.types import (
    CompletionBackend,
    ErrorInfo,
    OwnedCompletionBackend,
    StreamEvent,
    StreamEventType,
    is_owned_completion_backend,
)
from ...providers.transport import (
    _report_cleanup_failure,
    _schedule_cleanup_failure,
)
from ..backend_state import (
    PreparedBackendState,
    apply_backend_state,
    prepare_backend_state,
)

if TYPE_CHECKING:
    from ...agent.provider_failover.root import RootFailover


class BackendOwnerMixin:
    _backend_owners: list[OwnedCompletionBackend]
    openai_metadata: OpenAIModelMetadata | None = None
    # a root session's continuous failover (compose_runtime); None for children and bare loops
    root_failover: RootFailover | None = None

    def _init_backend_owners(self, backend: CompletionBackend) -> None:
        self._backend_owners = []
        self.register_backend_owner(backend)

    def register_backend_owner(self, backend: object) -> None:
        if is_owned_completion_backend(backend) and all(
            owner is not backend for owner in self._backend_owners
        ):
            self._backend_owners.append(backend)

    def prepare_backend_state(self, backend: CompletionBackend) -> PreparedBackendState:
        return prepare_backend_state(self, backend)

    def current_backend_state(self) -> PreparedBackendState:
        return PreparedBackendState(self.backend, self.context_assembler.token_budget, self.openai_metadata)

    def apply_backend_state(
        self, state: PreparedBackendState
    ) -> OwnedCompletionBackend | None:
        return apply_backend_state(self, state)

    async def _model_gate(self, step_delivery: Any) -> AsyncIterator[StreamEvent]:
        """Pre-turn model events: pending model notices, or a refusal that ends with AGENT_END.

        A refusal (the serving account cannot use the model) comes before any hook,
        user row, ack, reservation, or TURN_START.
        """
        if (refusal := serving_refusal(self.backend)) is not None:
            yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo(MODEL_NOT_FOUND, refusal.message()))
            if self.agent_instance_id is None:
                await step_delivery.admit_terminal("foreground_end")
            yield StreamEvent(StreamEventType.AGENT_END)
            return
        while self._model_notices:
            yield self._model_notices.pop(0)

    def connection_setup_counts(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "provider": backend.provider,
                "model": backend.model,
                "count": backend.connection_setup_count,
            }
            for backend in self._backend_owners
        )

    def _backend_close_reporter(self, backend: OwnedCompletionBackend, stage: str):
        lease = getattr(backend, "_lease", None)
        local_effects = getattr(lease, "_local_effects", None)

        def report(index: int, error: BaseException) -> None:
            _schedule_cleanup_failure(
                error,
                stage=f"completion_backend_{stage}",
                index=index,
                primary_exception=None,
                diagnostics_path=(
                    None if local_effects is not None and local_effects.sealed
                    else getattr(backend, "diagnostics_path", None)
                ),
                provider=backend.provider,
                local_effects=local_effects,
            )

        return report

    async def close_backend_owners(self, *, stage: str) -> None:
        owners = tuple(self._backend_owners)
        for owner in owners:
            owner.retire()
        await asyncio.gather(
            *(self.close_backend(owner, stage=stage) for owner in owners),
            return_exceptions=True,
        )

    async def close_backend(
        self, backend: OwnedCompletionBackend, *, stage: str
    ) -> None:
        backend.retire()
        report = self._backend_close_reporter(backend, stage)
        outcome = await backend.aclose(report_failure=report)
        # aclose has sealed the lease; client-close errors are loop-only.
        for failure in outcome.failures:
            await _report_cleanup_failure(
                failure.error,
                stage=f"completion_backend_{stage}",
                index=failure.index,
                primary_exception=None,
            )
        self._backend_owners = [
            owner for owner in self._backend_owners if owner is not backend
        ]
