"""Failure-atomic provider backend replacement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config.settings import OpenAIEndpoint
from ..core.slash import effective_budget_for_model, resolve_session_budget
from ..models.catalog import OpenAIModelMetadata, OpenAIModelName
from ..protocol.types import (
    CompletionBackend,
    ContextWindowBackend,
    OwnedCompletionBackend,
    is_owned_completion_backend,
)


@dataclass(frozen=True, slots=True)
class PreparedBackendState:
    backend: CompletionBackend
    token_budget: int
    openai_metadata: OpenAIModelMetadata | None = None


def prepare_session_budget(
    home: Path,
    endpoints: Mapping[str, OpenAIEndpoint],
    provider: str,
    model: str,
    *,
    stored_budget: int = 0,
    stored_pin: bool = False,
    override: int | None = None,
) -> tuple[int, bool, OpenAIModelMetadata | None]:
    """Resolve a session's catalog snapshot and budget together, off-loop."""
    metadata = None
    if provider == "openai":
        profile = OpenAIModelName.parse(model).profile
        if profile not in endpoints:
            raise ValueError("OpenAI endpoint profile is not configured")
        from ..providers.openai_catalog import refresh_openai_catalog

        models = refresh_openai_catalog(home, endpoints)
        metadata = models.get(model, OpenAIModelMetadata())
    budget, pinned = resolve_session_budget(
        stored_budget, stored_pin, provider, model, override,
        openai_window=metadata.window if metadata is not None else None,
    )
    return budget, pinned, metadata


def effective_backend_budget(
    backend: CompletionBackend, token_budget: int
) -> int:
    provider = getattr(backend, "provider", None)
    model = getattr(backend, "model", None)
    model_window = getattr(backend, "model_context_window", None)
    if type(model_window) is int and model_window > 0:
        return min(token_budget, model_window)
    if isinstance(provider, str) and isinstance(model, str):
        return effective_budget_for_model(provider, model, token_budget)
    return token_budget


def prepare_backend_state(loop: Any, backend: CompletionBackend) -> PreparedBackendState:
    token_budget = effective_backend_budget(
        backend, loop.context_assembler.token_budget
    )
    if isinstance(backend, ContextWindowBackend):
        backend.set_token_budget(token_budget)
    return PreparedBackendState(backend, token_budget)


def _provider_changed(previous: object, replacement: object) -> bool:
    previous_provider = getattr(previous, "provider", None)
    next_provider = getattr(replacement, "provider", None)
    return (
        isinstance(previous_provider, str)
        and bool(previous_provider)
        and isinstance(next_provider, str)
        and bool(next_provider)
        and previous_provider != next_provider
    )


def apply_backend_state(
    loop: Any, state: PreparedBackendState
) -> OwnedCompletionBackend | None:
    if isinstance(state.backend, ContextWindowBackend):
        state.backend.set_token_budget(state.token_budget)
    previous = loop.backend
    provider_changed = _provider_changed(previous, state.backend)
    loop.openai_metadata = state.openai_metadata
    loop.backend = state.backend
    loop.context_assembler.update_backend(state.backend)
    loop.context_assembler.update_token_budget(
        state.token_budget, provider_changed=provider_changed
    )
    if loop.step_delivery is not None:
        loop.step_delivery.capacity_changed()
    if state.backend is previous:
        return None
    loop.register_backend_owner(state.backend)
    if is_owned_completion_backend(previous):
        previous.retire()
        return previous
    return None
