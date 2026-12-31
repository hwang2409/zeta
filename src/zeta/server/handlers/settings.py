"""Serve model catalog and session settings views."""

from __future__ import annotations

from dataclasses import asdict

from ...accounts.model_admission import wake_listing_refresh
from ...config.settings import load_settings
from ...models.catalog import (
    PROVIDER_MODELS,
    OpenAIModelMetadata,
    OpenAIModelName,
    known_model_names,
    live_model_names,
)
from ...providers.openai_catalog import refresh_openai_catalog
from ..runtime import ServerRuntime


def telemetry(client) -> dict | None:
    """The negotiated telemetry view; read on the event loop, the status cell's one reader."""
    if "otel" not in client.features:
        return None
    status = client.server.telemetry.status()
    return {"enabled": status.enabled, "state": status.state, "reason": status.reason}


def _metadata(model: str, metadata: OpenAIModelMetadata) -> dict:
    return {
        **asdict(metadata),
        "profile": OpenAIModelName.parse(model).profile,
        "context_window": metadata.window,
        "warning": metadata.warning,
    }


def settings(
    runtime: ServerRuntime,
    *,
    include_plan_mode: bool = False,
    include_relay_assignment_senders: bool = False,
    telemetry: dict | None = None,
    include_openai_metadata: bool = False,
) -> dict:
    result: dict[str, object] = {
        "model": runtime.model,
        "approval_mode": runtime.policy.default.value,
    }
    if include_relay_assignment_senders and runtime.loop is not None:
        result["relay_assignment_senders"] = list(
            runtime.loop.relay_assignment_senders
        )
    if telemetry is not None:
        result["telemetry"] = telemetry
    if include_plan_mode:
        result["plan_mode"] = (
            runtime.loop.plan_mode if runtime.loop is not None else False
        )
    if include_openai_metadata and runtime.provider == "openai" and runtime.model and runtime.loop:
        result["model_metadata"] = _metadata(runtime.model, runtime.loop.openai_metadata or OpenAIModelMetadata())
    return result


def catalog(runtime: ServerRuntime, *, include_openai_metadata: bool = False) -> dict:
    """Static and published model names with their providers; a static name keeps its provider.

    A catalog read is a client opening its model picker, so it wakes the listing refresh.
    """
    if runtime.loop is not None:
        wake_listing_refresh(runtime.loop.backend)
    providers: dict[str, str] = {}
    for provider, models in PROVIDER_MODELS.items():
        providers.update(dict.fromkeys(models, provider))
    for provider in PROVIDER_MODELS:
        if provider != "openai":  # openai-compatible names come with their metadata below
            for model in live_model_names(provider):
                providers.setdefault(model, provider)
    result = {"models": known_model_names(), "providers": dict(sorted(providers.items()))}
    if include_openai_metadata:
        endpoints = load_settings(home=runtime.home).settings.openai_endpoints
        metadata = refresh_openai_catalog(runtime.home, endpoints)
        result["models"] = sorted(set(result["models"]) | metadata.keys())
        result["providers"].update(dict.fromkeys(metadata, "openai"))
        result["model_metadata"] = {model: _metadata(model, data) for model, data in metadata.items()}
    return result
