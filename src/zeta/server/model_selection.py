"""Revert unverified frontend client model choices without issuing a paid completion probe.

Our Claude/Codex adapters use a static catalog, not an account entitlement API.
Keep a durable fallback until the selected model completes its first response.
This uses the existing protocol 1.1 settings RPC and ordinary error events.
"""

import re
from collections.abc import Callable

from ..accounts import AccountCredentialLockTimeoutError
from ..accounts.session import ModelSwitchUnauthorized
from ..core.approval import ApprovalDecision
from ..core.session import SessionMetadata, persist_metadata_change
from ..models.catalog import (
    ModelUnavailable,
    ModelUnavailableError,
    known_model_names,
    provider_for_model,
)
from ..protocol.terminal_error import MODEL_NOT_FOUND, catalog_error_from_message
from ..protocol.types import ErrorInfo
from ..runtime.backend_state import PreparedBackendState, prepare_session_budget
from .protocol import ErrorDescriptor, ProtocolError
from .runtime import ServerRuntime

_MODEL_NAME = re.compile(r"[A-Za-z0-9_.:@+/-]{1,256}")


def _routable(model: str) -> bool:
    """Memory only: a bounded name that routes to a provider; availability is checked off-loop later."""
    if not _MODEL_NAME.fullmatch(model):
        return False
    if model.startswith("openai:"):
        return model in known_model_names(include_openai=True)  # a configured endpoint profile
    try:
        provider_for_model(model)
    except ValueError:
        return False
    return True


def validate(model: str | None, mode: str) -> None:
    if (model is not None and not _routable(model)) or mode not in {"ask", "allow", "deny"}:
        raise invalid_settings()


def invalid_settings() -> ProtocolError:
    return ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid model or approval mode")


def unavailable_error(
    refusal: ModelUnavailable, *, typed: bool, legacy: ProtocolError
) -> ProtocolError:
    """``model_availability_v1`` clients get the typed refusal; others keep their legacy error."""
    if not typed:
        return legacy
    return ProtocolError(ErrorDescriptor.MODEL_UNAVAILABLE, refusal.message(), refusal.wire_data())


async def apply(
    runtime: ServerRuntime,
    model: str | None,
    mode: str,
    *,
    reverting: bool = False,
    authorize_commit: Callable[[], bool] | None = None,
) -> bool:
    loop = runtime.loop
    context = loop.account_context
    previous: tuple[str, str, str | None]
    prepared_model = None
    openai_metadata = None
    previous_model = runtime.model
    previous_metadata = loop.openai_metadata

    def prepare(metadata: SessionMetadata) -> SessionMetadata:
        nonlocal openai_metadata, prepared_model, previous
        previous = (metadata.provider, metadata.model, metadata.approval_mode)
        fallback = metadata.model_fallback
        if reverting:
            provider, selected_model, budget = fallback
            selected_fallback = None
        elif model is None:
            provider, selected_model = metadata.provider, metadata.model
            budget = metadata.compaction_budget
            selected_fallback = fallback
        else:
            provider = provider_for_model(model)
            selected_model = model
            budget = metadata.compaction_budget
            selected_fallback = fallback
        prepared_model = selected_model
        # A mode-only change keeps the current model, budget, and endpoint metadata.
        if (not reverting and model is not None) or (reverting and provider == "openai"):
            endpoints = (
                runtime._config(provider, selected_model).openai_endpoints
                if provider == "openai" else {}
            )
            budget, _, openai_metadata = prepare_session_budget(
                runtime.home, endpoints, provider, selected_model,
                stored_budget=budget, stored_pin=reverting or metadata.budget_pinned,
            )
        if (
            not reverting
            and selected_model != metadata.model
            and selected_fallback is None
        ):
            selected_fallback = (
                metadata.provider,
                metadata.model,
                loop.context_assembler.token_budget,
            )
        if (
            model is not None
            and selected_fallback is not None
            and (
                provider,
                selected_model,
            )
            == selected_fallback[:2]
        ):
            selected_fallback = None
        return runtime.manager._apply_session_settings(
            metadata,
            model=selected_model,
            approval_mode=mode,
            budget=budget,
            provider=provider,
            model_fallback=selected_fallback,
        )

    def build_backend(metadata: SessionMetadata):
        if model is None and (metadata.provider, metadata.model) == previous[:2]:
            return None
        backend = runtime.backend_for_model(
            metadata.provider,
            metadata.model,
            token_budget=metadata.compaction_budget,
            account=context.selected_account(metadata),
        )
        snapshot = (
            openai_metadata if metadata.model == prepared_model else previous_metadata
            if metadata.model == previous_model else None
        )
        if snapshot is not None:
            return PreparedBackendState(backend, metadata.compaction_budget, snapshot)
        return backend

    authoritative = await context.switch_model(
        loop, prepare=prepare, build_backend=build_backend, authorize_commit=authorize_commit,
    )
    if reverting and runtime.metadata.model_fallback is not None:
        expected_provider, expected_model = runtime.metadata.model_fallback[:2]
    elif model is None:
        expected_provider, expected_model = previous[:2]
    else:
        expected_provider, expected_model = provider_for_model(model), model
    if (
        authoritative.provider != expected_provider
        or authoritative.model != expected_model
        or authoritative.approval_mode != mode
    ):
        raise OSError("session settings were not persisted")
    approval_mode = authoritative.approval_mode or mode
    runtime.policy.default = ApprovalDecision(approval_mode)
    return previous != (authoritative.provider, authoritative.model, approval_mode)


async def apply_rpc(
    runtime: ServerRuntime, model: str | None, mode: str, *, typed_refusal: bool,
    authorize_commit: Callable[[], bool] | None = None,
) -> bool:
    try:
        return await apply(runtime, model, mode, authorize_commit=authorize_commit)
    except ModelUnavailableError as exc:
        raise unavailable_error(exc.refusal, typed=typed_refusal, legacy=invalid_settings()) from exc
    except ModelSwitchUnauthorized as exc:
        raise ProtocolError(
            ErrorDescriptor.NO_ACTIVE_SESSION, "session settings authority is no longer current"
        ) from exc
    except AccountCredentialLockTimeoutError as exc:
        raise ProtocolError(
            ErrorDescriptor.ACCOUNT_LOCK_TIMEOUT,
            str(exc),
            {"retryable": exc.retryable},
        ) from exc


async def confirm(runtime: ServerRuntime) -> None:
    metadata = runtime.metadata
    if metadata.model_fallback is not None:
        await persist_metadata_change(
            runtime.manager,
            metadata,
            lambda candidate: runtime.manager.record_session_settings(
                candidate,
                model=candidate.model,
                approval_mode=runtime.policy.default.value,
                budget=candidate.compaction_budget,
                provider=candidate.provider,
            ),
        )


ENTITLEMENT_ERROR_CODES = frozenset({"auth_error", "model_not_found", "permission_denied"})


def entitlement_error(error: ErrorInfo) -> bool:
    """The model is refused for this account; a held usage limit is not a refusal.

    A provider refusal, or a local refusal from the account's model listing: that
    one is not a provider error, so it triggers no listing refresh.
    """
    if error.code == MODEL_NOT_FOUND and catalog_error_from_message(error.message) is not None:
        return True
    return error.provider_error and error.code != "subscription_limit" and (
        error.status_code in {400, 401, 403, 404} or error.code in ENTITLEMENT_ERROR_CODES
    )


async def recover_async(runtime: ServerRuntime, info: ErrorInfo) -> dict:
    error = {"code": info.code, "message": info.message}
    if info.code == "auth_error" or not entitlement_error(info):
        return error
    error["code"] = "model_access_error"
    fallback = runtime.metadata.model_fallback
    if fallback is None:
        return error
    provider, model, _ = fallback
    try:
        await apply(runtime, model, runtime.policy.default.value, reverting=True)
    except (OSError, ValueError, RuntimeError) as exc:
        return {
            **error,
            "message": f"{error['message']}\n\nCould not restore {model}: {exc}. Open Settings to choose a model.",
        }
    return {
        "code": "model_reverted",
        "message": f"Model reverted to {model} ({provider}). Open Settings to choose another model.\n\n{error['message']}",
    }
