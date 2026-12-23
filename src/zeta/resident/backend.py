"""Lazy, credential-independent provider backend ownership for resident sessions."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from ..accounts import (
    AccountCredentialLockTimeoutError,
    AccountError,
    AccountId,
    AccountLockBusyError,
    AccountRegistryBrokenError,
    SessionAccountContext,
    account_provider,
    api_key_mode,
)
from ..accounts.home import AccountHomes
from ..codex import CodexAuthError
from ..core.session import SessionManager, SessionMetadata, account_home
from ..core.thread_call import run_must_complete_thread_call
from ..models.catalog import provider_for_model, validate_provider
from ..oauth import CredentialReadError, ProviderLoginRequiredError
from ..protocol.types import (
    CompletionBackend,
    ContextWindowBackend,
    ErrorInfo,
    Message,
    OwnedCompletionBackend,
    StreamEvent,
    StreamEventType,
    ToolSchema,
    is_owned_completion_backend,
)
from ..providers.anthropic_errors import AnthropicAuthError
from ..providers.completion import CompletionControl, CompletionRun
from ..providers.factory import build_backend as build_network_backend
from ..providers.ollama import OllamaError
from ..runtime._async_close import (
    CloseFailure,
    CloseFailureReporter,
    CloseOutcome,
    retain_background_closes,
    task_is_cancelling,
)
from ..runtime.composition import BackendBuilder

ResidentProviderState = Literal["ready", "degraded", "unknown"]
ResidentProviderFailureReason = Literal[
    "provider_credentials_unavailable",
    "provider_auth_failed",
    "provider_offline",
]


class ResidentProviderUnavailableError(RuntimeError):
    """Raised when completion is attempted while no resolved resident backend is active."""

    def __init__(self, reason: ResidentProviderFailureReason) -> None:
        self.reason = reason
        self.code = reason
        self.provider_error = False
        super().__init__(f"resident provider unavailable: {reason}")


class _ProviderResolutionFailure(RuntimeError):
    def __init__(self, reason: ResidentProviderFailureReason) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class ResidentBackendResolution:
    """Closed outcome of lazy off-loop provider/account resolution."""

    ready: bool
    backend: CompletionBackend | None
    provider_state: Literal["ready", "degraded"]
    reason: ResidentProviderFailureReason | None = None


def validate_resident_provider_model(provider: str, model: str) -> tuple[str, str]:
    """Validate stored provider and model structure without reading secrets or network."""
    if type(provider) is not str:
        raise ValueError("session provider must be a string")
    validated_provider = validate_provider(provider)
    if type(model) is not str or not model.strip() or model != model.strip():
        raise ValueError("session model must be a non-empty string")
    resolved_provider = provider_for_model(model)
    if resolved_provider != validated_provider:
        raise ValueError(
            f"session model {model!r} belongs to provider {resolved_provider!r}, "
            f"not {validated_provider!r}"
        )
    return validated_provider, model


def _is_auth_revocation_message(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        needle in text
        for needle in ("revoked", "invalid_grant", "unauthorized", "authentication", "invalid api key")
    )


def classify_provider_failure(error: BaseException | ErrorInfo) -> ResidentProviderFailureReason | None:
    """Map provider/account exceptions or turn errors to one closed resident reason."""
    if isinstance(error, _ProviderResolutionFailure):
        return error.reason
    if isinstance(error, ResidentProviderUnavailableError):
        return error.reason
    if isinstance(error, ErrorInfo):
        if error.provider_auth_failure:
            return "provider_auth_failed"
        if error.code in {"auth_error", "authentication_error"}:
            return "provider_auth_failed"
        if error.code in {"transport_error", "timeout"} or error.local_connection_failure:
            return "provider_offline"
        return None
    if isinstance(error, ProviderLoginRequiredError):
        return "provider_credentials_unavailable"
    if isinstance(error, (AnthropicAuthError, CodexAuthError)):
        status = getattr(error, "status_code", None)
        if status in {401, 403} or _is_auth_revocation_message(error):
            return "provider_auth_failed"
        return "provider_credentials_unavailable"
    if isinstance(
        error,
        (
            AccountCredentialLockTimeoutError,
            AccountLockBusyError,
            AccountRegistryBrokenError,
            CredentialReadError,
            AccountError,
        ),
    ):
        return "provider_credentials_unavailable"
    if isinstance(error, (httpx.TransportError, ConnectionError, TimeoutError, OllamaError)):
        return "provider_offline"
    if isinstance(error, OSError):
        return "provider_credentials_unavailable"
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if status in {401, 403} or code in {"auth_error", "authentication_error"}:
        return "provider_auth_failed"
    return None


class _ObservedCompletionRun:
    """Proxy one CompletionRun so auth/credential failures update owner state immediately."""

    def __init__(
        self,
        inner: CompletionRun,
        owner: ResidentBackendOwner,
        backend: CompletionBackend,
    ) -> None:
        self._inner = inner
        self._owner = owner
        self._backend = backend
        self._closed = False

    def __aiter__(self) -> _ObservedCompletionRun:
        return self

    async def __anext__(self) -> StreamEvent:
        try:
            event = await self._inner.__anext__()
        except StopAsyncIteration:
            raise
        except BaseException as exc:
            self._owner.record_call_failure(exc, backend=self._backend)
            raise
        if event.type is StreamEventType.ERROR and event.error is not None:
            self._owner.record_call_failure(event.error, backend=self._backend)
        return event

    async def aclose(self) -> None:
        try:
            close = getattr(self._inner, "aclose", None)
            if close is not None:
                await close()
        finally:
            if not self._closed:
                self._closed = True
                self._owner._release_run(self._backend)
            await self._owner._close_if_inactive(self._backend)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ResidentBackendOwner:
    """Lazy backend owner that keeps resident startup credential-independent."""

    def __init__(
        self,
        *,
        home: Path,
        manager: SessionManager,
        metadata: SessionMetadata,
        provider: str,
        model: str,
        stall_seconds: float,
        stall_retries: int,
        token_budget: int | None,
        account_homes: AccountHomes,
        backend_builder: BackendBuilder = build_network_backend,
        on_state_change: Callable[[], None] | None = None,
    ) -> None:
        validated_provider, validated_model = validate_resident_provider_model(provider, model)
        self.provider = validated_provider
        self.model = validated_model
        self.diagnostics_path = home / "logs" / "stream-diagnostics.jsonl"
        self._home = home
        self._manager = manager
        self._metadata = metadata
        self._stall_seconds = stall_seconds
        self._stall_retries = stall_retries
        self._token_budget = token_budget
        self._account_homes = account_homes
        self._backend_builder = backend_builder
        self._on_state_change = on_state_change
        self._provider_state: ResidentProviderState = "unknown"
        self._provider_reason: ResidentProviderFailureReason | None = None
        self._active_backend: CompletionBackend | None = None
        self._active_account_context: SessionAccountContext | None = None
        self._owned_backends: list[OwnedCompletionBackend] = []
        self._closing_backends: dict[int, asyncio.Task[CloseOutcome]] = {}
        self._retained_close_ids: set[int] = set()
        self._active_runs: dict[int, int] = {}
        self._retired = False
        self._resolve_lock = asyncio.Lock()

    @property
    def connection_setup_count(self) -> int:
        return sum(backend.connection_setup_count for backend in self._owned_backends)

    @property
    def provider_state(self) -> ResidentProviderState:
        return self._provider_state

    @property
    def provider_reason(self) -> ResidentProviderFailureReason | None:
        return self._provider_reason

    @property
    def active_account_context(self) -> SessionAccountContext | None:
        return self._active_account_context

    def provider_health(self) -> dict[str, str | None]:
        return {
            "state": self._provider_state,
            "reason": self._provider_reason,
        }

    def set_token_budget(self, token_budget: int | None) -> None:
        self._token_budget = token_budget
        if isinstance(self._active_backend, ContextWindowBackend):
            self._active_backend.set_token_budget(token_budget)

    def _notify(self) -> None:
        if self._on_state_change is not None:
            self._on_state_change()

    def _resolve_off_loop(self) -> tuple[CompletionBackend, str, SessionAccountContext | None]:
        backend_kwargs: dict[str, object] = {
            "home": self._home,
            "stall_seconds": self._stall_seconds,
            "stall_retries": self._stall_retries,
            "token_budget": self._token_budget,
        }
        account_context: SessionAccountContext | None = None
        canonical = account_provider(self.provider)
        try:
            if canonical is not None:
                if api_key_mode(self.provider):
                    if not os.environ.get("ANTHROPIC_API_KEY"):
                        raise _ProviderResolutionFailure("provider_credentials_unavailable")
                else:
                    acct_home = self._account_homes.open(account_home(self._home))
                    account_context = SessionAccountContext.load(
                        self._home,
                        self._manager,
                        self._metadata,
                        account_runtime=acct_home,
                    )
                    account_context.require_active_available(self.provider)
                    kwargs = account_context.backend_kwargs(self.provider)
                    selected = kwargs.get("account")
                    if not isinstance(selected, AccountId) or not account_context.store.contains(selected):
                        raise _ProviderResolutionFailure("provider_credentials_unavailable")
                    credential = acct_home.credentials(self.provider, selected)
                    if credential.read() is None:
                        raise _ProviderResolutionFailure("provider_credentials_unavailable")
                    backend_kwargs.update(kwargs)
                backend_kwargs["require_credentials"] = True
            backend, selected_model = self._backend_builder(
                self.provider, self.model, **backend_kwargs
            )
            return backend, selected_model, account_context
        except _ProviderResolutionFailure:
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            reason = classify_provider_failure(exc)
            if reason is None:
                raise _ProviderResolutionFailure("provider_credentials_unavailable") from exc
            raise _ProviderResolutionFailure(reason) from exc

    def _acquire_run(self, backend: CompletionBackend) -> None:
        if not is_owned_completion_backend(backend):
            return
        key = id(backend)
        self._active_runs[key] = self._active_runs.get(key, 0) + 1

    def _release_run(self, backend: CompletionBackend) -> None:
        if not is_owned_completion_backend(backend):
            return
        key = id(backend)
        remaining = self._active_runs.get(key, 0) - 1
        if remaining > 0:
            self._active_runs[key] = remaining
        else:
            self._active_runs.pop(key, None)

    async def _close_owned_backend(
        self,
        backend: OwnedCompletionBackend,
        *,
        report_failure: CloseFailureReporter | None = None,
    ) -> CloseOutcome:
        backend.retire()
        key = id(backend)
        task = self._closing_backends.get(key)
        if task is None:

            async def _run() -> CloseOutcome:
                try:
                    return await backend.aclose(report_failure=report_failure)
                finally:
                    if self._closing_backends.get(key) is asyncio.current_task():
                        self._closing_backends.pop(key, None)
                    self._retained_close_ids.discard(key)
                    self._active_runs.pop(key, None)
                    if not task_is_cancelling():
                        self._owned_backends = [
                            item for item in self._owned_backends if item is not backend
                        ]

            task = asyncio.create_task(_run())
            self._closing_backends[key] = task
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                if key not in self._retained_close_ids:
                    self._retained_close_ids.add(key)
                    retain_background_closes((task,), report_failure)  # type: ignore[arg-type]
            elif not task.cancelled():
                with suppress(BaseException):
                    task.exception()
            raise

    async def _close_replaced_backend(self, backend: CompletionBackend | None) -> None:
        if backend is None or not is_owned_completion_backend(backend):
            return
        with suppress(Exception):
            await self._close_owned_backend(backend)

    async def _close_if_inactive(self, backend: CompletionBackend) -> None:
        if backend is self._active_backend or not is_owned_completion_backend(backend):
            return
        key = id(backend)
        if self._active_runs.get(key, 0) > 0:
            return
        if (
            all(item is not backend for item in self._owned_backends)
            and key not in self._closing_backends
        ):
            return
        await self._close_replaced_backend(backend)

    async def _close_inactive_backends(
        self,
        *,
        keep: CompletionBackend | None = None,
        extra: CompletionBackend | None = None,
    ) -> None:
        targets: list[OwnedCompletionBackend] = [
            item
            for item in self._owned_backends
            if item is not keep and item is not self._active_backend
        ]
        if (
            extra is not None
            and extra is not keep
            and extra is not self._active_backend
            and is_owned_completion_backend(extra)
            and all(item is not extra for item in targets)
        ):
            targets.append(extra)
        for backend in targets:
            backend.retire()
        for backend in targets:
            await self._close_replaced_backend(backend)

    async def prepare_for_turn(self) -> ResidentBackendResolution:
        """Resolve credentials and construct a usable owned backend off the event loop."""
        async with self._resolve_lock:
            if self._retired:
                return ResidentBackendResolution(
                    ready=False,
                    backend=None,
                    provider_state="degraded",
                    reason="provider_credentials_unavailable",
                )
            previous = self._active_backend
            await self._close_inactive_backends(keep=previous)
            try:
                backend, selected_model, account_context = await run_must_complete_thread_call(
                    self._resolve_off_loop
                )
            except _ProviderResolutionFailure as exc:
                self._active_backend = None
                self._active_account_context = None
                self._provider_state = "degraded"
                self._provider_reason = exc.reason
                await self._close_inactive_backends(extra=previous)
                self._notify()
                return ResidentBackendResolution(
                    ready=False,
                    backend=None,
                    provider_state="degraded",
                    reason=exc.reason,
                )
            if self._retired:
                await self._close_inactive_backends(extra=backend)
                return ResidentBackendResolution(
                    ready=False,
                    backend=None,
                    provider_state="degraded",
                    reason="provider_credentials_unavailable",
                )
            self.model = selected_model
            self._active_backend = backend
            self._active_account_context = account_context
            if is_owned_completion_backend(backend) and all(
                item is not backend for item in self._owned_backends
            ):
                self._owned_backends.append(backend)
            await self._close_inactive_backends(
                keep=backend,
                extra=previous if previous is not backend else None,
            )
            if self._retired:
                await self._close_inactive_backends(extra=backend)
                return ResidentBackendResolution(
                    ready=False,
                    backend=None,
                    provider_state="degraded",
                    reason="provider_credentials_unavailable",
                )
            if self._token_budget is not None and isinstance(backend, ContextWindowBackend):
                backend.set_token_budget(self._token_budget)
            self._provider_state = "ready"
            self._provider_reason = None
            self._notify()
            return ResidentBackendResolution(
                ready=True,
                backend=self,
                provider_state="ready",
                reason=None,
            )

    def record_call_failure(
        self,
        error: BaseException | ErrorInfo,
        *,
        backend: CompletionBackend | None = None,
    ) -> ResidentProviderFailureReason | None:
        """Update provider state when a live call detects revoked/unavailable credentials or offline error."""
        reason = classify_provider_failure(error)
        if reason is None:
            return None
        if backend is not None and backend is not self._active_backend:
            if is_owned_completion_backend(backend):
                backend.retire()
            return reason
        active = self._active_backend
        if active is not None and is_owned_completion_backend(active):
            active.retire()
        self._active_backend = None
        self._active_account_context = None
        self._provider_state = "degraded"
        self._provider_reason = reason
        self._notify()
        return reason

    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        if self._retired or self._active_backend is None:
            raise ResidentProviderUnavailableError(
                self._provider_reason or "provider_credentials_unavailable"
            )
        backend = self._active_backend
        try:
            run = backend.complete(messages, tool_schemas, control=control)
        except BaseException as exc:
            self.record_call_failure(exc, backend=backend)
            raise
        self._acquire_run(backend)
        return _ObservedCompletionRun(run, self, backend)  # type: ignore[return-value]

    def retire(self) -> None:
        self._retired = True
        if self._active_backend is not None and is_owned_completion_backend(self._active_backend):
            self._active_backend.retire()
        self._active_backend = None
        for backend in self._owned_backends:
            backend.retire()

    async def aclose(
        self, *, report_failure: CloseFailureReporter | None = None
    ) -> CloseOutcome:
        self.retire()
        owners = tuple(self._owned_backends)
        failures: list[CloseFailure] = []
        for index, owner in enumerate(owners):
            try:
                outcome = await self._close_owned_backend(
                    owner, report_failure=report_failure
                )
            except BaseException as exc:
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                    raise
                failures.append(CloseFailure(index, exc))
            else:
                failures.extend(outcome.failures)
        pending = tuple(self._closing_backends.items())
        for offset, (key, task) in enumerate(pending, start=len(owners)):
            try:
                outcome = await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.done() and key not in self._retained_close_ids:
                    self._retained_close_ids.add(key)
                    retain_background_closes((task,), report_failure)  # type: ignore[arg-type]
                raise
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                failures.append(CloseFailure(offset, exc))
            else:
                failures.extend(outcome.failures)
        return CloseOutcome(tuple(failures))


__all__ = [
    "ResidentBackendOwner",
    "ResidentBackendResolution",
    "ResidentProviderFailureReason",
    "ResidentProviderState",
    "ResidentProviderUnavailableError",
    "classify_provider_failure",
    "validate_resident_provider_model",
]
