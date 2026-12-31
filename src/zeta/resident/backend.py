"""Lazy, credential-independent provider backend ownership for resident sessions."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from ..accounts import (
    AccountCredentialLockTimeoutError,
    AccountError,
    AccountId,
    AccountLockBusyError,
    AccountRegistryBrokenError,
    AccountUnavailableError,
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
from ..protocol.terminal_error import MODEL_NOT_FOUND, ProviderCause, provider_cause
from ..protocol.types import (
    CompletionBackend,
    ContextWindowBackend,
    ErrorInfo,
    Message,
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
    report_loop_cleanup_failure,
    retain_background_closes,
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


LOGGED_OUT = provider_cause("logged_out")
PROVIDER_ERROR = provider_cause("provider_error")


class _ProviderResolutionFailure(RuntimeError):
    def __init__(self, reason: ResidentProviderFailureReason, cause: ProviderCause | None) -> None:
        self.reason = reason
        self.cause = cause
        super().__init__(reason)


def _no_credential() -> _ProviderResolutionFailure:
    return _ProviderResolutionFailure("provider_credentials_unavailable", LOGGED_OUT)


@dataclass(frozen=True, slots=True)
class ResidentBackendResolution:
    """Closed outcome of lazy off-loop provider/account resolution."""

    ready: bool
    backend: CompletionBackend | None
    provider_state: Literal["ready", "degraded"]
    reason: ResidentProviderFailureReason | None = None
    cause: ProviderCause | None = None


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


def provider_failure_cause(
    error: BaseException | ErrorInfo, *, resets_at: datetime | None = None
) -> ProviderCause | None:
    """Map one typed provider failure to its closed reply cause; None when it is not a provider failure.

    Only typed facts count: exception classes, typed attributes, and the shared classifier above.
    A refused or missing login is ``logged_out``; credential I/O, a malformed response, and every
    other provider failure is ``provider_error``. ``resets_at`` is the provider's own reset, if any.
    """
    if isinstance(error, _ProviderResolutionFailure):
        return error.cause
    if isinstance(error, ErrorInfo):
        if error.code == "subscription_limit":
            return provider_cause("usage_limit", resets_at)
        reason = classify_provider_failure(error)
        if reason == "provider_auth_failed":
            return LOGGED_OUT
        # MODEL_NOT_FOUND without provider_error is the runtime's local listing refusal: still the provider's cause
        return PROVIDER_ERROR if reason is not None or error.provider_error or error.code == MODEL_NOT_FOUND else None
    limit = getattr(error, "subscription_limit", None)
    if limit is not None:
        reset = getattr(limit, "resets_at", None)
        return provider_cause("usage_limit", reset if isinstance(reset, datetime) else None)
    if isinstance(error, (ProviderLoginRequiredError, AccountUnavailableError)):
        return LOGGED_OUT
    if classify_provider_failure(error) == "provider_auth_failed":
        return LOGGED_OUT
    if isinstance(error, (AnthropicAuthError, CodexAuthError)) and not isinstance(
        error.__cause__, (OSError, ValueError)
    ):
        return LOGGED_OUT
    return PROVIDER_ERROR


def _observe_task_failure(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()


@dataclass(slots=True, eq=False)
class _BackendLifetime:
    backend: CompletionBackend
    account_context: SessionAccountContext | None = None
    runs: int = 0
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    close_task: asyncio.Task[CloseOutcome] | None = None


class _ObservedCompletionRun:
    """Hold the originating backend until the inner run has unwound."""

    def __init__(
        self,
        inner: CompletionRun,
        owner: ResidentBackendOwner,
        lifetime: _BackendLifetime,
    ) -> None:
        self._inner = inner
        self._owner = owner
        self._lifetime = lifetime
        self._step = asyncio.Lock()
        self._finish_task: asyncio.Task[None] | None = None

    def __aiter__(self) -> _ObservedCompletionRun:
        return self

    async def __anext__(self) -> StreamEvent:
        async with self._step:
            if self._finish_task is not None:
                raise StopAsyncIteration
            try:
                event = await self._inner.__anext__()
            except BaseException as exc:
                try:
                    if not isinstance(exc, StopAsyncIteration):
                        self._owner.record_call_failure(exc, backend=self._lifetime.backend)
                finally:
                    with suppress(Exception):
                        await self._finish()
                raise
            if event.type is StreamEventType.ERROR and event.error is not None:
                self._owner.record_call_failure(event.error, backend=self._lifetime.backend)
            return event

    async def _unwind(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            await self._owner._release_run(self._lifetime)

    async def _finish(self) -> None:
        if self._finish_task is None:
            self._finish_task = asyncio.create_task(self._unwind())
            # An abandoned waiter must not leave an unobserved cleanup exception.
            self._finish_task.add_done_callback(_observe_task_failure)
        await asyncio.shield(self._finish_task)

    async def aclose(self) -> None:
        async with self._step:
            await self._finish()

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
        self._provider_cause: ProviderCause | None = None
        self._active: _BackendLifetime | None = None
        self._backends: dict[int, _BackendLifetime] = {}
        self._retired = False
        self._shutdown: asyncio.Task[CloseOutcome] | None = None
        self._resolve_lock = asyncio.Lock()
        self._dispatch_count = 0

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    @property
    def connection_setup_count(self) -> int:
        return sum(
            entry.backend.connection_setup_count
            for entry in self._backends.values()
            if is_owned_completion_backend(entry.backend)
        )

    @property
    def provider_state(self) -> ResidentProviderState:
        return self._provider_state

    @property
    def provider_reason(self) -> ResidentProviderFailureReason | None:
        return self._provider_reason

    @property
    def active_backend(self) -> CompletionBackend | None:
        """The backend the next request goes to; None until a turn resolves one."""
        return self._active.backend if self._active is not None else None

    @property
    def provider_cause(self) -> ProviderCause | None:
        """The typed cause of the current degraded state, for a terminal relay reply."""
        return self._provider_cause

    @property
    def active_account_context(self) -> SessionAccountContext | None:
        return self._active.account_context if self._active is not None else None

    def provider_health(self) -> dict[str, str | None]:
        return {
            "state": self._provider_state,
            "reason": self._provider_reason,
        }

    def set_token_budget(self, token_budget: int | None) -> None:
        self._token_budget = token_budget
        if self._active is not None and isinstance(self._active.backend, ContextWindowBackend):
            self._active.backend.set_token_budget(token_budget)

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
                        raise _no_credential()
                else:
                    acct_home = self._account_homes.open(account_home(self._home))
                    account_context = SessionAccountContext.load(
                        self._home,
                        self._manager,
                        self._metadata,
                        account_runtime=acct_home,
                    )
                    account_context.require_active_available(self.provider, self.model)
                    kwargs = account_context.backend_kwargs(self.provider, self.model)
                    if canonical in {"anthropic", "codex"}:
                        selected = kwargs.get("account")
                        if not isinstance(selected, AccountId) or not account_context.store.contains(selected):
                            raise _no_credential()
                        credential = acct_home.credentials(self.provider, selected)
                        if credential.read() is None:
                            raise _no_credential()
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
            reason = classify_provider_failure(exc) or "provider_credentials_unavailable"
            raise _ProviderResolutionFailure(reason, provider_failure_cause(exc)) from exc

    def _track(self, backend: CompletionBackend) -> _BackendLifetime:
        key = id(backend)
        entry = self._backends.get(key)
        if entry is None:
            entry = self._backends[key] = _BackendLifetime(backend)
        return entry

    def _retire_backend(
        self, entry: _BackendLifetime, report_failure: CloseFailureReporter | None = None
    ) -> asyncio.Task[CloseOutcome]:
        if self._active is entry:
            self._active = None
        if entry.close_task is None:
            entry.close_task = asyncio.create_task(self._close_backend(entry, report_failure))
        return entry.close_task

    async def _close_backend(
        self, entry: _BackendLifetime, report_failure: CloseFailureReporter | None
    ) -> CloseOutcome:
        backend = entry.backend
        try:
            if entry.runs:
                await entry.drained.wait()
            # Even transport retirement can break an existing run's next borrow.
            if not is_owned_completion_backend(backend):
                return CloseOutcome(())
            try:
                backend.retire()
                outcome = await backend.aclose(report_failure=report_failure)
            except Exception as exc:  # noqa: BLE001 - close failures are returned to the owner
                outcome = CloseOutcome((CloseFailure(0, exc),))
            if self._shutdown is None:
                for failure in outcome.failures:
                    report_loop_cleanup_failure(
                        failure.error, stage="resident_backend_close", index=failure.index
                    )
            return outcome
        finally:
            self._backends.pop(id(backend))

    async def _release_run(self, entry: _BackendLifetime) -> None:
        entry.runs -= 1
        if entry.runs == 0:
            entry.drained.set()
            if entry.close_task is not None:
                await asyncio.shield(entry.close_task)

    async def _drain_idle_backends(self) -> None:
        for entry in tuple(self._backends.values()):
            if entry.close_task is not None and entry.runs == 0:
                await asyncio.shield(entry.close_task)

    def _discard_resolution(self, entry: _BackendLifetime) -> None:
        # Shutdown collects late builds under the resolve lock, including their close outcome.
        if entry is not self._active and self._shutdown is None:
            self._retire_backend(entry)

    async def _resolve(self) -> tuple[CompletionBackend, str, SessionAccountContext | None]:
        result: tuple[CompletionBackend, str, SessionAccountContext | None] | _ProviderResolutionFailure | None = None

        def build() -> None:
            nonlocal result
            try:
                result = self._resolve_off_loop()
            except _ProviderResolutionFailure as exc:
                result = exc

        try:
            await run_must_complete_thread_call(build)
        except asyncio.CancelledError:
            # The worker has finished; cancellation must not lose its backend.
            if isinstance(result, tuple):
                self._discard_resolution(self._track(result[0]))
            raise
        if isinstance(result, _ProviderResolutionFailure):
            raise result
        assert result is not None
        return result

    def _unavailable(self) -> ResidentBackendResolution:
        return ResidentBackendResolution(
            ready=False,
            backend=None,
            provider_state="degraded",
            reason=self._provider_reason or "provider_credentials_unavailable",
            cause=self._provider_cause,
        )

    async def prepare_for_turn(self) -> ResidentBackendResolution:
        """Resolve credentials off-loop without waiting for runs on retired backends."""
        async with self._resolve_lock:
            if self._retired:
                return self._unavailable()
            await self._drain_idle_backends()
            if self._retired:
                return self._unavailable()
            try:
                backend, selected_model, context = await self._resolve()
            except _ProviderResolutionFailure as exc:
                if not self._retired:
                    self._degrade(exc.reason, exc.cause)
            else:
                entry = self._track(backend)
                if self._retired:
                    self._discard_resolution(entry)
                    return self._unavailable()
                if entry.close_task is None:
                    self._activate(entry, selected_model, context)
                else:
                    self._degrade("provider_credentials_unavailable", PROVIDER_ERROR)
            await self._drain_idle_backends()
            if self._active is None:
                return self._unavailable()
            return ResidentBackendResolution(ready=True, backend=self, provider_state="ready")

    def _activate(
        self, entry: _BackendLifetime, model: str, context: SessionAccountContext | None
    ) -> None:
        if self._active is not None and self._active is not entry:
            self._retire_backend(self._active)
        self._active = entry
        entry.account_context = context
        self.model = model
        if self._token_budget is not None and isinstance(entry.backend, ContextWindowBackend):
            entry.backend.set_token_budget(self._token_budget)
        self._provider_state = "ready"
        self._provider_reason = None
        self._provider_cause = None
        self._notify()

    def _degrade(self, reason: ResidentProviderFailureReason, cause: ProviderCause | None) -> None:
        if self._active is not None:
            self._retire_backend(self._active)
        self._provider_state = "degraded"
        self._provider_reason = reason
        self._provider_cause = cause
        self._notify()

    def record_call_failure(
        self,
        error: BaseException | ErrorInfo,
        *,
        backend: CompletionBackend | None = None,
    ) -> ResidentProviderFailureReason | None:
        """Stop selecting a failed backend without invalidating its existing runs."""
        reason = classify_provider_failure(error)
        if reason is not None and not self._retired and (
            backend is None or (self._active is not None and backend is self._active.backend)
        ):
            self._degrade(reason, provider_failure_cause(error))
        return reason

    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        entry = self._active
        if entry is None:
            raise ResidentProviderUnavailableError(
                self._provider_reason or "provider_credentials_unavailable"
            )
        self._dispatch_count += 1
        try:
            run = entry.backend.complete(messages, tool_schemas, control=control)
        except BaseException as exc:
            self.record_call_failure(exc, backend=entry.backend)
            raise
        entry.runs += 1
        entry.drained.clear()
        return _ObservedCompletionRun(run, self, entry)  # type: ignore[return-value]

    def retire(self) -> None:
        if self._retired:
            return
        self._retired = True
        for entry in self._backends.values():
            self._retire_backend(entry)

    async def aclose(
        self, *, report_failure: CloseFailureReporter | None = None
    ) -> CloseOutcome:
        task = self._shutdown
        if task is None:
            self._retired = True
            tasks = [self._retire_backend(entry, report_failure) for entry in self._backends.values()]
            task = self._shutdown = asyncio.create_task(self._finish_shutdown(tasks, report_failure))
            retain_background_closes((task,), report_failure)
        return await asyncio.shield(task)

    async def _finish_shutdown(
        self,
        tasks: list[asyncio.Task[CloseOutcome]],
        report_failure: CloseFailureReporter | None,
    ) -> CloseOutcome:
        try:
            # A build already off-loop must hand back its result before shutdown returns.
            async with self._resolve_lock:
                tasks.extend(
                    self._retire_backend(entry, report_failure)
                    for entry in self._backends.values()
                    if entry.close_task is None
                )
            failures: list[CloseFailure] = []
            for task in tasks:
                outcome = await asyncio.shield(task)
                failures.extend(outcome.failures)
            return CloseOutcome(tuple(failures))
        finally:
            self._shutdown = None


__all__ = [
    "ResidentBackendOwner",
    "ResidentBackendResolution",
    "ResidentProviderFailureReason",
    "ResidentProviderState",
    "ResidentProviderUnavailableError",
    "classify_provider_failure",
    "provider_failure_cause",
    "validate_resident_provider_model",
]
