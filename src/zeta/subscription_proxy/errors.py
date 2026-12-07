"""Closed, content-free errors for the local subscription proxy."""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from enum import Enum

import httpx

from ..accounts.store import AccountCredentialLockTimeoutError
from ..core.http_privacy import UpstreamResponse
from ..oauth import ProviderLoginRequiredError
from ..providers.anthropic_errors import (
    AnthropicAuthError,
    AnthropicBackendError,
    AnthropicStreamError,
)
from ..providers.completion import (
    CompletionCleanupError,
    PrematureCompletionError,
    ProviderStallError,
)
from ..providers.google import GoogleModelNotFound, GoogleRequestInvalid
from ..providers.google_unavailable import GoogleIntegrationUnavailable


class Fault(Enum):
    INVALID = 400, "invalid_request_error", "Invalid Messages request."
    AUTH = 401, "authentication_error", "Local authentication failed."
    LOGIN = 401, "authentication_error", "Provider authentication failed."
    NOT_FOUND = 404, "not_found_error", "Account or model not found."
    LARGE = 413, "request_too_large", "Request body is too large."
    BUSY = 429, "rate_limit_error", "Local request limit reached."
    LIMITED = 429, "rate_limit_error", "Provider request limit reached."
    UPSTREAM = 502, "api_error", "Provider completion failed."
    INTERNAL = 500, "api_error", "Local proxy failed."

    def response(self, request_id: str) -> tuple[int, dict]:
        status, kind, message = self.value
        return status, {
            "type": "error", "error": {"type": kind, "message": message},
            "request_id": request_id,
        }


class Reason(Enum):
    """Closed local failure stages; a diagnostic carries only this value, never provider content."""

    REQUEST = "request"  # the caller's request failed local validation
    BACKEND = "backend"  # account routing or backend construction failed before any provider call
    STREAM_PARSE = "stream_parse"  # the local decoder refused a provider stream
    TERMINAL = "terminal"  # the stream had no, a repeated, or an empty terminal message
    PROJECTION = "projection"  # the provider result could not be projected to the caller's API
    SERIALIZATION = "serialization"  # the projected payload could not be encoded as JSON
    INTERNAL = "internal"  # any other local failure


class Rejected(Exception):
    def __init__(
        self, fault: Fault = Fault.INVALID, *, upstream_response: UpstreamResponse | None = None,
        reason: Reason | None = None,
    ) -> None:
        super().__init__(fault.value[2])
        self.fault = fault
        self.upstream_response = upstream_response
        self.reason = reason


def classify(error: object) -> Fault:
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if isinstance(error, Rejected):
        return error.fault
    if isinstance(error, GoogleRequestInvalid):
        return Fault.INVALID
    if isinstance(error, GoogleModelNotFound):
        return Fault.NOT_FOUND
    if status == 429 or code == "rate_limit_error" or getattr(error, "subscription_limit", None):
        return Fault.LIMITED
    if isinstance(error, (AnthropicAuthError, ProviderLoginRequiredError)) or status in (401, 403) or code == "auth_error":
        return Fault.LOGIN
    if isinstance(error, (
        AnthropicBackendError, AccountCredentialLockTimeoutError, httpx.HTTPError,
        TimeoutError, CompletionCleanupError, PrematureCompletionError, ProviderStallError, GoogleIntegrationUnavailable,
    )) or status is not None or getattr(error, "provider_error", False):
        return Fault.UPSTREAM
    return Fault.INTERNAL


def status(text: str) -> None:
    with suppress(OSError):
        print(text, file=sys.stderr, flush=True)


_recorded = ContextVar[list[bool] | None]("proxy_failure_recorded", default=None)


@contextmanager
def request_diagnostics() -> Iterator[None]:
    # The admitted completion and provider attempts run in descendant tasks.
    token = _recorded.set([False])
    try:
        yield
    finally:
        _recorded.reset(token)


def stream_rejected(error: BaseException) -> bool:
    """The local Anthropic decoder refused a stream: not a provider error event, transport loss, stall, or mid-stream cutoff.

    A 200 that ends before `message_start` counts as a refusal: the decoder skips bytes that hold no valid
    event, so an empty stream and an unreadable one raise the same error.
    """
    # A provider `error` event always sets `anthropic_error_type`, even to None when its type is unknown.
    return (isinstance(error, AnthropicStreamError) and error.code == AnthropicStreamError.code
            and error.__cause__ is None and not error.retryable and not error.is_stall
            and not hasattr(error, "anthropic_error_type"))


def record_failure(response: UpstreamResponse | None = None, *, reason: Reason | None = None) -> None:
    """Record one failure per request: upstream when `reason` is None, else the local stage."""
    recorded = _recorded.get()
    if recorded is None or recorded[0]:
        return
    recorded[0] = True
    upstream_status = response.status if response is not None and 100 <= response.status <= 599 else None
    fields: dict[str, str | int] = {"stage": "upstream"} if reason is None else {"stage": "local", "reason": reason.value}
    if upstream_status is not None:
        fields["upstream_status"] = upstream_status
    if response is not None and response.anthropic_error_type is not None:
        fields["anthropic_error_type"] = response.anthropic_error_type
    status("subscription proxy failure: " + json.dumps(fields, separators=(",", ":")))
