"""Closed, content-free errors for the local subscription proxy."""

from enum import Enum

import httpx

from ..accounts.store import AccountCredentialLockTimeoutError
from ..oauth import ProviderLoginRequiredError
from ..providers.anthropic_errors import AnthropicAuthError, AnthropicBackendError
from ..providers.completion import (
    CompletionCleanupError,
    PrematureCompletionError,
    ProviderStallError,
)
from ..providers.google import GoogleModelNotFound, GoogleRequestInvalid
from ..providers.google_unavailable import GoogleIntegrationUnavailable


class Fault(Enum):
    INVALID = 400, "invalid_request_error", "Invalid Messages request."
    STREAM = 400, "invalid_request_error", "Streaming is not supported."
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


class Rejected(Exception):
    def __init__(self, fault: Fault = Fault.INVALID) -> None:
        super().__init__(fault.value[2])
        self.fault = fault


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
