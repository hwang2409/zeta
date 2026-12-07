"""Privacy-safe provider error facts shared by receipts and their projections."""

from typing import TypedDict

# Even a string shaped like a code can contain a credential or account identifier.
_PROVIDER_CODES = frozenset({
    "api_error", "auth_error", "backend_error", "billing_error", "content_filter",
    "context_length_exceeded", "cyber_policy", "http_error", "insufficient_quota",
    "invalid_request_error", "not_found_error", "overloaded_error", "permission_error",
    "rate_limit_error", "rate_limit_exceeded", "server_error", "server_is_overloaded",
    "slow_down", "stream_error", "stream_inconsistent", "timeout", "timeout_error",
})


class TerminalError(TypedDict):
    kind: str
    code: str
    retryable: bool
    message: str


def safe_provider_code(value: object) -> str:
    return value if isinstance(value, str) and value in _PROVIDER_CODES else "unknown"


_REFUSAL_CODES = frozenset({"content_filter", "cyber_policy"})


def provider_terminal_error(code: object, *, retryable: bool) -> TerminalError:
    code = safe_provider_code(code)
    if code in _REFUSAL_CODES:
        message = f"provider refused ({code}); {'retryable' if retryable else 'not retryable'}"
    elif code != "unknown":
        message = f"{code}: stream error"
    else:
        message = "provider stream error"
    return {"kind": "provider", "code": code, "retryable": retryable, "message": message}


def read_terminal_error(value: object) -> TerminalError | None:
    if not isinstance(value, dict) or value.get("kind") != "provider":
        return None
    retryable = value.get("retryable")
    if type(retryable) is not bool or type(value.get("message")) is not str:
        return None
    error = provider_terminal_error(value.get("code"), retryable=retryable)
    # The message is derived from the code, so records written with older wording still read.
    return error if value.keys() == error.keys() and value["code"] == error["code"] else None
