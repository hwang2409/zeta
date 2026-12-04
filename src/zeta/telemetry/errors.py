"""The closed ``zeta.error.code`` of a failed span.

The code is read only from machine fields (``code``, ``retry_reason``, ``status_code``) and
the exception class, never from a message: provider messages can carry request content.

Boundary: a provider classifier may inspect its own message inside the provider, but only to
pick a closed code (for example ``anthropic_errors`` turns "prompt is too long" into
``context_length_exceeded``). Telemetry receives only that closed result, never calls
``str(exc)`` or reads ``args``/message attributes, and maps any code it does not know to
``unknown``, so every result is a member of ``ERROR_CODES``.
"""

from __future__ import annotations

import asyncio

# zeta error codes and retry reasons (providers/*, protocol ErrorInfo codes), plus the
# provider codes zeta passes through: codex/OpenAI codes and Anthropic error types.
_KNOWN = {
    "invalid_request_error": "invalid_request",
    "rate_limit_error": "rate_limit",
    "rate_limit_exceeded": "rate_limit",
    "usage_limit_reached": "rate_limit",
    "subscription_limit": "rate_limit",
    "insufficient_quota": "rate_limit",
    "overloaded_error": "overloaded",
    "server_is_overloaded": "overloaded",
    "slow_down": "overloaded",
    "context_length_exceeded": "context_length",
    "auth_error": "auth",
    "authentication_error": "auth",
    "permission_denied": "auth",
    "permission_error": "auth",
    "server_error": "server_error",
    "api_error": "server_error",
    "stream_stall": "timeout",
    "timeout": "timeout",
    "account_lock_timeout": "timeout",
    "stream_error": "stream_error",
    "stream_inconsistent": "stream_error",
    "transport_error": "network",
    "model_not_found": "model_not_found",
    "not_found_error": "model_not_found",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "max_turns": "turn_limit",
}
_STATUS = {400: "invalid_request", 401: "auth", 403: "auth", 404: "model_not_found", 408: "timeout", 429: "rate_limit", 504: "timeout", 529: "overloaded"}
_CANCELLED_TYPES = (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)
ERROR_CODES = frozenset({*_KNOWN.values(), *_STATUS.values(), "cancelled", "network", "tool_error", "unknown"})


def error_code(error: object) -> str:
    """Map an exception, exception class, or ``ErrorInfo``-like object onto ``ERROR_CODES``."""
    is_type = isinstance(error, type)
    kind = error if is_type else type(error)
    if issubclass(kind, _CANCELLED_TYPES):
        return "cancelled"
    if not is_type:
        value = getattr(error, "code", None)
        if type(value) is str or isinstance(value, str):
            mapped = _KNOWN.get(value)
            if mapped is not None:
                return mapped
        value = getattr(error, "retry_reason", None)
        if type(value) is str or isinstance(value, str):
            mapped = _KNOWN.get(value)
            if mapped is not None:
                return mapped
        status = getattr(error, "status_code", None)
        if type(status) is int:
            mapped = _STATUS.get(status)
            if mapped is not None:
                return mapped
            return "server_error" if status >= 500 else "unknown"
    if issubclass(kind, TimeoutError):
        return "timeout"
    if issubclass(kind, ConnectionError):
        return "network"
    return "unknown"
