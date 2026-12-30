"""Privacy-safe provider error facts shared by receipts and their projections."""

from typing import Literal, NotRequired, TypedDict

MODEL_NOT_FOUND = "model_not_found"
CATALOG_REASON = "model_not_in_accessible_catalog"
type CatalogReason = Literal["model_not_in_accessible_catalog"]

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
    reason: NotRequired[CatalogReason]


def catalog_terminal_error(subreason: object) -> TerminalError:
    label = f"{MODEL_NOT_FOUND} ({CATALOG_REASON})" if subreason == CATALOG_REASON else MODEL_NOT_FOUND
    error: TerminalError = {
        "kind": "provider", "code": MODEL_NOT_FOUND, "retryable": False,
        "message": f"{label}: this account cannot use the requested model; choose another model",
    }
    if subreason == CATALOG_REASON:
        error["reason"] = CATALOG_REASON
    return error


def catalog_error_from_message(message: object) -> TerminalError | None:
    # The generated message survives the existing ErrorInfo serialization shape. A
    # local admission refusal puts it on the first line and its account detail after.
    first = message.split("\n", 1)[0] if isinstance(message, str) else message
    for reason in (None, CATALOG_REASON):
        error = catalog_terminal_error(reason)
        if first == error["message"]:
            return error
    return None


def catalog_error_detail(message: str) -> str | None:
    """The account detail line after a catalog error's first line, if any."""
    if catalog_error_from_message(message) is None:
        return None
    detail = message.partition("\n")[2].strip()
    return detail.replace("\n", " ") or None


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
    if value.get("code") == MODEL_NOT_FOUND:
        catalog_error = catalog_terminal_error(value.get("reason"))
        return catalog_error if value.get("retryable") is False and value == catalog_error else None
    retryable = value.get("retryable")
    if type(retryable) is not bool:
        return None
    error = provider_terminal_error(value.get("code"), retryable=retryable)
    # Serve replays stored rows, so accept only generated text: current or the pre-refusal wording.
    legacy = {**error, "message": f"{error['code']}: stream error"}
    return error if value in (error, legacy) else None
