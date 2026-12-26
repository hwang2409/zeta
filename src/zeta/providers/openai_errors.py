"""Safe errors at the Chat Completions seam; never display provider error bodies."""

from collections.abc import Mapping

from .stream_errors import decode_stream_error
from .transport import retry_after_seconds


class OpenAICompatError(RuntimeError):
    provider_error = True

    def __init__(
        self, message: str, *, code: str = "stream_error",
        status_code: int | None = None, retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


def response_error(
    status: int, *, headers: Mapping[str, str] | None = None, keyed: bool = False,
) -> OpenAICompatError:
    delay = retry_after_seconds(headers)
    retryable = status in {408, 409, 425, 429} or 500 <= status <= 599
    if status == 401:
        code, message = "auth_error", "OpenAI-compatible endpoint rejected authentication; check the account or sign in again"
    elif status == 402:
        if keyed:
            # A keyed endpoint 402 is an account credit limit, never a Retry-After rate hold.
            delay = None
            retryable = False
        else:
            retryable = delay is not None
        code, message = "insufficient_credits", "OpenAI-compatible endpoint has insufficient credits"
    elif status == 403:
        code, message = "permission_denied", "OpenAI-compatible endpoint denied the request; check permissions or moderation settings"
    elif status in {400, 404, 422}:
        code, message = "invalid_request", "OpenAI-compatible endpoint rejected the request, model, or capability"
    elif status == 429:
        code, message = "rate_limit_error", "OpenAI-compatible endpoint is rate limited"
    elif 500 <= status <= 599:
        code, message = "server_error", "OpenAI-compatible endpoint is temporarily unavailable"
    else:
        code, message = "http_error", "OpenAI-compatible endpoint returned an unexpected status"
    return OpenAICompatError(message, code=code, status_code=status, retryable=retryable, retry_after=delay)


def upstream_error(value: object) -> OpenAICompatError:
    if isinstance(value, Mapping):
        detail = decode_stream_error(value)
        status = detail.status_code
        raw = value.get("code")
        if status is None:
            if type(raw) is int or (type(raw) is str and len(raw) == 3 and raw.isascii() and raw.isdecimal()):
                status = int(raw)
            else:
                status = {
                    "invalid_api_key": 401, "authentication_error": 401,
                    "permission_denied": 403, "invalid_request_error": 400,
                    "model_not_found": 404, "rate_limit_exceeded": 429,
                }.get(detail.code or "")
        if status is None:
            status = {"overloaded_error": 529, "rate_limit_error": 429, "server_error": 500}.get(detail.retry_reason or "")
        if status is not None and 400 <= status <= 599:
            return response_error(status)
    return OpenAICompatError("OpenAI-compatible endpoint reported a stream error")
