"""Redacted HTTP facts carried by provider failures and completion results."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class UpstreamResponse:
    status: int
    anthropic_error_type: str | None = None


def response_from_error(error: object) -> UpstreamResponse | None:
    while isinstance(error, BaseException):
        response = getattr(error, "upstream_response", None)
        if isinstance(response, UpstreamResponse):
            return response
        error = error.__cause__
    return None
