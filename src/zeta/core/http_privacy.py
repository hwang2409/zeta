"""Suppress unsafe HTTP diagnostics and carry redacted response facts."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_PRIVATE = ContextVar("private_http_io", default=False)


def _public_http_record(_record: logging.LogRecord) -> bool:
    return not _PRIVATE.get()


@contextmanager
def private_http_io(*extra_prefixes: str) -> Iterator[None]:
    # At DEBUG, httpcore can log response headers verbatim.
    for name, logger in logging.Logger.manager.loggerDict.copy().items():
        if isinstance(logger, logging.Logger) and (
            name in ("asyncio", "httpx", "httpcore") or name.startswith(("httpcore.", *extra_prefixes))
        ):
            logger.addFilter(_public_http_record)
    token = _PRIVATE.set(True)
    try:
        yield
    finally:
        _PRIVATE.reset(token)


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
