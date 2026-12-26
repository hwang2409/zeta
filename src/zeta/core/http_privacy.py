"""Suppress unsafe HTTP diagnostics and carry redacted response facts."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

# Logger-name prefixes whose records are private in this context; None outside private_http_io.
_PRIVATE: ContextVar[tuple[str, ...] | None] = ContextVar("private_http_io", default=None)


def _public_http_record(record: logging.LogRecord) -> bool:
    prefixes = _PRIVATE.get()
    if prefixes is None:
        return True
    name = record.name
    return not (name in ("asyncio", "httpx", "httpcore") or name.startswith(("httpcore.", *prefixes)))


@contextmanager
def private_http_io(*extra_prefixes: str) -> Iterator[None]:
    # At DEBUG, httpcore can log response headers verbatim. Logger filters do not see records
    # propagated from child loggers, and httpcore creates its loggers lazily, so filter at the
    # handlers by record name instead.
    loggers = [logging.getLogger(), *logging.Logger.manager.loggerDict.copy().values()]
    for logger in loggers:
        for handler in getattr(logger, "handlers", ()):
            handler.addFilter(_public_http_record)
    if logging.lastResort is not None:
        logging.lastResort.addFilter(_public_http_record)
    token = _PRIVATE.set((*(_PRIVATE.get() or ()), *extra_prefixes))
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
