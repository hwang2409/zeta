"""Suppress HTTP diagnostics for secret-bearing requests without muting other tasks."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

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
