"""Suppress HTTP diagnostics for secret-bearing requests without muting other tasks."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_PRIVATE = ContextVar("private_http_io", default=False)
_BASE_LOGGER_NAMES = frozenset(("asyncio", "httpx", "httpcore"))
_BASE_PREFIXES = ("httpcore.",)


def _public_http_record(_record: logging.LogRecord) -> bool:
    return not _PRIVATE.get()


@contextmanager
def private_http_io(*extra_prefixes: str) -> Iterator[None]:
    # At DEBUG, httpcore can log response headers verbatim.
    prefixes = ("httpcore.", *extra_prefixes) if extra_prefixes else _BASE_PREFIXES
    for name, logger in list(logging.Logger.manager.loggerDict.items()):
        if (
            isinstance(logger, logging.Logger)
            and (name in _BASE_LOGGER_NAMES or name.startswith(prefixes))
            and _public_http_record not in logger.filters
        ):
            logger.addFilter(_public_http_record)
    token = _PRIVATE.set(True)
    try:
        yield
    finally:
        _PRIVATE.reset(token)
