"""In-memory credential selection evidence for a single provider attempt."""

from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import NewType

_CredentialFingerprint = tuple[int, int, int, int]


def credential_fingerprint(token_store: object) -> _CredentialFingerprint | None:
    path = getattr(token_store, "path", None)
    if not isinstance(path, Path):
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


class _CredentialSelection:
    def __init__(self, fingerprint: object = None, *, parent: "_CredentialSelection | None" = None):
        self.fingerprint = fingerprint
        self._parent = parent

    def record(self, fingerprint: object) -> None:
        self.fingerprint = fingerprint
        if self._parent is not None:
            self._parent.record(fingerprint)


_credential_selection: ContextVar[_CredentialSelection | None] = ContextVar(
    "credential_selection", default=None,
)


@contextmanager
def _observe_selection(selection: _CredentialSelection) -> Iterator[None]:
    token = _credential_selection.set(selection)
    try:
        yield
    finally:
        _credential_selection.reset(token)


CredentialGeneration = NewType("CredentialGeneration", bytes)


@dataclass(frozen=True, slots=True)
class ExistingCredentialAttempt:
    token: str = field(repr=False)
    generation: CredentialGeneration = field(repr=False)
    _fingerprint: _CredentialFingerprint | None = field(default=None, repr=False, compare=False)


def _record_selection(fingerprint: _CredentialFingerprint | None) -> None:
    if (selection := _credential_selection.get()) is not None:
        selection.record(fingerprint)


async def _selected_token(attempt: Awaitable[ExistingCredentialAttempt]) -> str:
    selected = await attempt
    _record_selection(selected._fingerprint)
    return selected.token
