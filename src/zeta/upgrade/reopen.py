"""Ordered same-host startup from verified waiter intent, on success or old-build abort."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from . import lifecycle


@dataclass(frozen=True, slots=True)
class _Opening:
    home: Path
    claim: lifecycle.ReopenClaim


_opening: ContextVar[_Opening | None] = ContextVar("upgrade_root_opening", default=None)


def _failed(root: lifecycle.Root) -> lifecycle.RecoveryRequired:
    return lifecycle.RecoveryRequired(f"upgrade recovery required for session {root.session_id}")


def verify_opened_root(*, home: Path, session_id: str) -> None:
    """Call under the exact opened root's execution lease, before composing it."""
    opening = _opening.get()
    if opening is None:
        return
    root = opening.claim.root
    if home != opening.home or session_id != root.session_id or not root.is_current(home):
        raise _failed(root)


@contextmanager
def opening_root(*, home: Path, claim: lifecycle.ReopenClaim) -> Iterator[None]:
    # Also reject a missing/replaced root before even attempting a writer open.
    if not claim.root.is_current(home):
        raise _failed(claim.root)
    token = _opening.set(_Opening(home, claim))
    try:
        yield
    finally:
        _opening.reset(token)


async def reopen_roots(
    *, home: Path, surface: lifecycle.Surface,
    activate: Callable[[lifecycle.ReopenClaim], Awaitable[None]],
) -> None:
    """Resume each exact proven root on its ordinary host path before admitting work.

    The host's activation holds the execution lease across the callback return.
    Failure leaves the failed claim pending and callers must not start admission.
    """
    for claim in lifecycle.pending_reopens(home=home, surface=surface):
        with opening_root(home=home, claim=claim):
            await activate(claim)
        if not lifecycle.record_activation(home=home, claim=claim):
            raise _failed(claim.root)
