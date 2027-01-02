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
    # Instead of raising: the host continues its ordinary open of the root (TUI).
    fall_back: Callable[[lifecycle.RecoveryRequired], None] | None = None


_opening: ContextVar[_Opening | None] = ContextVar("upgrade_root_opening", default=None)


def _failed(root: lifecycle.Root) -> lifecycle.RecoveryRequired:
    return lifecycle.RecoveryRequired(f"upgrade recovery required for session {root.session_id}")


def claims_root(session_id: str) -> bool:
    """Whether an ordered upgrade reopen is opening exactly this root now."""
    opening = _opening.get()
    return opening is not None and opening.claim.root.session_id == session_id


def verify_opened_root(*, home: Path, session_id: str) -> None:
    """Call under the exact opened root's execution lease, before composing it."""
    opening = _opening.get()
    if opening is None or session_id != opening.claim.root.session_id:
        return  # not the claimed root, for example a child the root's startup opens
    root = opening.claim.root
    if home.resolve() != opening.home.resolve() or not root.is_current(home):
        if opening.fall_back is None:
            raise _failed(root)
        opening.fall_back(_failed(root))


@contextmanager
def opening_root(
    *, home: Path, claim: lifecycle.ReopenClaim,
    fall_back: Callable[[lifecycle.RecoveryRequired], None] | None = None,
) -> Iterator[None]:
    # Also reject a missing/replaced root before even attempting a writer open.
    if not claim.root.is_current(home):
        raise _failed(claim.root)
    token = _opening.set(_Opening(home, claim, fall_back))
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
            try:
                await activate(claim)
            except lifecycle.RecoveryRequired:
                raise
            except Exception as exc:  # name the root that did not reopen
                raise _failed(claim.root) from exc
        if not lifecycle.record_activation(home=home, claim=claim):
            raise _failed(claim.root)
