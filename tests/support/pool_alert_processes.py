"""Process targets for the ZETA-630 S6 class-exhausted alert tests (spawn-importable)."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path

from tests.support.owned import hang_guard
from zeta.accounts import AccountId, AccountStore


def exhaust(home: str, session_dir: str, class_name: str, models: list[str], barrier) -> None:
    """One process reaching Exhausted at the same moment as another."""
    from zeta.accounts.pool_alert import class_exhausted

    barrier.wait(timeout=hang_guard(10))
    class_exhausted(AccountStore(home), Path(session_dir), class_name, models)


def crash_after_claim(home: str, session_dir: str, class_name: str, models: list[str]) -> None:
    """Claim the alert under the pool lock, then die before any attention write."""
    from zeta.accounts import pool_alert

    def crash(*_args, **_kwargs):
        os.kill(os.getpid(), signal.SIGKILL)

    pool_alert._file = crash
    pool_alert.class_exhausted(AccountStore(home), Path(session_dir), class_name, models)


def choose_once(home: str, model: str, current: str, out: str) -> None:
    """A second process choosing while the first one writes its attention item."""
    choice = AccountStore(home).pool.choose((model,), AccountId(*current.split(":", 1)))
    Path(out).write_text(json.dumps(None if choice is None else str(choice.account)))


def spawn_in_other_root(home: str, out: str) -> None:
    """Root B: open its own session, spawn a codex child, read the pool status, look for notices."""
    from zeta.accounts import SessionAccountContext
    from zeta.core.session import SessionManager
    from zeta.server.handlers.resources.account_list import project_pool

    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="gpt-6.2-sol", cwd=home)
    try:
        context = SessionAccountContext.load(home, manager, opened.metadata)
        child = context.child_snapshot("codex", "gpt-6.2-sol", spread=True)
        pool = project_pool((AccountStore(home).pool.status(), ()))
        attention = opened.store.session_dir / "attention"
        Path(out).write_text(json.dumps({
            "pin": str(child.snapshot()["codex"]), "pool": pool,
            "attention": sorted(path.name for path in attention.glob("*.json")) if attention.is_dir() else [],
            "session_id": opened.store.session_id,
        }))
    finally:
        opened.store.close()
