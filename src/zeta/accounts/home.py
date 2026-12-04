"""Runtime-scoped account homes; a borrowed home cannot retire its owner."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import weakref
from collections.abc import AsyncIterator, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from ..runtime.cleanup import CloseOnce
from .registry import AccountError, AccountId

if TYPE_CHECKING:
    from ..providers.google import GoogleCredentialDriver
    from .store import AccountCredentials, AccountStore

logger = logging.getLogger(__name__)


def _report_close_failure(error: BaseException) -> None:
    logger.error("account homes close failed", exc_info=(type(error), error, error.__traceback__))


def home_identity(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    return info.st_dev, info.st_ino


class _RefreshTasks:
    """Own refresh + durable publish per (store, loop, account) for one root; drain by receipt.

    A task never crosses loops, waiters only observe it, and only the root's
    final close (after freeze) joins it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frozen = False
        self._pending: set[Future[None]] = set()
        self._slots: dict[
            tuple[AccountStore, asyncio.AbstractEventLoop, AccountId],
            asyncio.Future[asyncio.Task[str] | None],
        ] = {}

    @asynccontextmanager
    async def reserve(
        self, store: AccountStore, account: AccountId
    ) -> AsyncIterator[asyncio.Task[str] | None]:
        """Yield the admitted task, or let this waiter prepare it cancellably."""
        loop = asyncio.get_running_loop()
        key = (store, loop, account)
        while True:
            with self._lock:
                slot = self._slots.get(key)
                if slot is None:
                    slot = self._slots[key] = loop.create_future()
                    break
            if (task := await asyncio.shield(slot)) is not None:
                yield task
                return
        try:
            yield None
        finally:
            if not slot.done():
                with self._lock:
                    del self._slots[key]
                slot.set_result(None)  # Nothing was admitted; another waiter can prepare.

    def start(
        self, store: AccountStore, account: AccountId, operation: Coroutine[None, None, str]
    ) -> asyncio.Task[str]:
        loop = asyncio.get_running_loop()
        key = (store, loop, account)
        receipt: Future[None] = Future()
        with self._lock:
            if self._frozen:
                operation.close()
                raise AccountError("account home is closing")
            slot = self._slots[key]
            self._pending.add(receipt)
        try:
            # The existing refresh hands off locks and the transport borrow eagerly.
            task = asyncio.Task(operation, loop=loop, eager_start=True)
        except BaseException:
            self._settle(receipt)
            raise
        slot.set_result(task)

        def done(finished: asyncio.Task[str]) -> None:
            if not finished.cancelled() and (error := finished.exception()) is not None:
                # The one log for this refresh; waiters only re-raise it to their callers.
                if account.provider == "google":
                    logger.info("Google credential refresh failed: %s", type(error).__name__)
                else:
                    logger.info("%s credential refresh failed: %r", account, error)
            with self._lock:
                del self._slots[key]
            self._settle(receipt)

        task.add_done_callback(done)
        return task

    @staticmethod
    async def observe(task: asyncio.Task[str], *, join: bool) -> str:
        """Wait without cancelling the owned refresh; ``join`` holds a cancelled
        waiter until the refresh ends because it runs on that waiter's client."""
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            while join and not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError:
                    continue
            raise
        return task.result()

    def _settle(self, receipt: Future[None]) -> None:
        with self._lock:
            self._pending.remove(receipt)
        receipt.set_result(None)

    def freeze(self) -> tuple[Future[None], ...]:
        with self._lock:
            self._frozen = True
            return tuple(self._pending)


class AccountHome:
    """Borrow credential access for one verified home, without shutdown authority."""

    def __init__(self, store: AccountStore) -> None:
        self.store = store

    def credentials(self, provider: str, account: AccountId | None) -> AccountCredentials:
        from ..codex import CodexCredentialDriver
        from ..providers.anthropic import AnthropicCredentialDriver
        from ..providers.google_unavailable import GoogleIntegrationUnavailable
        from .store import AccountCredentials

        if provider == "google":
            driver = self.store._google_driver
            if driver is None:
                raise GoogleIntegrationUnavailable
            if account is not None and account.provider != provider:
                raise ValueError("account provider does not match")
            return AccountCredentials(self.store, account or self.store.resolve_account(provider), driver)
        canonical = "anthropic" if provider == "claude" else provider
        if canonical not in {"anthropic", "codex"}:
            raise ValueError("provider has no named account credentials")
        if account is not None and account.provider != canonical:
            raise ValueError("account provider does not match")
        selected = account or self.store.resolve_account(canonical)
        driver = AnthropicCredentialDriver() if canonical == "anthropic" else CodexCredentialDriver()
        return AccountCredentials(self.store, selected, driver)


class AccountHomes:
    """Own physical home bindings for one serve or TUI root."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._homes: dict[tuple[int, int], AccountHome] = {}
        self._pins: list[weakref.finalize] = []
        self._refreshes = _RefreshTasks()
        self._drain: tuple[Future[None], ...] | None = None
        self._close_task: CloseOnce | None = None

    def open(
        self, home: str | Path, *, _google_driver: GoogleCredentialDriver | None = None
    ) -> AccountHome:
        """Bind off-loop using the store's checked directory open, not a leaf resolve."""
        from .store import AccountStore

        with self._lock:
            if self._drain is not None:
                raise AccountError("account home is closing")
        path = Path(home).expanduser().absolute()
        candidate = AccountStore(path.parent.resolve() / path.name, refreshes=self._refreshes)
        with candidate._home() as fd:
            identity = home_identity(fd)
            with self._lock:
                if self._drain is not None:
                    raise AccountError("account home is closing")
                existing = self._homes.get(identity)
                if existing is not None:
                    return existing
                if _google_driver is not None:
                    _google_driver.bind(candidate)
                    candidate._google_driver = _google_driver
                candidate._expected_identity = identity
                # Prevent a deleted inode from being reused while it is an owner key.
                self._pins.append(weakref.finalize(candidate, os.close, os.dup(fd)))
                bound = self._homes[identity] = AccountHome(candidate)
                return bound

    def freeze(self) -> None:
        with self._lock:
            if self._drain is None:
                self._drain = self._refreshes.freeze()

    async def close(self) -> None:
        """Freeze and join once, on the authoritative root's event loop."""
        self.freeze()
        if self._close_task is None:
            self._close_task = CloseOnce(self._close(), _report_close_failure)
        await self._close_task.wait(finish_before_cancel=False)

    async def _close(self) -> None:
        assert self._drain is not None
        await asyncio.gather(*(asyncio.wrap_future(receipt) for receipt in self._drain))
        for home in self._homes.values():
            if home.store._google_driver is not None:
                await home.store._google_driver.close()
        for pin in self._pins:
            pin()
        self._pins.clear()
        self._homes.clear()
