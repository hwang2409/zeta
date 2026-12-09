"""Runtime-scoped account homes; a borrowed home cannot retire its owner."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..runtime.cleanup import CloseOnce
from .registry import AccountError, AccountId

if TYPE_CHECKING:
    from ..providers.google import GoogleCredentialDriver
    from .store import AccountCredentials, AccountStore, ExistingCredentialAttempt
    from .usage import UsageRefresher

logger = logging.getLogger(__name__)


def _report_close_failure(error: BaseException) -> None:
    logger.error("account homes close failed", exc_info=(type(error), error, error.__traceback__))


def home_identity(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    return info.st_dev, info.st_ino


_Phase = Literal["admitted", "network", "saving", "published", "failed", "deadline_unknown"]


@dataclass(frozen=True, slots=True)
class RefreshAttemptSnapshot:
    attempt_id: int
    phase: _Phase
    attempt_started: float
    deadline: float


@dataclass(frozen=True, slots=True, weakref_slot=True)
class RefreshStopSnapshot:
    stop_started: float
    attempts: tuple[RefreshAttemptSnapshot, ...]
    pending_count: int


@dataclass(slots=True)
class _RefreshAttempt:
    attempt_id: int
    attempt_started: float
    deadline: float
    receipt: Future[None]
    store: AccountStore
    account: AccountId
    bounded: bool
    worker: threading.Thread | None = None
    outcome: ExistingCredentialAttempt | BaseException | None = None
    phase: _Phase = "admitted"
    settled: bool = False

    def snapshot(self) -> RefreshAttemptSnapshot:
        return RefreshAttemptSnapshot(self.attempt_id, self.phase, self.attempt_started, self.deadline)


def keep_request_admission() -> None:
    """Ordinary roots close their own request producers independently."""


class _RefreshTasks:
    """Own refresh + durable publish per (store, loop, account) for one root; drain by receipt.

    A task never crosses loops, waiters only observe it, and only the root's
    final close joins it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_started: float | None = None
        self._pending: dict[int, _RefreshAttempt] = {}
        self._stopping: tuple[_RefreshAttempt, ...] = ()
        self._snapshots: dict[int, weakref.ReferenceType[RefreshStopSnapshot]] = {}
        self._next_id = 0
        self._quarantine: set[tuple[AccountStore, AccountId]] = set()
        self._current: ContextVar[_RefreshAttempt] = ContextVar("refresh_attempt")
        self._slots: dict[
            tuple[AccountStore, asyncio.AbstractEventLoop, AccountId],
            asyncio.Future[asyncio.Task[ExistingCredentialAttempt] | None],
        ] = {}

    @asynccontextmanager
    async def reserve(
        self, store: AccountStore, account: AccountId
    ) -> AsyncIterator[asyncio.Task[ExistingCredentialAttempt] | None]:
        """Yield the admitted task, or let this waiter prepare it cancellably."""
        loop = asyncio.get_running_loop()
        key = (store, loop, account)
        while True:
            candidate = loop.create_future()
            with self._lock:
                slot = self._slots.get(key)
                if slot is None:
                    slot = self._slots[key] = candidate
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
        self, store: AccountStore, account: AccountId,
        operation: Coroutine[None, None, ExistingCredentialAttempt], *, bounded: bool, network_timeout: float,
    ) -> asyncio.Task[ExistingCredentialAttempt]:
        loop = asyncio.get_running_loop()
        key = (store, loop, account)
        receipt: Future[None] = Future()
        with self._lock:
            closing = self._stop_started is not None
            if not closing:
                slot = self._slots[key]
                started = time.monotonic()
                self._next_id += 1
                attempt = _RefreshAttempt(
                    self._next_id, started, started + network_timeout, receipt, store, account, bounded,
                )
                self._pending[attempt.attempt_id] = attempt
        if closing:
            operation.close()
            raise AccountError("account home is closing")

        async def run() -> ExistingCredentialAttempt:
            token = self._current.set(attempt)
            try:
                return await operation
            finally:
                self._current.reset(token)

        try:
            # The existing refresh hands off locks and the transport borrow eagerly.
            task = asyncio.Task(run(), loop=loop, eager_start=True)
        except BaseException:
            self._settle(attempt)
            raise
        slot.set_result(task)

        def done(finished: asyncio.Task[ExistingCredentialAttempt]) -> None:
            if not finished.cancelled() and (error := finished.exception()) is not None:
                # The one log for this refresh; waiters only re-raise it to their callers.
                if bounded:
                    logger.info("Codex credential refresh failed")
                elif account.provider == "google":
                    logger.info("Google credential refresh failed: %s", type(error).__name__)
                else:
                    logger.info("%s credential refresh failed: %r", account, error)
            with self._lock:
                del self._slots[key]
            self._settle(attempt, success=not finished.cancelled() and finished.exception() is None)

        task.add_done_callback(done)
        return task

    @staticmethod
    async def observe(task: asyncio.Task[ExistingCredentialAttempt], *, join: bool) -> ExistingCredentialAttempt:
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

    def begin_network(self) -> float:
        attempt = self._current.get()
        with self._lock:
            attempt.phase = "network"
            return attempt.deadline - time.monotonic()

    def requires_login(self, store: AccountStore, account: AccountId) -> bool:
        with self._lock:
            return (store, account) in self._quarantine

    def login_published(self, store: AccountStore, account: AccountId) -> None:
        with self._lock:
            self._quarantine.discard((store, account))

    def _unknown_locked(self, attempt: _RefreshAttempt) -> None:
        attempt.phase = "deadline_unknown"
        self._quarantine.add((attempt.store, attempt.account))

    async def publish(
        self, write: Callable[[], ExistingCredentialAttempt], take_guard: Callable[[], Callable[[], None]],
    ) -> ExistingCredentialAttempt:
        attempt = self._current.get()
        release_guard = take_guard()

        def commit() -> None:
            try:
                try:
                    outcome = write()
                finally:
                    release_guard()
            except BaseException as exc:  # noqa: BLE001 - the owner consumes every worker outcome
                outcome = exc
            self._record_publication(attempt, outcome)

        try:
            worker = threading.Thread(target=commit, name="credential-publication", daemon=True)
            with self._lock:
                attempt.worker = worker
                attempt.phase = "saving"
            worker.start()
        except BaseException as exc:
            try:
                release_guard()
            finally:
                self._record_publication(attempt, exc)
            raise

        while True:
            with self._lock:
                remaining = attempt.deadline - time.monotonic()
                if attempt.phase == "saving" and attempt.bounded and remaining <= 0:
                    self._unknown_locked(attempt)
                phase, outcome = attempt.phase, attempt.outcome
            if phase == "deadline_unknown":
                raise AccountError("Codex token save result unknown; re-login required")
            if isinstance(outcome, BaseException):
                raise outcome
            if outcome is not None:
                return outcome
            await asyncio.sleep(min(0.02, max(0.0, remaining)) if attempt.bounded else 0.02)

    def _record_publication(
        self, attempt: _RefreshAttempt, outcome: ExistingCredentialAttempt | BaseException,
    ) -> None:
        with self._lock:
            if attempt.phase == "deadline_unknown":
                return
            if attempt.bounded and time.monotonic() >= attempt.deadline:
                self._unknown_locked(attempt)
                return
            if isinstance(outcome, BaseException):
                attempt.phase = "failed"
                if attempt.bounded:
                    self._quarantine.add((attempt.store, attempt.account))
            else:
                attempt.phase = "published"
            attempt.outcome = outcome

    def _settle(self, attempt: _RefreshAttempt, *, success: bool = False) -> None:
        with self._lock:
            del self._pending[attempt.attempt_id]
            attempt.settled = True
            if attempt.phase not in {"published", "deadline_unknown"}:
                attempt.phase = "published" if success else "failed"
        attempt.receipt.set_result(None)

    @property
    def stopping(self) -> bool:
        with self._lock:
            return self._stop_started is not None

    def _snapshot_locked(self) -> RefreshStopSnapshot:
        assert self._stop_started is not None
        snapshot = RefreshStopSnapshot(
            self._stop_started, tuple(attempt.snapshot() for attempt in self._stopping),
            sum(not attempt.settled for attempt in self._stopping),
        )
        self._snapshots = {key: ref for key, ref in self._snapshots.items() if ref() is not None}
        self._snapshots[id(snapshot)] = weakref.ref(snapshot)
        return snapshot

    def begin_stop(self, close_request_admission: Callable[[], None]) -> RefreshStopSnapshot:
        with self._lock:
            if self._stop_started is None:
                self._stop_started = time.monotonic()
                close_request_admission()
                self._stopping = tuple(self._pending.values())
            return self._snapshot_locked()

    def _validate_locked(self, snapshot: RefreshStopSnapshot) -> None:
        ref = self._snapshots.get(id(snapshot))
        if ref is None or ref() is not snapshot:
            raise ValueError("refresh stop snapshot belongs to another owner")

    def publication_state(self, snapshot: RefreshStopSnapshot) -> RefreshStopSnapshot:
        with self._lock:
            self._validate_locked(snapshot)
            return self._snapshot_locked()

    def receipts(self, snapshot: RefreshStopSnapshot) -> tuple[Future[None], ...]:
        with self._lock:
            self._validate_locked(snapshot)
            return tuple(attempt.receipt for attempt in self._stopping if not attempt.settled)

    async def close_until(self, snapshot: RefreshStopSnapshot, deadline: float) -> RefreshStopSnapshot:
        receipts = self.receipts(snapshot)
        remaining = deadline - time.monotonic()
        if receipts and remaining > 0:
            await asyncio.wait(tuple(asyncio.wrap_future(receipt) for receipt in receipts), timeout=remaining)
        return self.publication_state(snapshot)


class AccountHome:
    """Borrow credential access for one verified home, without shutdown authority."""

    def __init__(self, store: AccountStore, usage: UsageRefresher | None = None) -> None:
        self.store = store
        self._usage = usage

    def start_usage_refresh(self) -> None:
        """Start the owning root's periodic usage refresh; a standalone home has none."""
        if self._usage is not None:
            self._usage.start()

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
        self._close_task: CloseOnce | None = None

    def open(
        self, home: str | Path, *, _google_driver: GoogleCredentialDriver | None = None
    ) -> AccountHome:
        """Bind off-loop using the store's checked directory open, not a leaf resolve."""
        from .store import AccountStore
        from .usage import UsageRefresher

        with self._lock:
            if self._refreshes.stopping:
                raise AccountError("account home is closing")
        path = Path(home).expanduser().absolute()
        candidate = AccountStore(path.parent.resolve() / path.name, refreshes=self._refreshes)
        with candidate._home() as fd:
            identity = home_identity(fd)
            with self._lock:
                if self._refreshes.stopping:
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
                bound = self._homes[identity] = AccountHome(candidate, UsageRefresher(candidate))
                return bound

    def begin_stop(self, *, close_request_admission: Callable[[], None]) -> RefreshStopSnapshot:
        with self._lock:
            homes = tuple(self._homes.values())
        for home in homes:  # cancel usage first, so it does not fail on closed admission
            if home._usage is not None:
                home._usage.stop()
        return self._refreshes.begin_stop(close_request_admission)

    def refresh_publication_state(self, snapshot: RefreshStopSnapshot) -> RefreshStopSnapshot:
        return self._refreshes.publication_state(snapshot)

    async def close_until(self, snapshot: RefreshStopSnapshot, deadline: float) -> RefreshStopSnapshot:
        return await self._refreshes.close_until(snapshot, deadline)

    async def close(self) -> None:
        """Close admission and join once, on the authoritative root's event loop."""
        snapshot = self.begin_stop(close_request_admission=keep_request_admission)
        if self._close_task is None:
            self._close_task = CloseOnce(self._close(snapshot), _report_close_failure)
        await self._close_task.wait(finish_before_cancel=False)

    async def _close(self, snapshot: RefreshStopSnapshot) -> None:
        for home in tuple(self._homes.values()):
            if home._usage is not None:
                home._usage.stop()  # a home bound during begin_stop missed its stop
                await home._usage.join()
        await asyncio.gather(*(asyncio.wrap_future(receipt) for receipt in self._refreshes.receipts(snapshot)))
        for home in self._homes.values():
            if home.store._google_driver is not None:
                await home.store._google_driver.close()
        for pin in self._pins:
            pin()
        self._pins.clear()
        self._homes.clear()
