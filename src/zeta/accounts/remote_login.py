"""The host-owned login broker: provider logins keyed by a login id, one broker per process.

Serve and the TUI start every interactive subscription login here. An attempt is
started only by an explicit request, lives at most ``LOGIN_TTL_SECONDS``, takes
one callback (single use), and runs ``core.login_flow.run_login``, whose shared
publication step saves the credentials and clears the account's pool ``login`` flag.

```
start(provider, account) --> provider pending here? ----- yes, committing --> AccountLockBusyError
                                  | no / cancelled first
                                  v
                       provider_login_lock (cross-process) -- held by a CLI login --> AccountLockBusyError
                                  |
                 run_login: listener + CallbackSlot (or a device code) --> publish --> pool clear
complete(login_id, callback_url) --'  (the same slot; the first valid callback wins)
```

Logins serialize per provider (the redirect ports are fixed). A new start for a
provider cancels only this broker's own pending attempt for it; a login another
process holds stays and the start fails busy. No callback URL, code, user code,
or token is logged or put in an error: results carry fixed messages only.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import httpx

from ..core.login_flow import (
    CallbackSlot,
    LoginError,
    LoginPortInUseError,
    LoginPublicationError,
    Rejected,
    SubmitOutcome,
    _wait_bounded_work,
    run_login,
)
from ..core.session import account_home
from ..providers.login import build_login_provider, pkce_values
from ..storage_format import StorageFormatError
from .login import oauth_named_account, same_identity_warning
from .registry import (
    AccountError,
    AccountExistsError,
    AccountId,
    AccountRegistryBrokenError,
    AccountRegistryMissingError,
)
from .store import AccountCredentialLockTimeoutError, AccountLockBusyError, AccountStore

LOGIN_TTL_SECONDS = 600.0
LOGIN_PUBLICATION_TIMEOUT_SECONDS = 60.0
# finished attempts stay readable (status, already-submitted) until their TTL, at most this many
MAX_FINISHED_ATTEMPTS = 16

PublicationOwner = Callable[[Callable[[], Awaitable[object]]], Awaitable[object]]


def failure(code: str, message: str) -> dict:
    return {"state": "failed", "error": {"code": code, "message": message}}


def _failure_for(exc: BaseException, provider: str) -> dict:
    """The wire result for a failed login: fixed text, or a cause zeta wrote itself."""
    if isinstance(exc, TimeoutError):
        return failure("login_timeout", "Sign-in timed out. Log in again to retry.")
    if isinstance(exc, AccountCredentialLockTimeoutError):
        return failure(
            "login_lock_timeout",
            "Sign-in could not save credentials because the account is busy. Please try again.",
        )
    if isinstance(exc, LoginPublicationError | AccountRegistryBrokenError | AccountRegistryMissingError):
        return failure(
            "login_save_failed",
            "Could not save credentials. Check account storage and try again."
            if provider == "openai" else str(exc),
        )
    if isinstance(exc, LoginPortInUseError):
        label = exc.provider.capitalize()
        return failure(
            "login_port_in_use",
            f"{label} login cannot start because port {exc.port} is already in use. "
            f"Close any other {label} login and retry.",
        )
    if isinstance(exc, LoginError):
        return failure(
            "login_callback_error",
            "Sign-in was rejected or the browser callback was invalid. Please try again.",
        )
    # Provider responses can contain tokens or callback codes. Do not
    # forward exception text to the wire or transcript.
    return failure("login_failed", "Could not complete sign-in. Please try again.")


class _Operation:
    """pending -> committing (publication may start) | cancelled -> the result state."""

    def __init__(self) -> None:
        self.phase = "pending"

    @property
    def committed(self) -> bool:
        return self.phase == "committing"

    def commit(self) -> bool:
        if self.phase != "pending":
            return False
        self.phase = "committing"
        return True

    def cancel(self, task: asyncio.Task[dict]) -> None:
        if self.phase == "pending":
            self.phase = "cancelled"
            task.cancel()


@dataclass(eq=False)
class LoginAttempt:
    """One provider login. ``login_id`` is its only handle; it grants nothing without a valid callback."""

    login_id: str = field(repr=False)
    provider: str
    account: str
    remote: bool
    owner: object | None
    expires_at: float
    slot: CallbackSlot = field(default_factory=CallbackSlot, repr=False)
    operation: _Operation = field(default_factory=_Operation, repr=False)
    task: asyncio.Task[dict] | None = field(default=None, repr=False)
    authorize_url: str | None = field(default=None, repr=False)
    user_code: str | None = field(default=None, repr=False)
    # the cause of a failed result, for a host view only (never on the wire)
    error: BaseException | None = field(default=None, repr=False)

    @property
    def pending(self) -> bool:
        return self.task is not None and not self.task.done()

    def status(self) -> dict:
        task = self.task
        if task is None or not task.done():
            return {"state": "pending"}
        if task.cancelled():
            return {"state": "cancelled"}
        return task.result()


class LoginBroker:
    """All interactive subscription logins of one process; event-loop thread only."""

    def __init__(
        self, home: Path, *, timeout: float = LOGIN_TTL_SECONDS,
        publication_owner: PublicationOwner | None = None,
    ) -> None:
        self.home = home
        self.timeout = timeout
        self._publication_owner = publication_owner
        self._attempts: dict[str, LoginAttempt] = {}
        self._starts: dict[str, asyncio.Lock] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def resolve_account(self, provider: str, reference: str) -> str:
        """An existing account's name for ``reference`` (name or label). Off the event loop."""
        store = AccountStore(account_home(self.home))
        return store.resolve_reference(provider, reference, refuse_orphans=True).name

    def registered_account(self, provider: str, reference: str) -> AccountId | None:
        """Return the registered account for ``reference`` (name or label), or None. Off the event loop."""
        store = AccountStore(account_home(self.home))
        return store.registered_reference(AccountId(provider, reference))

    def attempt(self, login_id: str) -> LoginAttempt | None:
        self._prune()
        return self._attempts.get(login_id)

    async def start(
        self, provider: str, account: str = "default", *, remote: bool = False,
        profile: str | None = None, owner: object | None = None, new_account: bool = False,
    ) -> LoginAttempt:
        """Start a login and return once it has an authorize URL or has already ended.

        ``provider`` is ``anthropic``, ``codex``, or ``openai`` (always a named, new or
        replaced account). ``new_account`` registers ``account`` under the provider lock.
        Raises ``AccountLockBusyError`` when another process holds the provider's login,
        or this broker's attempt for it is already publishing.
        """
        lock = self._starts.setdefault(provider, asyncio.Lock())
        async with lock:
            if self._closed:
                raise AccountLockBusyError("logins are closing")
            for held in [item for item in self._attempts.values() if item.provider == provider and item.pending]:
                # a delivered callback means the user finished; its exchange must not be cancelled
                if held.operation.committed or held.slot.settled:
                    raise AccountLockBusyError("a login for this provider is already in progress")
                await self._stop(held)
            if self._closed:
                raise AccountLockBusyError("logins are closing")
            attempt = LoginAttempt(
                secrets.token_urlsafe(18), provider, account, remote, owner, time.time() + self.timeout,
            )
            url: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            attempt.task = asyncio.create_task(self._run(attempt, url, profile, new_account))
            self._attempts[attempt.login_id] = attempt
            await asyncio.wait((url, attempt.task), return_when=asyncio.FIRST_COMPLETED)
            if not attempt.task.done() or attempt.task.cancelled():
                attempt.authorize_url = url.result() if url.done() else None
                return attempt
            error = attempt.task.exception()
            if error is not None:
                # the attempt never got going: nothing to read back or complete
                del self._attempts[attempt.login_id]
                if isinstance(error, AccountLockBusyError):
                    raise AccountLockBusyError("a login for this provider is already in progress")
                raise error
            return attempt

    async def login_here(
        self, provider: str, label: str, open_url: Callable[[str], Awaitable[None]],
    ) -> AccountId:
        """Log ``label`` in on this host: re-login an existing account or register a new one.

        Returns the account logged in (``label`` may name it by label). Raises the
        login's cause on failure, so a host view can name it.
        """
        try:
            account, new = await asyncio.to_thread(self.resolve_account, provider, label), False
        except (AccountRegistryBrokenError, AccountRegistryMissingError):
            raise
        except (AccountError, ValueError):
            account, new = label, True
        attempt = await self.start(provider, account, owner=self, new_account=new)
        try:
            if attempt.pending:
                await open_url(attempt.authorize_url)
            await asyncio.wait({attempt.task})
        except BaseException:
            await self.cancel(attempt)
            raise
        if attempt.error is not None:
            raise attempt.error
        if attempt.status()["state"] != "succeeded":
            raise LoginError("login did not finish")
        return AccountId(provider, account)

    @staticmethod
    def complete(attempt: LoginAttempt | None, callback_url: str) -> SubmitOutcome | Rejected:
        """Offer a redirect URL to one attempt; never formats the URL into text."""
        if attempt is None or not attempt.pending:
            return SubmitOutcome.NOT_OPEN
        return attempt.slot.offer(callback_url)

    async def cancel(self, attempt: LoginAttempt) -> dict:
        await self._stop(attempt)
        return attempt.status()

    @staticmethod
    async def _stop(attempt: LoginAttempt) -> None:
        task = attempt.task
        if task is not None and not task.done():
            attempt.operation.cancel(task)
            await asyncio.gather(task, return_exceptions=True)

    async def close_owner(self, owner: object) -> None:
        """A client went away: cancel the non-remote attempts it started (remote ones outlive it)."""
        for attempt in [item for item in self._attempts.values() if item.owner is owner]:
            attempt.owner = None
            if not attempt.remote:
                await self._stop(attempt)

    async def close(self) -> None:
        self._closed = True
        for attempt in list(self._attempts.values()):
            await self._stop(attempt)
        self._attempts.clear()

    def _prune(self) -> None:
        now = time.time()
        finished = [item for item in self._attempts.values() if not item.pending]
        for index, item in enumerate(finished):
            if item.expires_at <= now or index < len(finished) - MAX_FINISHED_ATTEMPTS:
                del self._attempts[item.login_id]

    async def _run(
        self, attempt: LoginAttempt, url: asyncio.Future[str], profile: str | None, new_account: bool,
    ) -> dict:
        provider, operation = attempt.provider, attempt.operation
        cancelled = False
        result: dict | None = None
        # a named or OpenAI login holds the provider lock inside oauth_named_account
        named = new_account or provider == "openai"
        lock = None if named else AccountStore(account_home(self.home)).provider_login_lock(provider)
        locked = False
        try:
            if lock is not None:
                acquisition = asyncio.create_task(asyncio.to_thread(lock.__enter__))
                cancelled = await _wait_bounded_work(acquisition)
                locked = acquisition.exception() is None
                if cancelled:
                    raise asyncio.CancelledError
            result = await self._attempt(attempt, url, profile, named, new_account)
        except asyncio.CancelledError:
            cancelled = True
        except (AccountExistsError, AccountRegistryBrokenError, AccountRegistryMissingError):
            if new_account:
                raise
            result = failure("login_failed", "Could not complete sign-in. Please try again.")
        except AccountLockBusyError as exc:
            if not locked:
                raise
            attempt.error = exc
            result = failure("login_failed", "Could not complete sign-in. Please try again.")
        except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
            attempt.error = exc
            result = failure("login_failed", "Could not complete sign-in. Please try again.")
        if locked and lock is not None:
            release = asyncio.create_task(asyncio.to_thread(lock.__exit__, None, None, None))
            cancelled = await _wait_bounded_work(release) or cancelled
        if cancelled and not operation.committed:
            operation.phase = "cancelled"
            raise asyncio.CancelledError
        assert result is not None
        operation.phase = result["state"]
        return result

    def _prepare(self, provider: str, account: str):
        # Refuse before the browser opens; the publish step checks again under lock.
        AccountStore(account_home(self.home)).refuse_orphaning_registration(AccountId(provider, account))
        return build_login_provider(provider, self.home, account)

    async def _attempt(
        self, attempt: LoginAttempt, url: asyncio.Future[str], profile: str | None,
        named: bool, new_account: bool = False,
    ) -> dict:
        provider = attempt.provider

        def user_code(code: str) -> None:
            attempt.user_code = code

        try:
            interactive = partial(
                run_login,
                # The outer deadline covers the exchange as well as the callback.
                timeout_seconds=self.timeout + 1,
                publication_timeout_seconds=LOGIN_PUBLICATION_TIMEOUT_SECONDS,
                on_publication_commit=attempt.operation.commit,
                publication_owner=self._publication_owner,
                callback=attempt.slot,
                on_user_code=user_code if attempt.remote else None,
            )
            login = None if named else await asyncio.to_thread(self._prepare, provider, attempt.account)
            async with asyncio.timeout(self.timeout):
                if login is None:
                    await oauth_named_account(
                        self.home, provider, attempt.account, profile=profile,
                        on_authorization_url=url.set_result, login=interactive,
                    )
                else:
                    await interactive(login, pkce_values, on_authorization_url=url.set_result)
        except AccountLockBusyError:
            raise
        except (AccountExistsError, AccountRegistryBrokenError, AccountRegistryMissingError) as exc:
            if new_account:
                raise
            attempt.error = exc
            return _failure_for(exc, provider)
        except (OSError, RuntimeError, ValueError, StorageFormatError, httpx.HTTPError) as exc:
            attempt.error = exc
            return _failure_for(exc, provider)
        # Advisory only, outside the login deadline: a failed check skips the warning.
        warning = await asyncio.to_thread(same_identity_warning, self.home, AccountId(provider, attempt.account))
        return {"state": "succeeded"} | ({"warning": warning} if warning else {})
