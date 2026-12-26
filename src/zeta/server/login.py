"""Connection-owned login tasks; the request loop alone changes the task map."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from ..accounts import (
    AccountCredentialLockTimeoutError,
    AccountError,
    AccountId,
    AccountLockBusyError,
    AccountRegistryBrokenError,
    AccountRegistryMissingError,
    AccountStore,
)
from ..accounts.login import oauth_named_account, same_identity_warning
from ..core.login_flow import (
    MAX_CALLBACK_URL_LENGTH,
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
from ..models.catalog import ENDPOINT_SLUG
from ..providers.factory import credential_store
from ..providers.login import build_login_provider, pkce_values
from ..storage_format import StorageFormatError
from .protocol import (
    ErrorDescriptor,
    ProtocolError,
    closed_error,
    invalid_resource_params,
)

if TYPE_CHECKING:
    from .accounts import AccountOperations

LOGIN_PUBLICATION_TIMEOUT_SECONDS = 60.0
_SUBSCRIPTION_PROVIDERS = ("claude", "codex")


def failure(code: str, message: str) -> dict:
    return {"state": "failed", "error": {"code": code, "message": message}}


class _LoginOperation:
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

    def finish(self, result: dict) -> None:
        self.phase = result["state"]


class Logins:
    """One task per provider, bounded across callback and token exchange.

    Completed results remain available until the next start. Disconnect cancels
    all tasks. Tasks own their result; no completion callbacks mutate the map.
    """

    def __init__(
        self, home: Path, *, timeout: float = 300,
        account_operations: AccountOperations,
    ) -> None:
        self.home = home
        self.timeout = timeout
        self._closed = False
        self._publication_owner = partial(account_operations.run, "login_publication", None)
        self.tasks: dict[str, asyncio.Task[dict]] = {}
        self.operations: dict[str, _LoginOperation] = {}
        self.callbacks: dict[str, CallbackSlot] = {}

    def providers(self) -> dict:
        rows = []
        for provider in _SUBSCRIPTION_PROVIDERS:
            store = credential_store(provider, home=self.home)
            try:
                present = (store.read() or store.bootstrap()) is not None
            except (OSError, RuntimeError, ValueError):
                present = False
            rows.append({"provider": provider, "credentials_present": present})
        return {"providers": rows}

    async def login_providers(self, params: dict) -> dict:
        return await asyncio.to_thread(self.providers)

    def _provider_task(
        self, params: dict, *, openai_allowed: bool,
    ) -> tuple[str, asyncio.Task[dict] | None]:
        provider = params.get("provider")
        if provider not in _SUBSCRIPTION_PROVIDERS and not (openai_allowed and provider == "openai"):
            raise ProtocolError(
                ErrorDescriptor.INVALID_PARAMS, "unsupported login provider"
            )
        return provider, self.tasks.get(provider)

    async def login_start(self, params: dict, *, named_accounts: bool = False) -> dict:
        try:
            provider, task = self._provider_task(params, openai_allowed=named_accounts)
        except ProtocolError:
            if named_accounts:
                raise invalid_resource_params() from None
            raise
        if task is not None and not task.done():
            raise ProtocolError(
                ErrorDescriptor.LOGIN_IN_PROGRESS, "login is already pending"
            )
        account, profile = "default", None
        if provider == "openai":
            raw_account = params.get("account", account)
            if (type(raw_account) is not str or not 1 <= len(raw_account) <= 32
                    or not raw_account.isascii()):
                raise invalid_resource_params()
            try:
                account = AccountId(provider, raw_account).name
            except ValueError:
                raise invalid_resource_params() from None
            if "profile" in params:
                profile = params["profile"]
                if type(profile) is not str or not ENDPOINT_SLUG.fullmatch(profile):
                    raise invalid_resource_params()
        elif named_accounts and "account" in params:
            account = await asyncio.to_thread(self._resolve_account, provider, params["account"])
        if self._closed:
            raise ProtocolError(ErrorDescriptor.OPERATION_BUSY, "server is closing")
        url = asyncio.get_running_loop().create_future()
        operation = _LoginOperation()
        slot = CallbackSlot()
        task = asyncio.create_task(self._run(
            provider, url, operation, account=account, profile=profile,
            named_accounts=named_accounts, callback=slot,
        ))
        self.tasks[provider] = task
        self.operations[provider] = operation
        self.callbacks[provider] = slot
        await asyncio.wait((url, task), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            try:
                return task.result()
            except AccountLockBusyError:
                del self.tasks[provider]
                del self.operations[provider]
                del self.callbacks[provider]
                raise ProtocolError(
                    ErrorDescriptor.LOGIN_IN_PROGRESS, "login is already pending"
                ) from None
        return {"state": "pending", "authorization_url": url.result()}

    async def login_complete(self, params: dict) -> dict:
        """Hand a pasted redirect URL to this connection's pending login.

        Never formats the URL into text: every refusal is a fixed error.
        """
        provider, url = params["provider"], params["callback_url"]
        if (
            provider not in ("claude", "codex")
            or not isinstance(url, str)
            or len(url) > MAX_CALLBACK_URL_LENGTH
        ):
            raise invalid_resource_params()
        task = self.tasks.get(provider)
        outcome = (
            SubmitOutcome.NOT_OPEN if task is None or task.done()
            else self.callbacks[provider].offer(url)
        )
        if isinstance(outcome, Rejected):
            raise invalid_resource_params(reason=outcome.value)
        if outcome is SubmitOutcome.NOT_OPEN:
            raise ProtocolError(
                ErrorDescriptor.LOGIN_NOT_PENDING, "no pending login for this provider"
            )
        if outcome is SubmitOutcome.ALREADY_SUBMITTED:
            raise ProtocolError(
                ErrorDescriptor.LOGIN_CALLBACK_ALREADY_SUBMITTED,
                "a callback was already accepted for this login",
            )
        # ACCEPTED and DECLINED both reached the login; login_status reports how it ends.
        return {"state": "pending"}

    async def login_status(self, params: dict, *, openai_allowed: bool = False) -> dict:
        _provider, task = self._provider_task(params, openai_allowed=openai_allowed)
        return self._task_status(task)

    async def login_cancel(self, params: dict, *, openai_allowed: bool = False) -> dict:
        provider, task = self._provider_task(params, openai_allowed=openai_allowed)
        if task is not None and not task.done():
            self.operations[provider].cancel(task)
            await asyncio.gather(task, return_exceptions=True)
        return self._task_status(task)

    @staticmethod
    def _task_status(task: asyncio.Task[dict] | None) -> dict:
        if task is None:
            return {"state": "idle"}
        if task.cancelled():
            return {"state": "cancelled"}
        return task.result() if task.done() else {"state": "pending"}

    def _resolve_account(self, provider: str, reference: object) -> str:
        canonical = "anthropic" if provider == "claude" else provider
        if not isinstance(reference, str) or not 1 <= len(reference) <= 80:
            raise invalid_resource_params()
        if ":" in reference:
            prefix, reference = reference.split(":", 1)
            if prefix != canonical:
                raise invalid_resource_params()
        store = AccountStore(account_home(self.home))
        try:
            return store.resolve_reference(canonical, reference, refuse_orphans=True).name
        except (
            AccountRegistryBrokenError, AccountRegistryMissingError, OSError,
            RecursionError, StorageFormatError,
        ) as exc:
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from exc
        except (ValueError, AccountError) as exc:
            raise invalid_resource_params() from exc

    def _prepare(self, login_provider: str, account: str):
        # Refuse before the browser opens; the publish step checks again under lock.
        AccountStore(account_home(self.home)).refuse_orphaning_registration(
            AccountId(login_provider, account)
        )
        return build_login_provider(login_provider, self.home, account)

    async def _attempt(
        self,
        login_provider: str,
        url: asyncio.Future[str],
        operation: _LoginOperation,
        account: str,
        profile: str | None,
        callback: CallbackSlot | None,
    ) -> dict:
        try:
            interactive = partial(
                run_login,
                # The outer deadline covers the exchange as well as the callback.
                timeout_seconds=self.timeout + 1,
                publication_timeout_seconds=LOGIN_PUBLICATION_TIMEOUT_SECONDS,
                on_publication_commit=operation.commit,
                publication_owner=self._publication_owner,
                callback=callback,
            )
            if login_provider != "openai":
                login = await asyncio.to_thread(self._prepare, login_provider, account)
            async with asyncio.timeout(self.timeout):
                if login_provider == "openai":
                    await oauth_named_account(
                        self.home, login_provider, account, profile=profile,
                        on_authorization_url=url.set_result, login=interactive,
                    )
                else:
                    await interactive(login, pkce_values, on_authorization_url=url.set_result)
        except AccountLockBusyError:
            raise
        except TimeoutError:
            return failure("login_timeout", "Sign-in timed out. Log in again to retry.")
        except AccountCredentialLockTimeoutError:
            return failure(
                "login_lock_timeout",
                "Sign-in could not save credentials because the account is busy. Please try again.",
            )
        except (
            LoginPublicationError,
            AccountRegistryBrokenError,
            AccountRegistryMissingError,
        ) as exc:
            return failure(
                "login_save_failed",
                "Could not save credentials. Check account storage and try again."
                if login_provider == "openai" else str(exc),
            )
        except LoginPortInUseError as exc:
            provider_label = exc.provider.capitalize()
            return failure(
                "login_port_in_use",
                f"{provider_label} login cannot start because port {exc.port} is already in use. "
                f"Close any other {provider_label} login and retry.",
            )
        except LoginError:
            return failure(
                "login_callback_error",
                "Sign-in was rejected or the browser callback was invalid. Please try again.",
            )
        except (OSError, RuntimeError, ValueError, httpx.HTTPError):
            # Provider responses can contain tokens or callback codes. Do not
            # forward exception text to the wire or transcript.
            return failure(
                "login_failed", "Could not complete sign-in. Please try again."
            )
        # Advisory only, outside the login deadline: a failed check skips the warning.
        warning = await asyncio.to_thread(
            same_identity_warning, self.home, AccountId(login_provider, account)
        )
        return {"state": "succeeded"} | ({"warning": warning} if warning else {})

    async def _run(
        self,
        provider: str,
        url: asyncio.Future[str],
        operation: _LoginOperation | None = None,
        *,
        account: str = "default",
        profile: str | None = None,
        named_accounts: bool = False,
        callback: CallbackSlot | None = None,
    ) -> dict:
        operation = operation or _LoginOperation()
        login_provider = "anthropic" if provider == "claude" else provider
        cancelled = False
        result: dict | None = None
        # The shared OpenAI owner holds this lock through publication and cleanup.
        lock = None if login_provider == "openai" else (
            AccountStore(account_home(self.home)).provider_login_lock(login_provider)
        )
        locked = False
        try:
            if lock is not None:
                acquisition = asyncio.create_task(asyncio.to_thread(lock.__enter__))
                cancelled = await _wait_bounded_work(acquisition)
                locked = acquisition.exception() is None
                if cancelled:
                    raise asyncio.CancelledError
            result = await self._attempt(login_provider, url, operation, account, profile, callback)
        except asyncio.CancelledError:
            cancelled = True
        except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
            if named_accounts and isinstance(exc, AccountLockBusyError):
                raise
            result = failure(
                "login_failed", "Could not complete sign-in. Please try again."
            )

        if locked and lock is not None:
            release = asyncio.create_task(
                asyncio.to_thread(lock.__exit__, None, None, None)
            )
            release_cancelled = await _wait_bounded_work(release)
            cancelled = cancelled or release_cancelled
        if cancelled and not operation.committed:
            operation.phase = "cancelled"
            raise asyncio.CancelledError
        assert result is not None
        operation.finish(result)
        return result

    async def close(self) -> None:
        self._closed = True
        for provider, task in self.tasks.items():
            if not task.done():
                self.operations[provider].cancel(task)
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)
        self.tasks.clear()
        self.operations.clear()
        self.callbacks.clear()
