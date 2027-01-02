"""The wire side of serve login: one connection's view of the host ``LoginBroker``.

The broker owns every attempt (``accounts.remote_login``). A connection remembers
the last attempt it started per provider, so the legacy provider-keyed methods
keep their shape; a remote attempt is addressed by its ``login_id`` from any
controller connection and outlives the connection that started it.
"""

from __future__ import annotations

import asyncio
import math

from ..accounts import (
    AccountError,
    AccountExistsError,
    AccountId,
    AccountLockBusyError,
    AccountRegistryBrokenError,
    AccountRegistryMissingError,
)
from ..accounts.remote_login import LoginAttempt, LoginBroker, failure
from ..core.login_flow import MAX_CALLBACK_URL_LENGTH, Rejected, SubmitOutcome
from ..models.catalog import ENDPOINT_SLUG
from ..providers.factory import credential_store
from ..storage_format import StorageFormatError
from .protocol import (
    ErrorDescriptor,
    ProtocolError,
    closed_error,
    invalid_resource_params,
)

_SUBSCRIPTION_PROVIDERS = ("claude", "codex")
# a login id is secrets.token_urlsafe(18): 24 characters
_MAX_LOGIN_ID = 64


def _login_provider(provider: str) -> str:
    return "anthropic" if provider == "claude" else provider


def _in_progress() -> ProtocolError:
    return ProtocolError(ErrorDescriptor.LOGIN_IN_PROGRESS, "login is already pending")


class Logins:
    """One connection's logins. The request loop alone changes ``attempts``."""

    def __init__(self, broker: LoginBroker) -> None:
        self.broker = broker
        self.home = broker.home
        self.attempts: dict[str, LoginAttempt] = {}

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

    def _provider(self, params: dict, *, openai_allowed: bool) -> str:
        provider = params.get("provider")
        if provider not in _SUBSCRIPTION_PROVIDERS and not (openai_allowed and provider == "openai"):
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "unsupported login provider")
        return provider

    def _open(self) -> None:
        if self.broker.closed:
            raise ProtocolError(ErrorDescriptor.OPERATION_BUSY, "server is closing")

    async def login_start(
        self, params: dict, *, named_accounts: bool = False, new_account: bool = False,
    ) -> dict:
        try:
            provider = self._provider(params, openai_allowed=named_accounts)
        except ProtocolError:
            if named_accounts:
                raise invalid_resource_params() from None
            raise
        account, profile = "default", None
        if new_account:
            account = await self._require_new_account(provider, params.get("account"))
            if provider == "openai" and "profile" in params:
                profile = params["profile"]
                if type(profile) is not str or not ENDPOINT_SLUG.fullmatch(profile):
                    raise invalid_resource_params()
        elif provider == "openai":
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
            account = await self._resolve_account(provider, params["account"])
        self._open()
        try:
            attempt = await self.broker.start(
                _login_provider(provider), account, profile=profile, owner=self,
                new_account=new_account,
            )
        except AccountLockBusyError:
            if named_accounts:
                raise _in_progress() from None
            return failure("login_failed", "Could not complete sign-in. Please try again.")
        except AccountExistsError:
            raise invalid_resource_params(reason="account_exists") from None
        except (AccountRegistryBrokenError, AccountRegistryMissingError) as exc:
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from exc
        self.attempts[provider] = attempt
        if attempt.pending:
            return {"state": "pending", "authorization_url": attempt.authorize_url}
        return attempt.status()

    async def login_start_remote(self, params: dict, *, new_account: bool = False) -> dict:
        """``{account, remote: true}``: a host login finished from another device by ``login_id``."""
        if new_account:
            provider = params.get("provider")
            if provider not in _SUBSCRIPTION_PROVIDERS:
                raise invalid_resource_params()
            canonical = _login_provider(provider)
            account = await self._require_new_account(provider, params.get("account"))
        else:
            reference = params["account"]
            if not isinstance(reference, str) or ":" not in reference:
                raise invalid_resource_params()
            canonical = reference.split(":", 1)[0]
            provider = "claude" if canonical == "anthropic" else canonical
            if provider not in _SUBSCRIPTION_PROVIDERS or params.get("provider", provider) != provider:
                raise invalid_resource_params()
            account = await self._resolve_account(provider, reference)
        self._open()
        try:
            attempt = await self.broker.start(
                canonical, account, remote=True, owner=self, new_account=new_account,
            )
        except AccountLockBusyError:
            raise _in_progress() from None
        except AccountExistsError:
            raise invalid_resource_params(reason="account_exists") from None
        except (AccountRegistryBrokenError, AccountRegistryMissingError) as exc:
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from exc
        if not attempt.pending:
            return attempt.status()
        reply = {
            "login_id": attempt.login_id, "authorize_url": attempt.authorize_url,
            "expires_at": math.floor(attempt.expires_at),
        }
        return reply | ({"user_code": attempt.user_code} if attempt.user_code else {})

    async def login_complete(self, params: dict) -> dict:
        """Hand a pasted redirect URL to a pending login: this connection's by provider, or any by id.

        Never formats the URL into text: every refusal is a fixed error.
        """
        attempt = self._completion_attempt(params)
        url = params["callback_url"]
        if not isinstance(url, str) or len(url) > MAX_CALLBACK_URL_LENGTH:
            raise invalid_resource_params()
        outcome = self.broker.complete(attempt, url)
        if isinstance(outcome, Rejected):
            raise invalid_resource_params(reason=outcome.value)
        if outcome is SubmitOutcome.NOT_OPEN:
            raise ProtocolError(ErrorDescriptor.LOGIN_NOT_PENDING, "no pending login for this provider")
        if outcome is SubmitOutcome.ALREADY_SUBMITTED:
            raise ProtocolError(
                ErrorDescriptor.LOGIN_CALLBACK_ALREADY_SUBMITTED,
                "a callback was already accepted for this login",
            )
        # ACCEPTED and DECLINED both reached the login; login_status reports how it ends.
        return {"state": "pending"}

    def _completion_attempt(self, params: dict) -> LoginAttempt | None:
        if "login_id" in params:
            return self.broker.attempt(self._login_id(params))
        provider = params["provider"]
        if provider not in _SUBSCRIPTION_PROVIDERS:
            raise invalid_resource_params()
        return self.attempts.get(provider)

    @staticmethod
    def _login_id(params: dict) -> str:
        login_id = params["login_id"]
        if not isinstance(login_id, str) or not 0 < len(login_id) <= _MAX_LOGIN_ID:
            raise invalid_resource_params()
        return login_id

    def _attempt(self, params: dict, *, openai_allowed: bool, remote: bool) -> LoginAttempt | None:
        if remote and "login_id" in params and "provider" not in params:
            return self.broker.attempt(self._login_id(params))
        return self.attempts.get(self._provider(params, openai_allowed=openai_allowed))

    async def login_status(self, params: dict, *, openai_allowed: bool = False, remote: bool = False) -> dict:
        attempt = self._attempt(params, openai_allowed=openai_allowed, remote=remote)
        return {"state": "idle"} if attempt is None else attempt.status()

    async def login_cancel(self, params: dict, *, openai_allowed: bool = False, remote: bool = False) -> dict:
        attempt = self._attempt(params, openai_allowed=openai_allowed, remote=remote)
        return {"state": "idle"} if attempt is None else await self.broker.cancel(attempt)

    async def _require_new_account(self, provider: str, raw_account: object) -> str:
        if type(raw_account) is not str or not ENDPOINT_SLUG.fullmatch(raw_account):
            raise invalid_resource_params()
        canonical = _login_provider(provider)
        try:
            existing = await asyncio.to_thread(self.broker.registered_account, canonical, raw_account)
        except (
            AccountRegistryBrokenError, AccountRegistryMissingError, OSError,
            RecursionError, StorageFormatError, ValueError,
        ) as exc:
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from exc
        if existing is not None:
            raise invalid_resource_params(reason="account_exists")
        return raw_account

    async def _resolve_account(self, provider: str, reference: object) -> str:
        canonical = _login_provider(provider)
        if not isinstance(reference, str) or not 1 <= len(reference) <= 80:
            raise invalid_resource_params()
        if ":" in reference:
            prefix, reference = reference.split(":", 1)
            if prefix != canonical:
                raise invalid_resource_params()
        try:
            return await asyncio.to_thread(self.broker.resolve_account, canonical, reference)
        except (
            AccountRegistryBrokenError, AccountRegistryMissingError, OSError,
            RecursionError, StorageFormatError,
        ) as exc:
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from exc
        except (ValueError, AccountError) as exc:
            raise invalid_resource_params() from exc

    async def close(self) -> None:
        self.attempts.clear()
        await self.broker.close_owner(self)
