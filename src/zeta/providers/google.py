"""Synthetic Google credential driver. AccountHomes owns its lifetime."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..core.login_flow import LoginProvider
from .google_unavailable import GOOGLE_LOGIN_LABEL
from .google_wire import GoogleWire, GoogleWireError

if TYPE_CHECKING:
    import httpx

    from ..accounts import AccountCredentials, AccountId, AccountStore
    from ..oauth import OAuthTokens

_STATIC_MODELS = frozenset({"gemini-4-neon-xhigh"})
_SAFETY_SECONDS = 300
type _GenerationKey = tuple[AccountId, bytes]


@dataclass(frozen=True, slots=True)
class _Downscoped:
    token: str = field(repr=False)
    expires_at: float

    def usable(self) -> bool:
        return self.expires_at > time.monotonic() + _SAFETY_SECONDS


def _generation(tokens: OAuthTokens) -> bytes:
    payload = json.dumps(tokens.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).digest()


class GoogleCredentialDriver:
    provider_label = GOOGLE_LOGIN_LABEL
    auth_error_type = http_error_type = GoogleWireError

    def __init__(self, wire: GoogleWire) -> None:
        self._wire = wire
        self._tokens: OrderedDict[_GenerationKey, _Downscoped] = OrderedDict()
        self._pending: dict[_GenerationKey, asyncio.Task[_Downscoped | None]] = {}
        self._catalogs: dict[AccountId, tuple[bytes, frozenset[str], frozenset[str]]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._store: AccountStore | None = None

    def bind(self, store: AccountStore) -> None:
        if self._store is not None:
            raise ValueError("Google credential driver already has an account home")
        self._store = store

    def _check_owner(self, credentials: AccountCredentials) -> None:
        if credentials.store is not self._store or credentials.account.provider != "google":
            raise ValueError("Google credential driver requires its own Google account")

    def login_provider(self, credentials: AccountCredentials) -> LoginProvider[OAuthTokens]:
        self._check_owner(credentials)
        return LoginProvider(
            name="google", callback_port=51121, callback_path="/oauth-callback",
            fixed_callback_host="localhost", build_authorization_url=self._wire.authorization_url,
            exchange_authorization_code=self._wire.login, credential_store=credentials,
            token_handle=lambda _tokens: None,
        )

    def bootstrap(self) -> None:
        return None

    def login_required_error(self, _message: str) -> GoogleWireError:
        return GoogleWireError("token_refresh", "login_required")

    async def refresh(self, refresh_token: str, _client: httpx.AsyncClient) -> OAuthTokens:
        return await self._wire.refresh(refresh_token)

    def auth_headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def credentials_changed(self, account: AccountId) -> None:
        # Account publication and removal can run on the credential owner's worker thread.
        if self._loop is not None and not self._closed:
            self._loop.call_soon_threadsafe(self._prune, account, None)

    def _prune(self, account: AccountId, generation: bytes | None) -> None:
        for key, cached in tuple(self._tokens.items()):
            if (account == key[0] and generation != key[1]) or not cached.usable():
                del self._tokens[key]
        if (catalog := self._catalogs.get(account)) is not None and catalog[0] != generation:
            del self._catalogs[account]

    def _check_open(self) -> None:
        loop = asyncio.get_running_loop()
        if self._closed or self._loop not in (None, loop):
            raise GoogleWireError("downscope", "canceled")
        self._loop = loop

    async def _exchange(
        self, credentials: AccountCredentials, key: _GenerationKey, snapshot: OAuthTokens
    ) -> _Downscoped | None:
        try:
            token, ttl = await self._wire.downscope(snapshot.refresh_token)
        except GoogleWireError as exc:
            if exc.kind == "login_required":
                await credentials.note_google_login_required(snapshot)
            raise
        result = _Downscoped(token, time.monotonic() + ttl)
        async with credentials.credential_snapshot() as current:
            if current is None or _generation(current) != key[1]:
                self._prune(key[0], _generation(current) if current is not None else None)
                return None
            self._check_open()
            if not result.usable():
                raise GoogleWireError("downscope", "transient")
            self._tokens[key] = result
            self._tokens.move_to_end(key)
            if len(self._tokens) > 16:
                self._tokens.popitem(last=False)
            return result

    def _settled(self, key: _GenerationKey, task: asyncio.Task[_Downscoped | None]) -> None:
        del self._pending[key]
        if not task.cancelled():
            task.exception()

    async def _downscope(self, credentials: AccountCredentials) -> tuple[_Downscoped, OAuthTokens, bytes]:
        self._check_owner(credentials)
        self._check_open()
        for _ in range(2):
            async with credentials.credential_snapshot() as snapshot:
                self._check_open()
                if snapshot is None:
                    self._prune(credentials.account, None)
                    raise GoogleWireError("downscope", "login_required")
                generation = _generation(snapshot)
                key = (credentials.account, generation)
                self._prune(*key)
                if (cached := self._tokens.get(key)) is not None:
                    self._tokens.move_to_end(key)
                    return cached, snapshot, generation
                task = self._pending.get(key)
                if task is None:
                    task = asyncio.create_task(self._exchange(credentials, key, snapshot))
                    self._pending[key] = task
                    task.add_done_callback(lambda finished, key=key: self._settled(key, finished))
            result = await asyncio.shield(task)
            if result is not None:
                async with credentials.credential_snapshot() as current:
                    self._check_open()
                    if current is not None and _generation(current) == generation and result.usable():
                        return result, snapshot, generation
        raise GoogleWireError("downscope", "transient")

    async def downscope(self, credentials: AccountCredentials) -> str:
        result, _, _ = await self._downscope(credentials)
        return result.token

    async def catalog(self, credentials: AccountCredentials) -> frozenset[str]:
        token, snapshot, generation = await self._downscope(credentials)
        assert snapshot.provider_state is not None
        project = snapshot.provider_state.project_id
        try:
            models, licenses = await self._wire.catalog(snapshot.access_token, token.token, project)
        except GoogleWireError as exc:
            if exc.kind == "login_required":
                await credentials.note_google_login_required(snapshot)
            raise
        async with credentials.credential_snapshot() as current:
            self._check_open()
            if current is None or _generation(current) != generation:
                self._prune(credentials.account, _generation(current) if current is not None else None)
                raise GoogleWireError("fetch_quota_status", "transient")
            safe_models = models & _STATIC_MODELS
            self._catalogs[credentials.account] = generation, safe_models, licenses
            return safe_models

    async def cached_models(self, credentials: AccountCredentials) -> frozenset[str] | None:
        self._check_owner(credentials)
        self._check_open()
        async with credentials.credential_snapshot() as current:
            self._check_open()
            self._prune(credentials.account, _generation(current) if current is not None else None)
            entry = self._catalogs.get(credentials.account)
            return entry[1] if entry is not None else None

    async def close(self) -> None:
        self._closed = True
        self._tokens.clear()
        self._catalogs.clear()
        pending = tuple(self._pending.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
