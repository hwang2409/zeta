"""Own authentication and account state for one loaded session."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import threading
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..account_pins import account_pin_key, account_provider, pin_key_provider
from ..config.settings import OpenAIEndpoint, load_settings
from ..core.session import account_home
from ..models.catalog import OpenAIModelName
from ..oauth import OAUTH_REFRESH_TIMEOUT_SECONDS
from ..protocol.types import is_owned_completion_backend
from ..runtime.backend_state import PreparedBackendState
from .availability import AccountDisplay
from .exhaustion import classify_subscription_limit, recovery_alternatives
from .home import AccountHome
from .static import StaticCredentials
from .status import AccountStatus, account_status, spawn_hold_refusal
from .store import AccountError, AccountId, AccountStore
from .usage import read_usage, record_usage_snapshot

if TYPE_CHECKING:
    from ..core.session import SessionManager, SessionMetadata


ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS = OAUTH_REFRESH_TIMEOUT_SECONDS
logger = logging.getLogger(__name__)


def api_key_mode(provider: str) -> bool:
    return (
        provider in {"claude", "anthropic"}
        and os.environ.get("ZETA_ALLOW_API_KEY") == "1"
    )


@dataclass(frozen=True, slots=True)
class AccountListSnapshot:
    displays: tuple[AccountDisplay, ...]
    selected: dict[str, AccountId]
    defaults: dict[str, AccountId]


@dataclass(frozen=True, slots=True)
class _PreparedAccountState:
    previous_metadata: SessionMetadata
    metadata: SessionMetadata
    pins: dict[str, AccountId]
    switch_sequences: dict[str, int]
    active_pin_key: str | None
    backend_state: Any


@dataclass(frozen=True, slots=True)
class _UnknownAccountState:
    build_backend: Callable[[SessionMetadata], Any]


@dataclass(slots=True)
class SessionAccountContext:
    """Resolve credentials and keep provider transitions local to one session."""

    home: Path
    store: AccountStore
    manager: SessionManager | None
    metadata: SessionMetadata
    _pins: dict[str, AccountId] = field(default_factory=dict)
    account_runtime: AccountHome | None = None
    _frozen: bool = False
    _active_pin_key: str | None = None
    _switch_sequences: dict[str, int] = field(default_factory=dict)
    _account_state_unknown: bool = False
    _unavailable_accounts: tuple[str, ...] = ()
    _unknown_state: _UnknownAccountState | None = field(
        default=None, init=False, repr=False
    )
    _switch_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False
    )

    @classmethod
    def load(
        cls,
        home: str | Path,
        manager: SessionManager,
        metadata: SessionMetadata,
        *,
        validate: bool = True,
        account_runtime: AccountHome | None = None,
    ) -> SessionAccountContext:
        path = Path(home)
        pins = {
            provider: AccountId(*value.split(":", 1))
            for provider, value in metadata.selected_accounts.items()
        }
        context = cls(
            path,
            account_runtime.store if account_runtime else AccountStore(account_home(path)),
            manager,
            metadata,
            pins,
            account_runtime=account_runtime,
            _switch_sequences=dict(metadata.account_switch_sequences),
        )
        context._active_pin_key = context._pin_key(metadata.provider, metadata.model)
        if validate:
            context._validate_pins()
        if (
            validate
            and context._active_pin_key is not None
            and not api_key_mode(metadata.provider)
        ):
            context.resolve(metadata.provider, metadata.model)
        if validate:
            context._refresh_account_availability()
        return context

    @property
    def auth_mode(self) -> str:
        return (
            "api-key"
            if api_key_mode(self.active_provider or self.metadata.provider)
            else "named-account"
        )

    @property
    def switching_unavailable(self) -> str | None:
        if self.auth_mode == "api-key":
            return "this session uses an API key; account switching is unavailable"
        return None

    @property
    def active_provider(self) -> str | None:
        return pin_key_provider(self._active_pin_key or "")

    @property
    def unavailable_accounts(self) -> tuple[str, ...]:
        return self._unavailable_accounts

    def _refresh_account_availability(self) -> tuple[AccountDisplay, ...]:
        displays = tuple(self.store.list_display())
        self._unavailable_accounts = tuple(
            str(item.account) for item in displays if not item.available
        )
        return displays

    @property
    def account_state_unknown(self) -> bool:
        return self._account_state_unknown

    @property
    def switch_sequence(self) -> int:
        if self._active_pin_key is None:
            return 0
        return self._switch_sequences.get(self._active_pin_key, 0)

    def _validate_pins(self) -> None:
        for account in self._pins.values():
            if api_key_mode(account.provider):
                continue
            if not self.store.contains(account):
                raise AccountError(
                    f"session account {account} no longer exists; choose another with /accounts"
                )

    def _openai_endpoint(self, model: str | None) -> OpenAIEndpoint:
        profile = OpenAIModelName.parse(model or "").profile
        endpoint = load_settings(home=self.home).settings.openai_endpoints.get(profile)
        if endpoint is None:
            raise ValueError("OpenAI endpoint profile is not configured")
        return endpoint

    def _pin_key(self, provider: str, model: str | None) -> str | None:
        if provider == "openai" and self._openai_endpoint(model).auth == "none":
            return None
        return account_pin_key(provider, model)

    def _new_selection(self, provider: str, model: str | None) -> tuple[AccountId, bool]:
        reference = self._openai_endpoint(model).account if provider == "openai" else None
        selected = self.store.resolve_account(provider, reference=reference)
        registered = self.store.contains(selected)
        if provider == "openai" and not registered:
            raise StaticCredentials(self.store, selected).login_required_error()
        return selected, registered

    def resolve(self, provider: str, model: str | None = None) -> AccountId:
        model = model or self.metadata.model
        key = self._pin_key(provider, model)
        if key is None or api_key_mode(provider):
            raise ValueError("provider does not use a named account")
        selected = self._pins.get(key)
        if selected is not None:
            if not self._frozen and not self.store.contains(selected):
                raise AccountError(
                    f"session account {selected} no longer exists; choose another with /accounts"
                )
            return selected
        if self._frozen:
            raise AccountError(
                f"child account snapshot has no {key} account; start a new child"
            )
        selected, registered = self._new_selection(provider, model)
        if registered:
            with self.store.pin_guard({key: selected}):
                assert self.manager is not None
                self.manager.record_account_selection(
                    self.metadata, selected, boundary=0, pin_key=key
                )
                self._pins[key] = selected
        return selected

    def require_active_available(self, provider: str, model: str | None = None) -> None:
        model = model or self.metadata.model
        if self._pin_key(provider, model) is None:
            return
        selected = self.resolve(provider, model)
        if self.store.contains(selected):
            self.store.require_available(selected)

    def backend_kwargs(self, provider: str, model: str | None = None) -> dict[str, object]:
        result: dict[str, object] = {"home": self.home}
        model = model or self.metadata.model
        key = self._pin_key(provider, model)
        if key is not None and not api_key_mode(provider):
            self.resolve(provider, model)
            if self.account_runtime is not None:
                result["account_runtime"] = self.account_runtime
            if (account := self._pins.get(key)) is not None:
                result["account"] = account
        return result

    @staticmethod
    def selected_account(metadata: SessionMetadata) -> AccountId | None:
        key = account_pin_key(metadata.provider, metadata.model)
        selected = metadata.selected_accounts.get(key) if key is not None else None
        return AccountId(*selected.split(":", 1)) if selected is not None else None

    def transition_active(self) -> bool:
        return self._switch_lock.locked()

    def snapshot(self) -> dict[str, AccountId]:
        return dict(self._pins)

    def selected_accounts(self) -> dict[str, AccountId]:
        """Project only the active OpenAI endpoint's selection into account lists."""
        selected = {key: account for key, account in self._pins.items() if account.provider != "openai"}
        if (self._active_pin_key is not None and self.active_provider == "openai"
                and (account := self._pins.get(self._active_pin_key)) is not None):
            selected["openai"] = account
        return selected

    def status_snapshot(self, *, held: bool = False) -> list[AccountStatus]:
        """Read cached usage off-loop; never resolve new pins or refresh remotely."""
        if self._account_state_unknown:
            return []
        try:
            pins = self.selected_accounts()
            if self._frozen:
                providers = (self.active_provider,) if self.active_provider else ()
            else:
                providers = ("anthropic", "codex")
            accounts = [
                account for provider in providers
                if not api_key_mode(provider)
                and (account := pins.get(provider) or self.store.default(provider)) is not None
            ]
            if not accounts:
                return []
            displays = self.store.list_display()
        except (AccountError, OSError, ValueError):
            return []
        return [account_status(displays, account, held=held) for account in accounts]

    def spawn_hold_refusal(self, provider: str | None) -> str | None:
        """Read cached usage off-loop; refuse a child whose account holds for long."""
        canonical = account_provider(provider or "")
        if canonical not in {"anthropic", "codex"} or api_key_mode(canonical) or self._account_state_unknown:
            return None
        try:
            account = self._pins.get(canonical) or self.store.default(canonical)
            if account is None:
                return None
            return spawn_hold_refusal(
                read_usage(self.store, account), account, self.store.list_display
            )
        except (AccountError, OSError, ValueError):
            return None

    async def list_snapshot(self) -> AccountListSnapshot:
        selected = self.selected_accounts()

        def load() -> AccountListSnapshot:
            displays = self._refresh_account_availability()
            providers = {item.account.provider for item in displays}
            defaults = {
                provider: account
                for provider in providers
                if (account := self.store.default(provider)) is not None
            }
            return AccountListSnapshot(displays, selected, defaults)

        return await asyncio.to_thread(load)

    def child_snapshot(self, provider: str | None, model: str | None = None) -> SessionAccountContext:
        model = model or self.metadata.model
        key = self._pin_key(provider or "", model)
        child_pins = {name: pin for name, pin in self._pins.items() if pin.provider != "openai"}
        child_pins["codex"] = self.resolve("codex")
        if key is not None and not api_key_mode(provider or ""):
            child_pins[key] = self.resolve(provider or "", model)
        return SessionAccountContext(
            self.home,
            self.store,
            None,
            self.metadata,
            child_pins,
            account_runtime=self.account_runtime,
            _frozen=True,
            _active_pin_key=key,
            _switch_sequences=dict(self._switch_sequences),
            _unavailable_accounts=self._unavailable_accounts,
        )

    def restore_child_snapshot(
        self, provider: str, pins: dict[str, str], model: str | None = None
    ) -> SessionAccountContext:
        key = self._pin_key(provider, model or self.metadata.model)
        context = SessionAccountContext(
            self.home, self.store, None, self.metadata,
            account_runtime=self.account_runtime,
            _frozen=True, _active_pin_key=key,
        )
        if key is not None and key in pins:
            context._pins[key] = AccountId(*pins[key].split(":", 1))
            context._validate_pins()
        # Auxiliary accounts are useful but must not prevent the saved model from running.
        for name, value in pins.items():
            if name == key or pin_key_provider(name) == "openai":
                continue
            try:
                account = AccountId(*value.split(":", 1))
                if self.store.contains(account):
                    context._pins[name] = account
            except (AccountError, OSError, ValueError):
                continue
        return context

    async def switch_active(
        self,
        loop: Any,
        account: AccountId,
        *,
        boundary: int,
        provider: str,
        build_backend: Callable[[AccountId], Any],
        authorize_commit: Callable[[], bool] | None = None,
    ) -> None:
        expected_key = self._active_pin_key

        def prepare(metadata: SessionMetadata) -> SessionMetadata:
            key = account.provider
            if account.provider == "openai":
                if metadata.provider != "openai" or (scope := self._pin_key(metadata.provider, metadata.model)) is None:
                    raise AccountError("no active OpenAI endpoint uses a named account")
                if provider != metadata.provider or scope != expected_key:
                    raise AccountError("active OpenAI endpoint changed during account switch")
                key = scope
            if self.switching_unavailable is not None:
                raise AccountError(self.switching_unavailable)
            if self._frozen:
                raise AccountError("child account snapshots cannot be changed")
            if not self.store.contains(account):
                raise AccountError(f"account {account} does not exist; use /accounts")
            self.store.require_available(account)
            assert self.manager is not None
            return self.manager._apply_account_selection(
                metadata, account, boundary=boundary, switched=True, pin_key=key
            )

        def backend_for_metadata(metadata: SessionMetadata) -> Any:
            key = self._pin_key(metadata.provider, metadata.model)
            if pin_key_provider(key or "") != account.provider:
                if key == self._active_pin_key:
                    return None
                raise AccountError("disk provider changed during account switch")
            selected = self.selected_account(metadata)
            if selected is None:
                raise AccountError("disk account selection is missing")
            return build_backend(selected)

        await self._switch(
            loop,
            prepare=prepare,
            build_backend=backend_for_metadata,
            authorize_commit=authorize_commit,
        )

    async def switch_model(
        self,
        loop: Any,
        *,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
    ) -> SessionMetadata:
        def prepare_selection(metadata: SessionMetadata) -> SessionMetadata:
            metadata = prepare(metadata)
            key = self._pin_key(metadata.provider, metadata.model)
            if key is not None and not api_key_mode(metadata.provider) and key not in metadata.selected_accounts:
                selected, registered = self._new_selection(metadata.provider, metadata.model)
                if registered:
                    assert self.manager is not None
                    return self.manager._apply_account_selection(
                        metadata, selected, boundary=0, switched=False, pin_key=key
                    )
            return metadata

        return await self._switch(loop, prepare=prepare_selection, build_backend=build_backend)

    async def _switch(
        self,
        loop: Any,
        *,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
        authorize_commit: Callable[[], bool] | None = None,
    ) -> SessionMetadata:
        async with self._switch_lock:
            if self._account_state_unknown:
                raise AccountError(
                    "session account state is unknown; retry /accounts after the next turn"
                )
            new = await asyncio.to_thread(
                self._prepare,
                loop,
                prepare,
                build_backend,
            )
            if authorize_commit is not None and not authorize_commit():
                backend = getattr(new.backend_state, "backend", new.backend_state)
                if backend is not loop.backend and is_owned_completion_backend(backend):
                    await loop.close_backend(backend, stage="replacement_failure")
                raise asyncio.CancelledError
            return await self._commit_and_apply(loop, new, build_backend)

    async def _commit_and_apply(
        self,
        loop: Any,
        new: _PreparedAccountState,
        build_backend: Callable[[SessionMetadata], Any],
    ) -> SessionMetadata:
        prepared_backend = getattr(new.backend_state, "backend", new.backend_state)
        discard = (
            prepared_backend
            if prepared_backend is not loop.backend
            and is_owned_completion_backend(prepared_backend)
            else None
        )

        def mark_unknown() -> Any:
            self._mark_unknown(build_backend)
            return discard

        def commit(
            directory_fd: int,
        ) -> tuple[SessionMetadata, Callable[[], Any], Any]:
            metadata = self._commit_locked(new, directory_fd)
            if metadata is None:
                return new.previous_metadata, mark_unknown, discard
            if self._metadata_equal(metadata, new.metadata):
                state = self._state_from_metadata(new, metadata)
                return metadata, lambda: self._apply(loop, state), discard
            if not self._metadata_equal(metadata, new.previous_metadata):
                return metadata, mark_unknown, discard
            return metadata, lambda: discard, discard

        return await self._run_locked_apply(
            loop,
            build_backend,
            commit,
            pins=new.pins,
            discard_backend=discard,
        )

    def _mark_unknown(self, build_backend: Callable[[SessionMetadata], Any]) -> None:
        self._account_state_unknown = True
        self._unknown_state = _UnknownAccountState(build_backend)

    def _prepare(
        self,
        loop: Any,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
    ) -> _PreparedAccountState:
        previous = copy.deepcopy(self.metadata)
        metadata = prepare(copy.deepcopy(previous))
        return self._prepare_from_metadata(
            loop, previous, metadata, build_backend
        )

    def _prepare_from_metadata(
        self,
        loop: Any,
        previous: SessionMetadata,
        metadata: SessionMetadata,
        build_backend: Callable[[SessionMetadata], Any],
    ) -> _PreparedAccountState:
        active_pin_key = self._pin_key(metadata.provider, metadata.model)
        backend = build_backend(metadata)
        model_window = getattr(backend, "model_context_window", None)
        if (
            metadata.provider == "ollama"
            and type(model_window) is int
            and model_window > 0
        ):
            requested_budget = (
                metadata.compaction_budget if metadata.budget_pinned else model_window
            )
            metadata = replace(
                metadata, compaction_budget=min(requested_budget, model_window)
            )
            backend.set_token_budget(metadata.compaction_budget)
        if isinstance(backend, PreparedBackendState):
            backend_state = backend
        elif backend is None:
            backend_state = loop.current_backend_state()
        else:
            backend_state = loop.prepare_backend_state(backend)
        if hasattr(backend_state, "token_budget"):
            backend_state = replace(
                backend_state, token_budget=metadata.compaction_budget
            )
        return _PreparedAccountState(
            previous,
            metadata,
            {
                provider: AccountId(*value.split(":", 1))
                for provider, value in metadata.selected_accounts.items()
            },
            dict(metadata.account_switch_sequences),
            active_pin_key,
            backend_state,
        )

    def _commit_locked(
        self, state: _PreparedAccountState, directory_fd: int
    ) -> SessionMetadata | None:
        assert self.manager is not None
        session_id = state.metadata.session_id
        execution_lease = self.metadata._execution_lease
        current = self.manager._read(session_id, directory_fd=directory_fd)
        current._execution_lease = execution_lease
        if not self._metadata_equal(current, state.previous_metadata):
            return current
        # Recency refreshes write ``updated_at`` without touching this copy;
        # keep the newer disk value so the switch never moves recency back.
        target = replace(state.metadata, updated_at=current.updated_at)
        try:
            self.manager._write_unlocked(target, directory_fd=directory_fd)
        except BaseException as exc:  # noqa: BLE001 - authoritative reread decides
            logger.debug("session transition write reported failure: %s", exc)
        try:
            authoritative = self.manager._read(session_id, directory_fd=directory_fd)
            authoritative._execution_lease = execution_lease
            return authoritative
        except BaseException:  # noqa: BLE001 - disk outcome cannot be proven
            return None

    async def _run_locked_apply(
        self,
        loop: Any,
        build_backend: Callable[[SessionMetadata], Any],
        operation: Callable[[int], tuple[Any, Callable[[], Any], Any]],
        *,
        pins: Mapping[str, AccountId] | None = None,
        discard_backend: Any = None,
    ) -> Any:
        event_loop = asyncio.get_running_loop()
        session_id = self.metadata.session_id
        cancelled = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._locked_apply_worker,
                event_loop,
                session_id,
                cancelled,
                operation,
                pins,
            )
        )
        caller_cancellation: asyncio.CancelledError | None = None
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError as exc:
                caller_cancellation = caller_cancellation or exc
                cancelled.set()
        try:
            result, applied, retired = worker.result()
        except BaseException:
            if discard_backend is not None:
                await loop.close_backend(discard_backend, stage="replacement_failure")
            self._mark_unknown(build_backend)
            if caller_cancellation is not None:
                raise caller_cancellation
            raise
        if not applied or caller_cancellation is not None:
            self._mark_unknown(build_backend)
        if retired is not None:
            await loop.close_backend(retired, stage="replacement")
        if caller_cancellation is not None:
            raise caller_cancellation
        return result

    def _locked_apply_worker(
        self,
        event_loop: asyncio.AbstractEventLoop,
        session_id: str,
        cancelled: threading.Event,
        operation: Callable[[int], tuple[Any, Callable[[], Any], Any]],
        pins: Mapping[str, AccountId] | None,
    ) -> tuple[Any, bool, Any]:
        assert self.manager is not None
        execution_lease = self.metadata._execution_lease
        if execution_lease is not None:
            execution_lease.assert_owned()
        with ExitStack() as stack:
            if pins is not None:
                stack.enter_context(self.store.pin_guard(pins))
            directory_fd = stack.enter_context(
                self.manager._metadata_lock(
                    session_id, timeout=ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS
                )
            )
            assert directory_fd is not None
            result, apply, discard = operation(directory_fd)
            applied, retired = self._apply_on_loop(event_loop, cancelled, apply)
            return result, applied, retired if applied else discard

    @staticmethod
    def _apply_on_loop(
        event_loop: asyncio.AbstractEventLoop,
        cancelled: threading.Event,
        apply: Callable[[], Any],
    ) -> tuple[bool, Any]:
        confirmed = threading.Event()
        gate = threading.Lock()
        active = True
        error: BaseException | None = None
        applied = False
        retired = None

        def apply_if_active() -> None:
            nonlocal active, applied, error, retired
            with gate:
                if not active:
                    return
                try:
                    if not cancelled.is_set():
                        retired = apply()
                        applied = True
                except BaseException as exc:  # noqa: BLE001 - return to worker
                    error = exc
                finally:
                    active = False
                    confirmed.set()

        event_loop.call_soon_threadsafe(apply_if_active)
        if not confirmed.wait(ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS):
            with gate:
                active = False
        if error is not None:
            raise error
        return applied, retired

    @staticmethod
    def _metadata_equal(left: SessionMetadata, right: SessionMetadata) -> bool:
        # ``updated_at`` is recency only. ``refresh_recency`` changes it on disk
        # during turns, so it must not make a switch look like a conflict.
        left_data = left.to_storage_dict()
        right_data = right.to_storage_dict()
        left_data.pop("updated_at", None)
        right_data.pop("updated_at", None)
        return left_data == right_data

    @staticmethod
    def _state_from_metadata(
        state: _PreparedAccountState, metadata: SessionMetadata
    ) -> _PreparedAccountState:
        return _PreparedAccountState(
            state.previous_metadata,
            metadata,
            {
                provider: AccountId(*value.split(":", 1))
                for provider, value in metadata.selected_accounts.items()
            },
            dict(metadata.account_switch_sequences),
            state.active_pin_key,
            state.backend_state,
        )

    def _apply(self, loop: Any, state: _PreparedAccountState) -> Any:
        for name in self.metadata.__slots__:
            setattr(self.metadata, name, getattr(state.metadata, name))
        self._pins = state.pins
        self._switch_sequences = state.switch_sequences
        self._active_pin_key = state.active_pin_key
        retired = loop.apply_backend_state(state.backend_state)
        self._account_state_unknown = False
        self._unknown_state = None
        return retired

    async def ensure_account_state(self, loop: Any) -> None:
        if not self._account_state_unknown:
            return
        async with self._switch_lock:
            if not self._account_state_unknown:
                return
            recovery = self._unknown_state
            assert recovery is not None and self.manager is not None
            try:
                await self._recover_and_apply(loop, recovery.build_backend)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise AccountError(
                    "session account state is unknown; open /accounts before retrying"
                ) from exc

    async def _recover_and_apply(
        self, loop: Any, build_backend: Callable[[SessionMetadata], Any]
    ) -> None:
        previous = copy.deepcopy(self.metadata)

        def recover(
            directory_fd: int,
        ) -> tuple[None, Callable[[], None], None]:
            assert self.manager is not None
            metadata = self.manager._read(
                previous.session_id, directory_fd=directory_fd
            )

            def apply() -> None:
                state = self._prepare_from_metadata(
                    loop, previous, metadata, build_backend
                )
                self._apply(loop, state)

            return None, apply, None

        await self._run_locked_apply(loop, build_backend, recover)

    async def subscription_limit_event(
        self, failure: object
    ) -> dict[str, object] | None:
        return await asyncio.to_thread(self._subscription_limit_event, failure)

    def _subscription_limit_event(self, failure: object) -> dict[str, object] | None:
        provider = self.active_provider
        if provider not in {"anthropic", "codex"} or api_key_mode(provider):
            return None
        account = self.resolve(provider)
        limit = classify_subscription_limit(provider, account, failure)
        if limit is None:
            return None
        failure.subscription_limit = limit  # type: ignore[attr-defined]
        now = datetime.now(UTC)
        state = limit.usage_state(now)
        assert state.snapshot is not None
        record_usage_snapshot(self.store, account, state.snapshot, now)
        states = {
            item: read_usage(self.store, item, now=now)
            for item in self.store.list()
            if item.provider == provider
        }
        alternatives = recovery_alternatives(account, states, now)
        return limit.recovery_event(frozen=self._frozen, alternatives=alternatives)
