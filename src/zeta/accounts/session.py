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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.session import account_home
from ..models.catalog import ModelUnavailable, ModelUnavailableError
from ..oauth import OAUTH_REFRESH_TIMEOUT_SECONDS
from ..protocol.types import is_owned_completion_backend
from ..runtime.backend_state import PreparedBackendState
from .availability import AccountDisplay
from .exhaustion import classify_subscription_limit
from .home import AccountHome
from .model_admission import (
    account_refusal,
    backend_account,
    openai_endpoint,
    select_new_account,
)
from .pins import account_pin_key, account_provider, pin_key_provider
from .static import StaticCredentials
from .status import (
    AccountStatus,
    account_status,
    spawn_hold_refusal,
)
from .store import AccountCredentials, AccountError, AccountId, AccountStore
from .usage import read_usage, record_usage_snapshot

if TYPE_CHECKING:
    from ..core.session import SessionManager, SessionMetadata
    from ..telemetry.recorder import ObservationRecorder
    from .pool import PoolStatus


ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS = OAUTH_REFRESH_TIMEOUT_SECONDS
logger = logging.getLogger(__name__)


def api_key_mode(provider: str) -> bool:
    return (
        provider in {"claude", "anthropic"}
        and os.environ.get("ZETA_ALLOW_API_KEY") == "1"
    )


class ModelSwitchUnauthorized(AccountError):
    """The caller no longer has authority to commit a model/settings change."""


@dataclass(frozen=True, slots=True)
class AccountListSnapshot:
    displays: tuple[AccountDisplay, ...]
    selected: dict[str, AccountId]
    defaults: dict[str, AccountId]
    # the machine-wide pool rows; None below its storage epoch
    pool: PoolStatus | None = None
    # (class name, resolved models) for every model class; the TUI fills it when the pool is on
    classes: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class _PreparedAccountState:
    previous_metadata: SessionMetadata
    metadata: SessionMetadata
    pins: dict[str, AccountId]
    switch_sequences: dict[str, int]
    active_pin_key: str | None
    backend_state: Any
    authorize_commit: Callable[[], bool] | None = None
    # a persisted provider rejection of the new active account, read off the loop
    limit_seed: tuple[AccountId, datetime] | None = None
    # the prepared backend's account cannot serve the new model; nothing is committed
    refusal: ModelUnavailable | None = None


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
    # in memory only: when each account the provider rejected for its subscription limit may serve again
    _limit_holds: dict[AccountId, datetime] = field(default_factory=dict)
    # in memory only: the account a user chose per provider; root failover tries it first
    _preferred: dict[str, AccountId] = field(default_factory=dict)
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
        # Pins are checked by resolve() for the provider a caller actually uses, so a
        # stale pin for another provider (or a forced-away one) never blocks resume.
        context._refresh_account_availability()
        active = pins.get(context._active_pin_key) if context._active_pin_key else None
        if active is not None and (until := context._limit_seed(context.store, active)) is not None:
            context._limit_holds[active] = until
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

    def _require_pinned(self, account: AccountId) -> None:
        if not self.store.contains(account):
            # The session may not be open (resume), so name a shell command too.
            raise AccountError(
                f"session account {account} no longer exists; log in again with "
                f"`zeta accounts login {account.provider} {account.name}`, "
                "or choose another with /accounts in an open session"
            )

    def _pin_key(self, provider: str, model: str | None) -> str | None:
        if provider == "openai" and openai_endpoint(self.home, model).auth == "none":
            return None
        return account_pin_key(provider, model)

    @staticmethod
    def preflight_new(home: Path, store: AccountStore, provider: str, model: str) -> AccountId | None:
        """Off the event loop, before a session exists: select the account it will pin and admit its model.

        Raises ModelUnavailableError on a refusal. Any other selection problem returns
        None, so construction reports it exactly as it did before this check.
        """
        try:
            if (
                api_key_mode(provider) or account_pin_key(provider, model) is None
                or (provider == "openai" and openai_endpoint(home, model).auth == "none")
            ):
                return None
            selected, registered = select_new_account(store, home, provider, model)
        except (AccountError, OSError, ValueError):
            return None
        if not registered:
            return None
        if (refusal := account_refusal(store, home, provider, model, selected)) is not None:
            raise ModelUnavailableError(refusal)
        return selected

    def model_refusal(
        self, provider: str, model: str, account: AccountId | None
    ) -> ModelUnavailable | None:
        """Off the event loop: refuse only when ``account``'s fresh complete listing omits ``model``."""
        return account_refusal(self.store, self.home, provider, model, account)

    def resolve(
        self, provider: str, model: str | None = None, *, recorder: ObservationRecorder | None = None,
    ) -> AccountId:
        def observed(account: AccountId, *, pinned_before: bool, pinned_after: bool) -> AccountId:
            if recorder is not None:
                from ..telemetry.fact_versions import artifact
                from ..telemetry.facts import (
                    Decision,
                    DecisionFact,
                    Dimension,
                    Kind,
                    Operation,
                    OperationOutcome,
                    Result,
                    VersionFact,
                )

                trigger = (Decision.ACCOUNT_PIN_REUSED if pinned_before else
                           Decision.ACCOUNT_PIN_COMMITTED if pinned_after else Decision.ACCOUNT_UNPINNED)
                op = recorder.begin_operation(Operation(Kind.SESSION))
                op.decision(DecisionFact(trigger))
                op.version(artifact(Dimension.ACCOUNT, str(account)))
                op.version(VersionFact(Dimension.PROVIDER, account.provider))
                op.finish(OperationOutcome(Kind.SESSION, Result.SUCCESS))
            return account

        model = model or self.metadata.model
        key = self._pin_key(provider, model)
        if key is None:
            raise ValueError("provider does not use a named account")
        if api_key_mode(provider):
            raise ValueError("API-key authentication does not use a named account")
        selected = self._pins.get(key)
        if selected is not None:
            if not self._frozen:
                self._require_pinned(selected)
            return observed(selected, pinned_before=True, pinned_after=True)
        if self._frozen:
            raise AccountError(
                f"child account snapshot has no {key} account; start a new child"
            )
        selected, registered = select_new_account(self.store, self.home, provider, model)
        if registered:
            self._pin_selection(key, selected)
        return observed(selected, pinned_before=False, pinned_after=key in self._pins)

    def _pin_selection(self, key: str, selected: AccountId) -> None:
        with self.store.pin_guard({key: selected}):
            assert self.manager is not None
            self.manager.record_account_selection(
                self.metadata, selected, boundary=0, pin_key=key
            )
            self._pins[key] = selected

    def pin_prepared(self, provider: str, model: str | None, account: AccountId) -> None:
        """Pin the account a launch preflight selected and checked, instead of selecting again."""
        key = self._pin_key(provider, model or self.metadata.model)
        if key is None or key in self._pins or self._frozen or api_key_mode(provider):
            return
        if self.store.contains(account):
            self._pin_selection(key, account)

    def require_active_available(
        self, provider: str, model: str | None = None, *, recorder: ObservationRecorder | None = None,
    ) -> None:
        model = model or self.metadata.model
        if self._pin_key(provider, model) is None or api_key_mode(provider):
            return
        selected = self.resolve(provider, model, recorder=recorder)
        if self.store.contains(selected):
            self.store.require_available(selected)

    def backend_kwargs(
        self, provider: str, model: str | None = None, *, recorder: ObservationRecorder | None = None,
    ) -> dict[str, object]:
        result: dict[str, object] = {"home": self.home}
        model = model or self.metadata.model
        key = self._pin_key(provider, model)
        if key is not None and not api_key_mode(provider):
            self.resolve(provider, model, recorder=recorder)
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
            return spawn_hold_refusal(read_usage(self.store, account), account)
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
            try:
                pool = self.store.pool.status(displays)
            except (AccountError, OSError, ValueError):
                pool = None
            return AccountListSnapshot(displays, selected, defaults, pool)

        return await asyncio.to_thread(load)

    def child_snapshot(
        self, provider: str | None, model: str | None = None, *, spread: bool = False,
        account: AccountId | None = None,
    ) -> SessionAccountContext:
        """Freeze a child's pins; ``spread`` asks the machine-wide account pool for its provider's account.

        ``account`` is a failover target the pool already chose: it is pinned as given.
        """
        model = model or self.metadata.model
        key = self._pin_key(provider or "", model)
        # Only the child's own OpenAI endpoint selection is carried; others belong to the parent.
        child_pins = {name: pin for name, pin in self._pins.items() if pin.provider != "openai"}
        child_pins["codex"] = account if account is not None and key == "codex" else self.resolve("codex")
        if key is not None and not api_key_mode(provider or ""):
            if account is not None:
                self.store.require_available(account)
            child_pins[key] = account if account is not None else self.resolve(provider or "", model)
        # OpenAI accounts are bound to an endpoint profile, so headroom spreading stays subscription-only.
        if spread and key in {"anthropic", "codex"} and key in child_pins:
            child_pins[key] = self._pool_pick(child_pins[key], model)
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

    def _pool_pick(self, current: AccountId, model: str) -> AccountId:
        """Off the event loop; cached usage and pool facts only, never the network.

        No eligible account, or any failure, keeps ``current``.
        """
        try:
            choice = self.store.pool.choose((model,), current)
            if choice is None or choice.account == current:
                return current
            # the same crash recovery the default gets; a busy or broken pick keeps current
            return self.store.resolve_account(choice.account.provider, choice.account)
        except (AccountError, OSError, ValueError):
            return current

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
            account = AccountId(*pins[key].split(":", 1))
            context._pins[key] = account
            if not api_key_mode(provider):
                context._require_pinned(account)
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
        preference: bool = True,
    ) -> None:
        """Switch the active account; a user's choice (``preference``) is what root failover tries first."""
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
        if preference:
            self._preferred[account.provider] = account

    def preferred(self, provider: str) -> AccountId | None:
        """The account a user last chose for ``provider`` in this session; a preference, never a pin."""
        return self._preferred.get(provider)

    async def switch_model(
        self,
        loop: Any,
        *,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
        authorize_commit: Callable[[], bool] | None = None,
    ) -> SessionMetadata:
        """Switch settings; authorize_commit, if supplied, runs under the metadata lock off-loop."""
        def prepare_selection(metadata: SessionMetadata) -> SessionMetadata:
            metadata = prepare(metadata)
            key = self._pin_key(metadata.provider, metadata.model)
            if key is not None and not api_key_mode(metadata.provider) and key not in metadata.selected_accounts:
                selected, registered = select_new_account(self.store, self.home, metadata.provider, metadata.model)
                if registered:
                    assert self.manager is not None
                    return self.manager._apply_account_selection(
                        metadata, selected, boundary=0, switched=False, pin_key=key
                    )
            return metadata

        return await self._switch(
            loop,
            prepare=prepare_selection,
            build_backend=build_backend,
            authorize_model_commit=authorize_commit,
            admit_model=True,
        )

    async def _switch(
        self,
        loop: Any,
        *,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
        authorize_commit: Callable[[], bool] | None = None,
        authorize_model_commit: Callable[[], bool] | None = None,
        admit_model: bool = False,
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
                admit_model,
            )

            async def discard_prepared() -> None:
                backend = getattr(new.backend_state, "backend", new.backend_state)
                if backend is not loop.backend and is_owned_completion_backend(backend):
                    await loop.close_backend(backend, stage="replacement_failure")

            if new.refusal is not None:
                await discard_prepared()
                raise ModelUnavailableError(new.refusal)
            if authorize_commit is not None and not authorize_commit():
                await discard_prepared()
                raise asyncio.CancelledError
            if authorize_model_commit is not None:
                new = replace(new, authorize_commit=authorize_model_commit)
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
        ) -> tuple[SessionMetadata | None, Callable[[], Any], Any]:
            try:
                metadata = self._commit_locked(new, directory_fd)
            except ModelSwitchUnauthorized:
                return None, lambda: discard, discard
            if metadata is None:
                return new.previous_metadata, mark_unknown, discard
            if self._metadata_equal(metadata, new.metadata):
                state = self._state_from_metadata(new, metadata)
                return metadata, lambda: self._apply(loop, state), discard
            if not self._metadata_equal(metadata, new.previous_metadata):
                return metadata, mark_unknown, discard
            return metadata, lambda: discard, discard

        # Guard only the pins this switch writes or runs on; an untouched stale pin
        # of another provider stays and fails when that provider is resolved.
        previous_pins = new.previous_metadata.selected_accounts
        guarded = {
            key: account
            for key, account in new.pins.items()
            if key == new.active_pin_key
            or previous_pins.get(key) != str(account)
        }
        metadata = await self._run_locked_apply(
            loop,
            build_backend,
            commit,
            pins=guarded,
            discard_backend=discard,
        )
        if metadata is None:
            raise ModelSwitchUnauthorized
        return metadata

    def _mark_unknown(self, build_backend: Callable[[SessionMetadata], Any]) -> None:
        self._account_state_unknown = True
        self._unknown_state = _UnknownAccountState(build_backend)

    def _prepare(
        self,
        loop: Any,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
        admit_model: bool = False,
    ) -> _PreparedAccountState:
        previous = copy.deepcopy(self.metadata)
        metadata = prepare(copy.deepcopy(previous))
        state = self._prepare_from_metadata(
            loop, previous, metadata, build_backend
        )
        backend = getattr(state.backend_state, "backend", state.backend_state)
        if not admit_model or backend is None or backend is loop.backend:
            return state  # no new backend: the running model keeps serving
        refusal = self.model_refusal(metadata.provider, metadata.model, backend_account(backend))
        return state if refusal is None else replace(state, refusal=refusal)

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
        pins = {
            provider: AccountId(*value.split(":", 1))
            for provider, value in metadata.selected_accounts.items()
        }
        active = pins.get(active_pin_key) if active_pin_key is not None else None
        until = self._limit_seed(self.store, active) if active is not None else None
        return _PreparedAccountState(
            previous,
            metadata,
            pins,
            dict(metadata.account_switch_sequences),
            active_pin_key,
            backend_state,
            limit_seed=None if until is None else (active, until),
        )

    def _commit_locked(
        self, state: _PreparedAccountState, directory_fd: int
    ) -> SessionMetadata | None:
        assert self.manager is not None
        session_id = state.metadata.session_id
        execution_lease = self.metadata._execution_lease
        current = self.manager._read(session_id, directory_fd=directory_fd)
        current._execution_lease = execution_lease
        matches = self._metadata_equal(current, state.previous_metadata)
        # Authorize at commit, after waiting for storage and before writing anything.
        if state.authorize_commit is not None and not state.authorize_commit():
            raise ModelSwitchUnauthorized
        if not matches:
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
            limit_seed=state.limit_seed,
        )

    def _apply(self, loop: Any, state: _PreparedAccountState) -> Any:
        for name in self.metadata.__slots__:
            setattr(self.metadata, name, getattr(state.metadata, name))
        previous_account = self._pins.get(self._active_pin_key) if self._active_pin_key else None
        self._pins = state.pins
        self._switch_sequences = state.switch_sequences
        self._active_pin_key = state.active_pin_key
        # seed only a newly active account: a model switch on the same account must not
        # revive a hold that a later success already cleared
        if state.limit_seed is not None and state.limit_seed[0] != previous_account:
            account, until = state.limit_seed
            self._limit_holds[account] = max(until, self._limit_holds.get(account, until))
            self.store.pool.marks.mark(account, "usage_limit", until)
        # before the backend change: capacity_changed wakes the notification gate inside it
        retired = loop.apply_backend_state(state.backend_state)
        recorder = getattr(loop, 'capture_recorder', None)
        if recorder is not None:
            from ..telemetry.fact_versions import artifact
            from ..telemetry.facts import (
                Decision,
                DecisionFact,
                Dimension,
                Kind,
                Operation,
                OperationOutcome,
                Result,
                VersionFact,
            )

            old, new = state.previous_metadata, state.metadata
            triggers = []
            if old.selected_accounts != new.selected_accounts:
                triggers.append(Decision.ACCOUNT_SWITCH)
            if (old.provider, old.model) != (new.provider, new.model):
                triggers.append(Decision.MODEL_SWITCH)
            if triggers:
                operation = recorder.begin_operation(Operation(Kind.SESSION))
                for trigger in triggers:
                    operation.decision(DecisionFact(trigger))
                operation.version(VersionFact(Dimension.PROVIDER, new.provider))
                operation.version(VersionFact(Dimension.MODEL, new.model))
                account = state.pins.get(state.active_pin_key) if state.active_pin_key is not None else None
                operation.version(artifact(Dimension.ACCOUNT, str(account)) if account is not None else
                                  VersionFact(Dimension.ACCOUNT, reason='not_observable'))
                operation.finish(OperationOutcome(Kind.SESSION, Result.SUCCESS))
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
        for _ in range(3):
            if await self._recover_once(loop, previous, build_backend):
                return
        raise AccountError("session metadata kept changing during account recovery")

    async def _recover_once(
        self, loop: Any, previous: SessionMetadata, build_backend: Callable[[SessionMetadata], Any]
    ) -> bool:
        """Apply the stored metadata; False when it was written between the read and the lock."""
        assert self.manager is not None
        manager = self.manager
        # Read and build off the metadata lock: a backend build takes home storage locks
        # ranked below it. Backend preparation may probe Ollama; only publication is on the loop.
        stored = await asyncio.to_thread(manager._read, previous.session_id)
        stored._execution_lease = self.metadata._execution_lease
        state = await asyncio.to_thread(
            self._prepare_from_metadata, loop, previous, stored, build_backend
        )
        backend = getattr(state.backend_state, "backend", state.backend_state)
        discard = (
            backend
            if backend is not loop.backend and is_owned_completion_backend(backend)
            else None
        )
        unchanged = True

        def recover(
            directory_fd: int,
        ) -> tuple[None, Callable[[], Any], Any]:
            nonlocal unchanged
            current = manager._read(previous.session_id, directory_fd=directory_fd)
            if not self._metadata_equal(current, stored):
                unchanged = False  # drop this build and stay unknown
                return None, lambda: discard, discard
            return None, lambda: self._apply(loop, state), discard

        await self._run_locked_apply(loop, build_backend, recover, discard_backend=discard)
        return unchanged

    async def subscription_limit_event(
        self, failure: object
    ) -> dict[str, object] | None:
        event = await asyncio.to_thread(self._subscription_limit_event, failure)
        limit = getattr(failure, "subscription_limit", None)
        if event is not None and limit is not None:
            # lazy: importing accounts must not load the provider package (websearch boundary)
            from ..providers.rate_limit_hold import subscription_limit_wait

            now = datetime.now(UTC)
            wait = subscription_limit_wait(limit.hold_until.timestamp(), now.timestamp())
            self._limit_holds[limit.account] = now + timedelta(seconds=wait)
            self.store.pool.marks.mark(limit.account, "usage_limit", self._limit_holds[limit.account])
        return event

    def rate_limit_account(self, credentials: object) -> AccountId | None:
        """The account a rate limit on ``credentials`` can hold for the notification gate, or None:
        the active pin (an OpenAI endpoint's pin is per profile), never in api-key mode."""
        account = credentials.account if isinstance(credentials, (AccountCredentials, StaticCredentials)) else None
        if account is None or api_key_mode(account.provider) or self._active_pin_key is None:
            return None
        return account if self._pins.get(self._active_pin_key) == account else None

    def record_rate_limit(self, account: AccountId, retry_after: float) -> datetime:
        """Hold ``account`` until its Retry-After, in memory only; return the release time."""
        until = datetime.now(UTC) + timedelta(seconds=retry_after)
        until = max(until, self._limit_holds.get(account, until))
        self._limit_holds[account] = until
        self.store.pool.marks.mark(account, "rate_limit", until)
        return until

    def held_until(self, now: datetime) -> datetime | None:
        """When the active account may serve again after a rate- or subscription-limit rejection, or None."""
        account = self._pins.get(self._active_pin_key) if self._active_pin_key else None
        until = self._limit_holds.get(account) if account is not None else None
        return until if until is not None and until > now else None

    def clear_limit_hold(self, account: AccountId) -> bool:
        """The account served a request; return whether it was held. Memory only: the pool clear is queued."""
        cleared = self.store.extra_usage_rejections.clear(account)
        held = self._limit_holds.pop(account, None) is not None
        self.store.pool.marks.served(account, held=held, extra_cleared=cleared)
        return held

    @staticmethod
    def _limit_seed(store: AccountStore, account: AccountId) -> datetime | None:
        """A persisted provider rejection still in force; a polled 100% window is not proof."""
        now = datetime.now(UTC)
        state = read_usage(store, account, now=now)
        if state.snapshot is None or state.snapshot.source != "provider_error":
            return None
        return state.exhausted_until(now)

    def _limit_account(self, provider: str) -> AccountId | None:
        if provider == "openai":
            # the active endpoint's pin; a keyless endpoint has no pin and so no active provider
            return self._pins.get(self._active_pin_key or "")
        try:
            return self.resolve(provider)
        except AccountError:
            # A forced resume runs another provider until its first success; a stale
            # pin of the stored provider must not replace that provider's own error.
            return None

    def _subscription_limit_event(self, failure: object) -> dict[str, object] | None:
        provider = self.active_provider
        if provider not in {"anthropic", "codex", "openai"} or api_key_mode(provider):
            return None
        account = self._limit_account(provider)
        if account is None:
            return None
        limit = classify_subscription_limit(provider, account, failure)
        if limit is None:
            return None
        failure.subscription_limit = limit  # type: ignore[attr-defined]
        now = datetime.now(UTC)
        state = limit.usage_state(now)
        assert state.snapshot is not None
        if limit.extra_usage:
            self.store.extra_usage_rejections.reject(self.store, account)
            self.store.pool.marks.extra_usage(account)
        record_usage_snapshot(self.store, account, state.snapshot, now)
        return limit.limit_event()
