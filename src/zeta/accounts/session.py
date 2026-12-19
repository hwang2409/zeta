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
from ..oauth import OAUTH_REFRESH_TIMEOUT_SECONDS
from ..protocol.types import is_owned_completion_backend
from .availability import AccountDisplay
from .exhaustion import classify_subscription_limit
from .home import AccountHome
from .status import (
    AccountStatus,
    account_status,
    pick_child_account,
    recovery_alternatives,
    spawn_hold_refusal,
)
from .store import AccountCredentials, AccountError, AccountId, AccountStore
from .usage import read_usage, record_usage_snapshot

if TYPE_CHECKING:
    from ..core.session import SessionManager, SessionMetadata
    from ..telemetry.recorder import ObservationRecorder


ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS = OAUTH_REFRESH_TIMEOUT_SECONDS
logger = logging.getLogger(__name__)


def account_provider(provider: str) -> str | None:
    if provider == "claude":
        return "anthropic"
    return provider if provider in {"anthropic", "codex"} else None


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


@dataclass(frozen=True, slots=True)
class _PreparedAccountState:
    previous_metadata: SessionMetadata
    metadata: SessionMetadata
    pins: dict[str, AccountId]
    switch_sequences: dict[str, int]
    active_provider: str | None
    backend_state: Any
    authorize_commit: Callable[[], bool] | None = None
    # a persisted provider rejection of the new active account, read off the loop
    limit_seed: tuple[AccountId, datetime] | None = None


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
    _active_provider: str | None = None
    _switch_sequences: dict[str, int] = field(default_factory=dict)
    _account_state_unknown: bool = False
    _unavailable_accounts: tuple[str, ...] = ()
    # in memory only: when each account the provider rejected for its subscription limit may serve again
    _limit_holds: dict[AccountId, datetime] = field(default_factory=dict)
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
            _active_provider=account_provider(metadata.provider),
            _switch_sequences=dict(metadata.account_switch_sequences),
        )
        # Pins are checked by resolve() for the provider a caller actually uses, so a
        # stale pin for another provider (or a forced-away one) never blocks resume.
        context._refresh_account_availability()
        active = pins.get(context._active_provider) if context._active_provider else None
        if active is not None and (until := context._limit_seed(context.store, active)) is not None:
            context._limit_holds[active] = until
        return context

    @property
    def auth_mode(self) -> str:
        return (
            "api-key"
            if api_key_mode(self._active_provider or self.metadata.provider)
            else "named-account"
        )

    @property
    def switching_unavailable(self) -> str | None:
        if self.auth_mode == "api-key":
            return "this session uses an API key; account switching is unavailable"
        return None

    @property
    def active_provider(self) -> str | None:
        return self._active_provider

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
        if self._active_provider is None:
            return 0
        return self._switch_sequences.get(self._active_provider, 0)

    def _require_pinned(self, account: AccountId) -> None:
        if not self.store.contains(account):
            # The session may not be open (resume), so name a shell command too.
            raise AccountError(
                f"session account {account} no longer exists; log in again with "
                f"`zeta accounts login {account.provider} {account.name}`, "
                "or choose another with /accounts in an open session"
            )

    def resolve(self, provider: str, *, recorder: ObservationRecorder | None = None) -> AccountId:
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

        canonical = account_provider(provider)
        if canonical is None:
            raise ValueError("provider does not use a named account")
        if api_key_mode(provider):
            raise ValueError("API-key authentication does not use a named account")
        selected = self._pins.get(canonical)
        if selected is not None:
            if not self._frozen:
                self._require_pinned(selected)
            return observed(selected, pinned_before=True, pinned_after=True)
        if self._frozen:
            raise AccountError(
                f"child account snapshot has no {canonical} account; start a new child"
            )
        selected = self.store.resolve_account(provider)
        if self.store.contains(selected):
            with self.store.pin_guard({canonical: selected}):
                assert self.manager is not None
                self.manager.record_account_selection(
                    self.metadata, selected, boundary=0
                )
                self._pins[canonical] = selected
        return observed(selected, pinned_before=False, pinned_after=canonical in self._pins)

    def require_active_available(self, provider: str, *, recorder: ObservationRecorder | None = None) -> None:
        canonical = account_provider(provider)
        if canonical is None or api_key_mode(provider):
            return
        selected = self.resolve(canonical, recorder=recorder)
        if self.store.contains(selected):
            self.store.require_available(selected)

    def backend_kwargs(self, provider: str, *, recorder: ObservationRecorder | None = None) -> dict[str, object]:
        result: dict[str, object] = {"home": self.home}
        canonical = account_provider(provider)
        if canonical is not None and not api_key_mode(provider):
            self.resolve(provider, recorder=recorder)
            if self.account_runtime is not None:
                result["account_runtime"] = self.account_runtime
            if (account := self._pins.get(canonical)) is not None:
                result["account"] = account
        return result

    def transition_active(self) -> bool:
        return self._switch_lock.locked()

    def snapshot(self) -> dict[str, AccountId]:
        return dict(self._pins)

    def status_snapshot(self, *, held: bool = False) -> list[AccountStatus]:
        """Read cached usage off-loop; never resolve new pins or refresh remotely."""
        if self._account_state_unknown:
            return []
        try:
            pins = self.snapshot()
            if self._frozen:
                providers = (self._active_provider,) if self._active_provider else ()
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
        if canonical is None or api_key_mode(canonical) or self._account_state_unknown:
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
        selected = self.snapshot()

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

    def child_snapshot(self, provider: str | None, *, spread: bool = False) -> SessionAccountContext:
        """Freeze a child's pins; ``spread`` moves its provider to the account with most headroom."""
        needed = {"codex"}
        canonical = account_provider(provider or "")
        if canonical is not None:
            needed.add(canonical)
        child_pins = self.snapshot()
        for name in needed:
            source = "claude" if name == "anthropic" else name
            if not api_key_mode(source):
                child_pins[name] = self.resolve(source)
        if spread and canonical in child_pins:
            child_pins[canonical] = self._most_headroom(child_pins[canonical])
        return SessionAccountContext(
            self.home,
            self.store,
            None,
            self.metadata,
            child_pins,
            account_runtime=self.account_runtime,
            _frozen=True,
            _active_provider=canonical,
            _switch_sequences=dict(self._switch_sequences),
            _unavailable_accounts=self._unavailable_accounts,
        )

    def _most_headroom(self, current: AccountId) -> AccountId:
        """Cached usage only, never the network; unknown usage keeps ``current``."""
        try:
            chosen = pick_child_account(
                current, self.store.list_display(), datetime.now(UTC),
                default=self.store.default(current.provider),
            )
            if chosen is None or chosen == current:
                return current
            # the same crash recovery the default gets; a busy or broken pick keeps current
            return self.store.resolve_account(chosen.provider, chosen)
        except (AccountError, OSError, ValueError):
            return current

    def restore_child_snapshot(self, provider: str, pins: dict[str, str]) -> SessionAccountContext:
        canonical = account_provider(provider)
        context = SessionAccountContext(
            self.home, self.store, None, self.metadata,
            account_runtime=self.account_runtime,
            _frozen=True, _active_provider=canonical,
        )
        if canonical is not None and canonical in pins:
            account = AccountId(*pins[canonical].split(":", 1))
            context._pins[canonical] = account
            if not api_key_mode(canonical):
                context._require_pinned(account)
        # Auxiliary accounts are useful but must not prevent the saved model from running.
        for name, value in pins.items():
            if name == canonical:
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
        def prepare(metadata: SessionMetadata) -> SessionMetadata:
            if self.switching_unavailable is not None:
                raise AccountError(self.switching_unavailable)
            if self._frozen:
                raise AccountError("child account snapshots cannot be changed")
            if not self.store.contains(account):
                raise AccountError(f"account {account} does not exist; use /accounts")
            self.store.require_available(account)
            assert self.manager is not None
            return self.manager._apply_account_selection(
                metadata, account, boundary=boundary, switched=True
            )

        active_provider = account_provider(provider)

        def backend_for_metadata(metadata: SessionMetadata) -> Any:
            selected = metadata.selected_accounts.get(account.provider)
            if account_provider(metadata.provider) != account.provider:
                if account_provider(metadata.provider) == self._active_provider:
                    return None
                raise AccountError("disk provider changed during account switch")
            if selected is None:
                raise AccountError("disk account selection is missing")
            return build_backend(AccountId(*selected.split(":", 1)))

        await self._switch(
            loop,
            prepare=prepare,
            build_backend=backend_for_metadata,
            active_provider=active_provider,
            authorize_commit=authorize_commit,
        )

    async def switch_model(
        self,
        loop: Any,
        *,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
        authorize_commit: Callable[[], bool] | None = None,
    ) -> SessionMetadata:
        """Switch settings; authorize_commit, if supplied, runs under the metadata lock off-loop."""
        return await self._switch(
            loop,
            prepare=prepare,
            build_backend=build_backend,
            active_provider=None,
            authorize_model_commit=authorize_commit,
        )

    async def _switch(
        self,
        loop: Any,
        *,
        prepare: Callable[[SessionMetadata], SessionMetadata],
        build_backend: Callable[[SessionMetadata], Any],
        active_provider: str | None,
        authorize_commit: Callable[[], bool] | None = None,
        authorize_model_commit: Callable[[], bool] | None = None,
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
                active_provider,
            )
            if authorize_commit is not None and not authorize_commit():
                backend = getattr(new.backend_state, "backend", new.backend_state)
                if backend is not loop.backend and is_owned_completion_backend(backend):
                    await loop.close_backend(backend, stage="replacement_failure")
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
            provider: account
            for provider, account in new.pins.items()
            if provider == new.active_provider
            or previous_pins.get(provider) != str(account)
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
        active_provider: str | None,
    ) -> _PreparedAccountState:
        previous = copy.deepcopy(self.metadata)
        metadata = prepare(copy.deepcopy(previous))
        return self._prepare_from_metadata(
            loop, previous, metadata, build_backend, active_provider
        )

    def _prepare_from_metadata(
        self,
        loop: Any,
        previous: SessionMetadata,
        metadata: SessionMetadata,
        build_backend: Callable[[SessionMetadata], Any],
        active_provider: str | None,
    ) -> _PreparedAccountState:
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
        backend_state = (
            loop.current_backend_state()
            if backend is None
            else loop.prepare_backend_state(backend)
        )
        if hasattr(backend_state, "token_budget"):
            backend_state = replace(
                backend_state, token_budget=metadata.compaction_budget
            )
        pins = {
            provider: AccountId(*value.split(":", 1))
            for provider, value in metadata.selected_accounts.items()
        }
        active_provider = (
            active_provider
            if active_provider is not None
            else account_provider(metadata.provider)
        )
        active = pins.get(active_provider) if active_provider is not None else None
        until = self._limit_seed(self.store, active) if active is not None else None
        return _PreparedAccountState(
            previous,
            metadata,
            pins,
            dict(metadata.account_switch_sequences),
            active_provider,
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
            account_provider(metadata.provider),
            state.backend_state,
            limit_seed=state.limit_seed,
        )

    def _apply(self, loop: Any, state: _PreparedAccountState) -> Any:
        for name in self.metadata.__slots__:
            setattr(self.metadata, name, getattr(state.metadata, name))
        previous_account = self._pins.get(self._active_provider) if self._active_provider else None
        self._pins = state.pins
        self._switch_sequences = state.switch_sequences
        self._active_provider = state.active_provider
        # seed only a newly active account: a model switch on the same account must not
        # revive a hold that a later success already cleared
        if state.limit_seed is not None and state.limit_seed[0] != previous_account:
            account, until = state.limit_seed
            self._limit_holds[account] = max(until, self._limit_holds.get(account, until))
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
                account = state.pins.get(state.active_provider) if state.active_provider is not None else None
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

        def recover(
            directory_fd: int,
        ) -> tuple[None, Callable[[], Any], Any]:
            assert self.manager is not None
            metadata = self.manager._read(
                previous.session_id, directory_fd=directory_fd
            )
            # Backend preparation may probe Ollama; only publication belongs on the loop.
            state = self._prepare_from_metadata(
                loop, previous, metadata, build_backend, None
            )
            backend = getattr(state.backend_state, "backend", state.backend_state)
            discard = (
                backend
                if backend is not loop.backend and is_owned_completion_backend(backend)
                else None
            )
            return None, lambda: self._apply(loop, state), discard

        await self._run_locked_apply(loop, build_backend, recover)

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
        return event

    def rate_limit_account(self, credentials: object) -> AccountId | None:
        """The account a rate limit on ``credentials`` can hold for the notification gate, or None:
        the active pin, never in api-key mode."""
        account = credentials.account if isinstance(credentials, AccountCredentials) else None
        if account is None or api_key_mode(account.provider) or self._active_provider is None:
            return None
        return account if self._pins.get(self._active_provider) == account else None

    def record_rate_limit(self, account: AccountId, retry_after: float) -> datetime:
        """Hold ``account`` until its Retry-After, in memory only; return the release time."""
        until = datetime.now(UTC) + timedelta(seconds=retry_after)
        until = max(until, self._limit_holds.get(account, until))
        self._limit_holds[account] = until
        return until

    def held_until(self, now: datetime) -> datetime | None:
        """When the active account may serve again after a rate- or subscription-limit rejection, or None."""
        account = self._pins.get(self._active_provider) if self._active_provider else None
        until = self._limit_holds.get(account) if account is not None else None
        return until if until is not None and until > now else None

    def clear_limit_hold(self, account: AccountId) -> bool:
        """The account served a request; return whether it was held. Memory only."""
        self.store.extra_usage_rejections.clear(account)
        return self._limit_holds.pop(account, None) is not None

    @staticmethod
    def _limit_seed(store: AccountStore, account: AccountId) -> datetime | None:
        """A persisted provider rejection still in force; a polled 100% window is not proof."""
        now = datetime.now(UTC)
        state = read_usage(store, account, now=now)
        if state.snapshot is None or state.snapshot.source != "provider_error":
            return None
        return state.exhausted_until(now)

    def _subscription_limit_event(self, failure: object) -> dict[str, object] | None:
        provider = self._active_provider
        if provider is None or api_key_mode(provider):
            return None
        try:
            account = self.resolve(provider)
        except AccountError:
            # A forced resume runs another provider until its first success; a stale
            # pin of the stored provider must not replace that provider's own error.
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
        record_usage_snapshot(self.store, account, state.snapshot, now)
        alternatives = recovery_alternatives(account, self.store.list_display(), now)
        return limit.recovery_event(frozen=self._frozen, alternatives=alternatives)
