"""Continuous failover of a root session (ZETA-630 S4).

A root (TUI or serve session; resident keeps its backend-owner path) held at a subscription limit, or refused
for a limit, a lost login, or an unavailable model, runs the same Deciding as a
child (``deciding`` over ``AccountPool.choose``, off the event loop) on its own
``SessionAccountContext``: the same model on another account, then its model
class (top-level ``model_class``; none means account moves on its own model only).
A move commits through ``switch_active``, a model change through ``switch_model``,
the paths ``/accounts``, ``/model``, and serve's ``account_switch`` share, so the
session metadata, pins, and backend change together. The account a user chose is
a preference: Deciding tries it first while it has room, and it never blocks a
move. Each commit returns one ``account_failover`` event for the turn stream.
"""

from __future__ import annotations

import logging
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ...accounts.pins import account_pin_key
from ...accounts.pool import pool_wake_stamp
from ...accounts.pool_alert import class_exhausted
from ...accounts.registry import AccountId
from ...models.catalog import provider_for_model
from ...models.classes import resolve_model_class
from ...protocol.types import StreamEvent, StreamEventType
from ...runtime.backend_state import prepare_session_budget
from ...runtime.offload import await_joined_offload
from . import (
    MAX_COMMIT_REFUSALS,
    _api_key_target,
    _failover_provider,
    deciding,
    pool_wait_bound,
    wait_for_pool,
)
from .engine import Cause, Exhausted, Move, Step, class_walk

if TYPE_CHECKING:
    from ...accounts.session import SessionAccountContext
    from ...core.session import SessionMetadata
    from ...runtime.loop import AgentLoop

logger = logging.getLogger(__name__)

# builds a completion backend: (provider, model, *, account, token_budget) -> (backend, model)
type RootBackendBuilder = Callable[..., tuple[Any, str]]


@dataclass(frozen=True, slots=True)
class RootOutcome:
    state: Literal["moved", "switched", "resumed", "exhausted", "switch_failed"]
    event: StreamEvent | None = None

    @property
    def continues(self) -> bool:
        return self.state in ("moved", "switched", "resumed")


class RootFailover:
    """Decide and commit one root session's account move or model switch, as often as it is held."""

    def __init__(
        self, loop: AgentLoop, *, build_backend: RootBackendBuilder, approval_default: Callable[[], str],
        model_class: str | None, model_classes: Mapping[str, tuple[str, ...]],
    ) -> None:
        # weak: the loop owns this; a strong back reference would keep a closed session alive until gc
        self._loop_ref = weakref.ref(loop)
        self._build_backend = build_backend
        self._approval_default = approval_default
        self._class = model_class
        self._classes = model_classes
        # accounts this session left, with when: the flap guard
        self._left: dict[AccountId, float] = {}
        # a committed model switch: a pending ``--resume --model`` override must not be written over it
        self.switched_model = False

    @property
    def _loop(self) -> AgentLoop:
        loop = self._loop_ref()
        assert loop is not None, "root failover outlived its session loop"
        return loop

    @property
    def _context(self) -> SessionAccountContext | None:
        return getattr(self._loop, "account_context", None)

    def wake_stamp(self) -> object:
        context = self._context
        return None if context is None else pool_wake_stamp(context.store.home)

    async def wait_bound(self) -> tuple[float, bool]:
        context = self._context
        assert context is not None
        return await pool_wait_bound(context.store, self._left)

    async def wait_for_pool(self, deadline: float, stamp: object) -> None:
        context = self._context
        assert context is not None
        await wait_for_pool(context.store.home, deadline, stamp)

    def can_wait(self) -> bool:
        """A login can bring the refused account back: it is a pool account, and no model fallback is pending.

        A pending ``model_fallback`` (a model just chosen in serve) owns its refusal: the error restores the model.
        A one-shot run (headless ``-p``) has no user to log in and resume: it ends with the refusal instead.
        """
        context = self._context
        loop = self._loop
        provider = _failover_provider(str(getattr(loop.backend, "model", "") or ""))
        return (
            not loop.one_shot
            and context is not None and provider is not None and context.snapshot().get(provider) is not None
            and context.metadata.model_fallback is None
        )

    async def on_hold(self, account: object) -> StreamEvent | None:
        """Deciding for a new subscription hold on ``account``, or a pool wake in one; the switch event, if any."""
        held = AccountId(*account.split(":", 1)) if isinstance(account, str) and ":" in account else None
        outcome = await self.attempt("usage_limit", held)
        return None if outcome is None else outcome.event

    async def attempt(
        self, cause: Cause, held: AccountId | None = None, *, exclude_held: bool = True,
    ) -> RootOutcome | None:
        """Run Deciding and commit its target; None when this session never fails over (endpoint accounts)."""
        context = self._context
        from_model = str(getattr(self._loop.backend, "model", "") or "")
        provider = _failover_provider(from_model)
        if context is None or provider is None or context.switching_unavailable is not None:
            return None
        held = held if held is not None else context.snapshot().get(provider)
        store = context.store
        if cause == "login_required" and held is not None and exclude_held:
            store.pool.marks.logged_out(held)
        class_name, walk = self._walk(from_model)
        preferred = context.preferred(provider)
        failed: set[AccountId] = set()
        for _ in range(MAX_COMMIT_REFUSALS):
            step = await await_joined_offload(
                deciding, store, cause, walk, held, provider, from_model, frozenset(failed), exclude_held,
                dict(self._left), preferred,
            )
            if isinstance(step, Exhausted):
                # a pending model_fallback (a model just chosen in serve) owns the refusal: serve reverts the model,
                # so no account is spent and no attention item is filed
                if not failed and context.metadata.model_fallback is None:
                    await self._class_exhausted(class_name or from_model, step.models)
                return RootOutcome("switch_failed" if failed else "exhausted")
            if step.account == held and step.model == from_model:
                return RootOutcome("resumed")
            try:
                await self._commit(context, step)
            except Exception as exc:  # noqa: BLE001 - a refused commit excludes the target and decides again
                logger.info("root failover to %s refused: %s", step.account, exc)
                failed.add(step.account)
                continue
            if held is not None:
                self._left[held] = time.time()
            move = isinstance(step, Move)
            return RootOutcome("moved" if move else "switched", StreamEvent(StreamEventType.ACCOUNT_FAILOVER, data={
                "cause": cause, "class": class_name, "from_account": None if held is None else str(held),
                "to_account": str(step.account), "from_model": from_model, "to_model": step.model,
            }))
        return RootOutcome("switch_failed")

    async def _class_exhausted(self, class_name: str, models: tuple[str, ...]) -> None:
        """No account has room for any model of the walk (``class_name``: the class, or the session's model
        when it has none): file or extend the one host-wide attention item for the spent accounts."""
        context = self._context
        if context is None:
            return
        await await_joined_offload(class_exhausted, context.store, self._loop.store.session_dir, class_name, models)

    def _walk(self, from_model: str) -> tuple[str | None, tuple[str, ...]]:
        """The class name and the models to try; with no ``model_class`` only the session's model."""
        if self._class is None:
            return None, (from_model,)
        models = resolve_model_class(self._class, self._classes, on_successor=self._loop.show_model_notice)
        # an API-key provider is billed per token: failover never moves a session onto it
        models = tuple(model for model in models if model == from_model or not _api_key_target(model))
        return self._class, class_walk(models, from_model)

    async def _commit(self, context: SessionAccountContext, step: Step) -> None:
        assert not isinstance(step, Exhausted)
        loop = self._loop
        boundary = loop.store.active_branch_head_sequence()
        if isinstance(step, Move):
            budget = loop.context_assembler.token_budget
            await context.switch_active(
                loop, step.account, boundary=boundary, provider=context.metadata.provider,
                build_backend=lambda selected: self._build(step.model, selected, budget), preference=False,
            )
            return
        provider = provider_for_model(step.model)
        manager = context.manager
        assert manager is not None
        home = context.home

        def prepare(current: SessionMetadata) -> SessionMetadata:
            budget, _, _ = prepare_session_budget(
                home, {}, provider, step.model,
                stored_budget=current.compaction_budget, stored_pin=current.budget_pinned,
            )
            current = manager._apply_session_settings(
                current, model=step.model, approval_mode=current.approval_mode or self._approval_default(),
                budget=budget, provider=provider, model_fallback=current.model_fallback,
            )
            key = account_pin_key(provider, step.model)
            if key is not None and current.selected_accounts.get(key) != str(step.account):
                current = manager._apply_account_selection(
                    current, step.account, boundary=boundary, switched=True, pin_key=key,
                )
            return current

        def build(current: SessionMetadata) -> Any:
            account = context.selected_account(current)
            return self._build(current.model, account, current.compaction_budget)

        await context.switch_model(loop, prepare=prepare, build_backend=build)
        self.switched_model = True

    def _build(self, model: str, account: AccountId | None, budget: int) -> Any:
        backend, _ = self._build_backend(provider_for_model(model), model, account=account, token_budget=budget)
        return backend
