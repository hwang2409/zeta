"""Continuous failover of one native child (ZETA-630 S3).

A child held at a subscription limit, refused for a limit, a lost login, or an
unavailable model asks the machine-wide pool for the next account (``engine``):
the same model on another account, then the next model of its class. The child
keeps its conversation and worktree; there is no once-only rule. Each commit runs
S1-S5: build the target's pins (S1) and backend (S2), point the parent's resume
marker at it (S3, compare-and-set), record the lifecycle (S4), and swap the
backend (S5, no await). The marker is the truth: the lifecycle follows it, and
restart reconciliation repairs a lifecycle that missed it. A refused commit
excludes that target and decides again.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ...accounts.pins import account_provider
from ...accounts.pool import pool_wake_stamp
from ...accounts.pool_alert import class_exhausted
from ...accounts.registry import AccountId
from ...accounts.session import SessionAccountContext, api_key_mode
from ...accounts.store import AccountError
from ...core.child_lifecycle import SWITCH_REASONS
from ...core.store._async_writes import (
    _RecordProviderSwitchCommand,
    _SwitchChildModelCommand,
)
from ...media.image_policy import image_policy_for_provider
from ...models.catalog import provider_for_model
from ...models.classes import DEFAULT_MODEL_CLASS, resolve_model_class
from ...protocol.types import StreamEvent, StreamEventType, is_owned_completion_backend
from ...runtime.backend_state import PreparedBackendState
from ...runtime.offload import await_joined_offload
from ...storage_format import StorageFeature
from ..child_context import _child_model_and_budget, resolve_child_backend
from .engine import (
    FLAP_GUARD_SECONDS,
    Cause,
    Exhausted,
    Move,
    Step,
    Switch,
    class_walk,
    decide,
    plan,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from ...accounts.pool import Choice
    from ...accounts.store import AccountStore
    from ...core.store import ConversationStore
    from ...runtime.loop import AgentLoop

logger = logging.getLogger(__name__)

MAX_SWITCH_DETAIL = 160
# commit refusals in one Deciding pass before the child keeps waiting
MAX_COMMIT_REFUSALS = 4
# a waiting child with no known reset decides again after this long
MAX_WAIT_SECONDS = 3600.0
WAIT_POLL_SECONDS = 5.0
_FAILOVER_PROVIDERS = frozenset({"anthropic", "codex"})
CAUSE_TEXT = {
    "usage_limit": "usage limit", "account_limit": "account limit",
    "login_required": "login required", "model_unavailable": "model unavailable",
}


@dataclass(frozen=True, slots=True)
class SwitchOutcome:
    record: dict[str, str | None]
    note: str = ""

    @property
    def continues(self) -> bool:
        """The child runs again: on another account or model, or on its own account once eligible."""
        return self.record["state"] in ("switched", "moved", "resumed")


def _bounded(text: str) -> str:
    return text if len(text) <= MAX_SWITCH_DETAIL else text[: MAX_SWITCH_DETAIL - 1] + "…"


class _Refused(Exception):
    """One commit step refused; the target is excluded and Deciding runs again."""


class ChildFailover:
    """Decide and commit one child's account move or model switch, as often as it is held."""

    def __init__(
        self, parent: AgentLoop, child: AgentLoop, preset_name: str, run_id: str,
        child_store: ConversationStore,
    ) -> None:
        self._parent = parent
        self._child = child
        self._preset_name = preset_name
        self._run_id = run_id
        self._store = child_store
        # accounts this child left, with when: the flap guard
        self._left: dict[AccountId, float] = {}

    @property
    def accounts(self) -> SessionAccountContext | None:
        return self._child.account_context

    @property
    def provider(self) -> str | None:
        return _failover_provider(str(getattr(self._child.backend, "model", "") or ""))

    def waits(self) -> bool:
        """Whether a refused child with no target may wait for the pool; off the event loop."""
        context = self._parent.account_context
        try:
            # the waiting notice's login and model reasons are stored at ACCOUNT_FAILOVER
            return context is not None and context.store.pool.enabled(StorageFeature.ACCOUNT_FAILOVER)
        except (AccountError, OSError, ValueError):
            return False

    async def wait_bound(self) -> tuple[float, bool]:
        context = self._parent.account_context
        assert context is not None
        return await pool_wait_bound(context.store, self._left)

    def wake_stamp(self) -> object:
        """The pool's wake stamp, taken before a Deciding pass so no wake after it is missed."""
        context = self._parent.account_context
        return None if context is None else pool_wake_stamp(context.store.home)

    async def wait_for_pool(self, deadline: float, stamp: object) -> None:
        """Wait until the pool's wake stamp leaves ``stamp`` or ``deadline``; one stat per poll on the loop."""
        context = self._parent.account_context
        assert context is not None
        await wait_for_pool(context.store.home, deadline, stamp)

    def held_account(self) -> AccountId | None:
        """The child's pinned account for its current model's provider."""
        provider = _failover_provider(str(getattr(self._child.backend, "model", "") or ""))
        context = self._child.account_context
        pin = context.snapshot().get(provider or "") if context is not None else None
        return AccountId(*str(pin).split(":", 1)) if pin is not None else None

    async def attempt(
        self, cause: Cause, held: AccountId | None, *, exclude_held: bool = True,
    ) -> SwitchOutcome | None:
        """Run Deciding and commit its target; None when this child never fails over (endpoint accounts)."""
        from_model = str(getattr(self._child.backend, "model", "") or "")
        provider = _failover_provider(from_model)
        if provider is None:
            return None
        held = held if held is not None else self.held_account()
        if self._parent.account_context is None:
            return None
        store = self._parent.account_context.store
        if cause == "login_required" and held is not None and exclude_held:
            # only the refusal itself: a waiting child's retry must not hide a newer login
            store.pool.marks.logged_out(held)
        class_name, walk = self._walk(from_model)
        base: dict[str, str | None] = {
            "reason": cause, "class": class_name, "from_model": from_model,
            "from_account": None if held is None else str(held),
        }
        failed: set[AccountId] = set()
        detail = None
        for _ in range(MAX_COMMIT_REFUSALS):
            step = await await_joined_offload(
                self._decide, store, cause, walk, held, provider, from_model, frozenset(failed), exclude_held,
            )
            if isinstance(step, Exhausted) and detail is not None:
                break
            if isinstance(step, Exhausted):
                # S6: the one host-wide attention item for the spent accounts (idempotent per episode)
                await await_joined_offload(class_exhausted, store, self._parent.store.session_dir, class_name or from_model, walk)
                return self._not_switched(
                    base, "exhausted", f"no account has room for any model of {class_name or from_model}; "
                    "this child waits for a reset or a login.",
                )
            if step.account == held and step.model == from_model:
                return SwitchOutcome({**base, "state": "resumed", "to_model": from_model, "to_account": str(held)})
            try:
                return await self._commit(step, base, held)
            except _Refused as refused:
                failed.add(step.account)
                detail = _bounded(str(refused))
        return self._not_switched(base, "switch_failed", f"the switch failed ({detail}); this child waits.", detail)

    @staticmethod
    def _not_switched(
        base: Mapping[str, str | None], reason: str, note: str, detail: str | None = None,
    ) -> SwitchOutcome:
        assert reason in SWITCH_REASONS
        return SwitchOutcome({
            **base, "state": "not_switched", "reason": reason, "to_model": None, "to_account": None, "detail": detail,
        }, f"No account switch: {note}")

    def _walk(self, from_model: str) -> tuple[str | None, tuple[str, ...]]:
        """The class name and the models to try; a single-model profile moves accounts only."""
        try:
            preset = self._parent.tool_registry.agent_catalog.find(self._preset_name)
        except ValueError:
            preset = None
        if preset is not None and preset.model_class is None and preset.model is not None:
            return None, (from_model,)
        class_name = preset.model_class if preset is not None and preset.model_class is not None else DEFAULT_MODEL_CLASS
        models = resolve_model_class(
            class_name,
            getattr(self._parent.tool_registry, "model_classes", None),
            on_successor=getattr(self._parent, "show_model_notice", None),
        )
        # an API-key provider is billed per token: failover never moves a child onto it
        models = tuple(model for model in models if model == from_model or not _api_key_target(model))
        return class_name, class_walk(models, from_model)

    def _decide(
        self, store: AccountStore, cause: Cause, walk: tuple[str, ...], held: AccountId | None, provider: str,
        from_model: str, failed: frozenset[AccountId], exclude_held: bool,
    ) -> Step:
        return deciding(store, cause, walk, held, provider, from_model, failed, exclude_held, self._left)

    async def _commit(
        self, step: Move | Switch, base: Mapping[str, str | None], held: AccountId | None,
    ) -> SwitchOutcome:
        """S1-S5; a refusal before S4 leaves the child exactly as it was."""
        move = isinstance(step, Move)
        context = await self._context_for(step)  # S1
        backend = await self._build(step.model, context)  # S2
        pins = {name: str(pin) for name, pin in context.snapshot().items()}
        await self._point_marker(backend, step.model, pins, str(base["from_model"]))  # S3
        record: dict[str, str | None] = {
            **base, "state": "moved" if move else "switched",
            "to_model": step.model, "to_account": str(step.account), "detail": None,
        }
        cause = CAUSE_TEXT.get(str(base["reason"]), str(base["reason"]))
        # S4: the durable lifecycle follows the marker; memory never stays behind disk.
        write = _RecordProviderSwitchCommand(
            model=step.model, selected_accounts=pins,
            record={**record, "at": datetime.now(UTC).isoformat()},
            current_step=f"moved to {step.account} after {cause}" if move
            else f"switched to {step.model} on {step.account} after {cause}",
        )
        try:
            await self._store._commit_storage_command(write)
        except asyncio.CancelledError:
            # the marker already names the target: finish S5 and close the backend it left
            retired = self._swap(backend, context, step.model)
            if held is not None:
                self._left[held] = time.time()
            if retired is not None:
                await asyncio.shield(self._child.close_backend(retired, stage="provider_switch"))
            raise
        except Exception:
            logger.exception("could not record the account change of child %s", self._run_id)
        retired = self._swap(backend, context, step.model)  # S5: no await
        if held is not None:
            self._left[held] = time.time()
        self._child._publish_background_event(StreamEvent(StreamEventType.ACCOUNT_FAILOVER, data={
            "agent_instance_id": self._run_id, "cause": str(base["reason"]), "class": base["class"],
            "from_account": base["from_account"], "to_account": str(step.account),
            "from_model": str(base["from_model"]), "to_model": step.model,
        }))
        if retired is not None:
            await self._child.close_backend(retired, stage="provider_switch")
        return SwitchOutcome(record)

    async def _context_for(self, step: Move | Switch) -> SessionAccountContext:
        parent_accounts = self._parent.account_context
        provider = provider_for_model(step.model)

        def snapshot() -> SessionAccountContext:
            # a nested parent's frozen context raises when it never pinned this provider
            return parent_accounts.child_snapshot(provider, step.model, account=step.account)

        try:
            return await await_joined_offload(snapshot)
        except (AccountError, OSError, ValueError) as exc:
            raise _Refused(str(exc) or type(exc).__name__) from exc

    async def _build(self, target: str, context: SessionAccountContext) -> Any:
        """S2: build the target backend under the target pins; a cancel closes what was built."""
        built: list[Any] = []

        def build() -> tuple[Any, Any]:
            result = resolve_child_backend(self._parent, target, pinned_context=context)
            built.append(result[0])
            return result

        try:
            backend, error = await await_joined_offload(build)
        except asyncio.CancelledError:
            await self._close_built(built[0] if built else None)
            raise
        except Exception as exc:
            raise _Refused(str(exc) or type(exc).__name__) from exc
        if error is not None or backend is None:
            await self._close_built(backend)
            raise _Refused(str(getattr(error, "detail", None) or error or "no backend"))
        return backend

    async def _point_marker(self, backend: Any, target: str, pins: dict[str, str], from_model: str) -> None:
        """S3: the marker names the target (compare-and-set); a restart resumes there."""
        # The marker follows adoption; ``_parent`` stays only the source of inherited settings.
        marker_store = self._parent._background_owner.parent_store(self._run_id, self._parent.store)
        marker = marker_store.agent_children().get(self._run_id)
        if marker is None or "resume" not in marker:
            return
        command = _SwitchChildModelCommand(
            run_id=self._run_id, expected=(str(getattr(self._child.backend, "provider", "")), from_model),
            provider=backend.provider, model=target, pins=pins,
        )
        try:
            await marker_store._commit_storage_command(command)
        except asyncio.CancelledError:
            await self._close_built(backend)
            raise
        except Exception as exc:
            await self._close_built(backend)
            raise _Refused(str(exc) or type(exc).__name__) from exc

    async def _close_built(self, backend: Any) -> None:
        if backend is not None and backend is not self._parent.backend and is_owned_completion_backend(backend):
            await self._parent.close_backend(backend, stage="child_construction")

    def _swap(self, backend: Any, context: SessionAccountContext, model: str) -> Any:
        _model, budget = _child_model_and_budget(self._parent, backend, backend.provider, model)
        retired = self._child.apply_backend_state(PreparedBackendState(backend, budget))
        self._child.account_context = self._child.tool_registry.account_context = context
        self._child.tool_registry.image_policy = image_policy_for_provider(backend.provider)
        owner = getattr(self._child, "_child_run_owner", None)
        if owner is not None and owner.provider_recovery_enabled:
            owner.bind_provider_recovery(backend)
        return retired


async def pool_wait_bound(store: AccountStore, left: Mapping[AccountId, float]) -> tuple[float, bool]:
    """When a waiting session decides again: the earliest pool mark or flap guard end, else ``MAX_WAIT_SECONDS``.

    The flag says whether that is a known reset (a flap guard's end is only a re-check).
    """
    state = await asyncio.to_thread(store.pool.read)
    now = time.time()
    resets = [mark.until for mark in (state.marks.values() if state is not None else ()) if mark.until > now]
    guards = [at + FLAP_GUARD_SECONDS for at in left.values() if at + FLAP_GUARD_SECONDS > now]
    deadline = min((*resets, *guards), default=now + MAX_WAIT_SECONDS)
    return deadline, deadline in resets


async def wait_for_pool(home: Path, deadline: float, stamp: object) -> None:
    """Wait until the pool's wake stamp leaves ``stamp`` or ``deadline``; one stat per poll on the loop."""
    while (left := deadline - time.time()) > 0 and pool_wake_stamp(home) == stamp:
        await asyncio.sleep(min(WAIT_POLL_SECONDS, left))


def deciding(
    store: AccountStore, cause: Cause, walk: tuple[str, ...], held: AccountId | None, provider: str,
    from_model: str, failed: frozenset[AccountId], exclude_held: bool, left: Mapping[AccountId, float],
    preferred: AccountId | None = None,
) -> Step:
    """Deciding, off the event loop: pool files only, never the network.

    ``preferred`` (a root's user choice) is tried first on its own models of the walk while
    the plan allows it; it never stops the walk to the other accounts.
    """
    try:
        current = held or store.default(provider)
    except (AccountError, OSError, ValueError):
        current = None
    if current is None:
        return Exhausted(walk)
    for query in plan(cause, walk, held, left, time.time(), exclude_held=exclude_held):
        excluded = query.exclude | failed
        if preferred is not None and preferred not in excluded:
            models = tuple(model for model in query.models if _failover_provider(model) == preferred.provider)
            try:
                others = frozenset(item.account for item in store.list_display() if item.account != preferred)
            except (AccountError, OSError, ValueError):
                models, others = (), frozenset()
            if models and (choice := _choose(store, models, preferred, excluded | others)) is not None:
                return decide(from_model, choice, walk)
        if (choice := _choose(store, query.models, current, excluded)) is not None:
            return decide(from_model, choice, walk)
    return Exhausted(walk)


def _choose(
    store: AccountStore, models: tuple[str, ...], current: AccountId, exclude: frozenset[AccountId],
) -> Choice | None:
    try:
        return store.pool.choose(models, current, exclude)
    except (AccountError, OSError, ValueError):
        return None


def _api_key_target(model: str) -> bool:
    provider = _failover_provider(model)
    return provider is None or api_key_mode(provider)


def _failover_provider(model: str) -> str | None:
    """A subscription provider; OpenAI endpoint accounts never take part in failover."""
    try:
        provider = account_provider(provider_for_model(model))
    except ValueError:
        return None
    return provider if provider in _FAILOVER_PROVIDERS else None


async def reconcile_after_restart(store: ConversationStore, saved: Mapping[str, Any]) -> None:
    """Record a switch whose marker commit landed but whose lifecycle write did not.

    A child can switch many times, so an older ``provider_switch`` record does not
    mean this switch was recorded: only the model and the pinned accounts decide (a
    move keeps the model).
    """
    lifecycle = store.agent_lifecycle()
    if lifecycle is None or lifecycle.get("model") is None:
        return
    pins = {name: str(pin) for name, pin in saved["selected_accounts"].items()}
    recorded = lifecycle.get("selected_accounts")
    if lifecycle["model"] == saved["model"] and (not isinstance(recorded, dict) or recorded == pins):
        return
    record = {
        "state": "recovered", "reason": "recovered", "from_model": str(lifecycle["model"]),
        "to_model": str(saved["model"]), "at": datetime.now(UTC).isoformat(),
    }
    await store._commit_storage_command(_RecordProviderSwitchCommand(
        model=saved["model"], selected_accounts=pins, record=record,
    ))
