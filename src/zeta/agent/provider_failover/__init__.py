"""Move one held native child to another account of its provider, or else to the
next model in its model class on another provider, once.

``HoldWake`` triggers an attempt on the first subscription hold of an episode; this
module owns the steps. An account move keeps the model and records no
``provider_switch``, so it never blocks a later provider switch. The marker commit
(S3) is the truth: the lifecycle write (S4) follows it, and restart reconciliation
repairs a lifecycle that missed it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, NamedTuple

from ...accounts.session import SessionAccountContext, account_provider, api_key_mode
from ...accounts.status import AccountStatus, failover_target_blocked
from ...accounts.store import AccountError
from ...core.child_lifecycle import SWITCH_REASONS
from ...core.store._async_writes import (
    _RecordProviderSwitchCommand,
    _SwitchChildModelCommand,
)
from ...media.image_policy import image_policy_for_provider
from ...models.catalog import provider_for_model
from ...models.classes import (
    DEFAULT_MODEL_CLASS,
    next_model_for_other_provider,
    resolve_model_class,
)
from ...protocol.types import is_owned_completion_backend
from ...runtime.backend_state import PreparedBackendState
from ...runtime.offload import await_joined_offload
from ..child_context import _child_model_and_budget, resolve_child_backend

if TYPE_CHECKING:
    from ...core.store import ConversationStore
    from ...runtime.loop import AgentLoop

logger = logging.getLogger(__name__)

MAX_SWITCH_DETAIL = 160
_PROVIDER_LABELS = {"anthropic": "claude", "codex": "codex"}


def _named_provider(model: str) -> str | None:
    """A subscription provider; OpenAI endpoint accounts never take part in failover."""
    try:
        provider = account_provider(provider_for_model(model))
    except ValueError:
        return None
    return provider if provider in _PROVIDER_LABELS else None


@dataclass(frozen=True, slots=True)
class SwitchOutcome:
    record: dict[str, str | None]
    note: str
    accounts: SessionAccountContext | None = None
    retired: Any = None

    @property
    def continues(self) -> bool:
        """The child left the held account: it switched provider or moved account."""
        return self.record["state"] in ("switched", "moved")


def _bounded(text: str) -> str:
    return text if len(text) <= MAX_SWITCH_DETAIL else text[: MAX_SWITCH_DETAIL - 1] + "…"


class _Refusal(NamedTuple):
    """Why this hold does not switch; the note ends the hold text."""

    reason: str
    note: str
    detail: str | None = None


def _failed(error: object) -> _Refusal:
    detail = _bounded(str(error) or type(error).__name__)
    return _Refusal("switch_failed", f"the switch failed ({detail}); this child waits for its reset.", detail)


_WAITS = "it waits and retries on its pinned account."


class ChildFailover:
    """Run S1-S5 of one child's account move or provider switch; ``HoldWake`` runs the notice and close."""

    def __init__(
        self, parent: AgentLoop, child: AgentLoop, preset_name: str, run_id: str,
        child_store: ConversationStore,
    ) -> None:
        self._parent = parent
        self._child = child
        self._preset_name = preset_name
        self._run_id = run_id
        self._store = child_store
        # S5's in-memory state: a failed S4 write never allows a second provider switch
        self._switched = False

    async def attempt(self, hold: Mapping[str, Any], status: AccountStatus | None) -> SwitchOutcome:
        held = account_provider(str(hold["provider"]))
        from_model = str(getattr(self._child.backend, "model", "") or "unknown")
        pins = self._child.account_context.snapshot() if self._child.account_context is not None else {}
        from_account = hold.get("account") or (str(pins[held]) if held in pins else None)
        # an endpoint names at most one account, and its key must never reach another host
        if held != "openai" and status is not None and status["usable_alternatives"] > 0:
            # same model, another account of the held provider; a refused move falls through
            moved = await self._commit(from_model, from_model, from_account, move=True)
            if isinstance(moved, SwitchOutcome):
                return moved
        step = self._refusal(held, status, from_model)
        if isinstance(step, str):
            step = await self._commit(step, from_model, from_account, move=False)
        if isinstance(step, SwitchOutcome):
            return step
        assert step.reason in SWITCH_REASONS
        return SwitchOutcome({
            "state": "not_switched", "reason": step.reason, "from_model": from_model,
            "from_account": from_account, "to_model": None, "to_account": None, "detail": step.detail,
        }, f"No provider switch: {step.note}")

    def _refusal(
        self, held: str | None, status: AccountStatus | None, from_model: str | None = None,
    ) -> str | _Refusal:
        """The target model, or why this hold does not switch; reads memory only."""
        if held == "openai":
            return _Refusal("pinned", f"OpenAI endpoint accounts never move or switch provider; {_WAITS}")
        recorded = (self._store.agent_lifecycle() or {}).get("provider_switch")
        if self._switched or isinstance(recorded, dict) and recorded.get("state") != "pinned":
            return _Refusal("already_switched", f"this child already switched provider once; {_WAITS}")
        if isinstance(recorded, dict):
            return _Refusal("pinned", f"this child is pinned to its model; {_WAITS}")
        if status is None:
            return _failed("account state unknown")
        try:
            preset = self._parent.tool_registry.agent_catalog.find(self._preset_name)
        except ValueError:
            preset = None
        if preset is not None and preset.model_class is None and preset.model is not None:
            return _Refusal(
                "no_target_model",
                f"the {self._preset_name} profile names a single model; this child waits for its reset.",
            )
        class_name = (
            preset.model_class
            if preset is not None and preset.model_class is not None
            else DEFAULT_MODEL_CLASS
        )
        models = resolve_model_class(
            class_name,
            getattr(self._parent.tool_registry, "model_classes", None),
            on_successor=getattr(self._parent, "show_model_notice", None),
        )
        target = next_model_for_other_provider(
            models,
            current_model=from_model,
            held_provider=held,
            provider_of=_named_provider,
        )
        if target is None:
            return _Refusal(
                "no_target_model",
                f"model class {class_name!r} has no model on another provider; this child waits for its reset.",
            )
        return target

    async def _commit(
        self, target: str, from_model: str, from_account: str | None, *, move: bool,
    ) -> SwitchOutcome | _Refusal:
        """S1-S5; a refusal before S4 leaves the child exactly as it was."""
        found = await self._account_for(provider_for_model(target), target)  # S1
        if isinstance(found, _Refusal):
            return found
        context, account = found
        if move and str(account) == from_account:
            return _Refusal("target_account_held", "no other account of this provider has headroom.")
        backend = await self._build(target, context)  # S2
        if isinstance(backend, _Refusal):
            return backend
        target_pins = {name: str(pin) for name, pin in context.snapshot().items()}
        refused = await self._point_marker(backend, target, target_pins, from_model)  # S3
        if refused is not None:
            return refused
        record: dict[str, str | None] = {
            "state": "moved" if move else "switched", "reason": "subscription_limit", "from_model": from_model,
            "from_account": from_account, "to_model": target, "to_account": str(account), "detail": None,
        }
        # S4: the durable lifecycle follows the marker; memory never stays behind disk.
        # A move writes the new pins only: provider_switch keeps its record (or absence).
        write = _RecordProviderSwitchCommand(
            model=target, selected_accounts=target_pins,
            record=None if move else {**record, "at": datetime.now(UTC).isoformat()},
            current_step=f"moved to {account} after subscription limit" if move
            else f"switched to {target} after subscription limit",
        )
        try:
            await self._store._commit_storage_command(write)
        except asyncio.CancelledError:
            self._swap(backend, context, target, move=move)
            raise
        except Exception:
            logger.exception("could not record the account change of child %s", self._run_id)
        retired = self._swap(backend, context, target, move=move)  # S5: no await
        return SwitchOutcome(record, "", accounts=context, retired=retired)

    async def _account_for(self, provider: str, target: str) -> tuple[SessionAccountContext, Any] | _Refusal:
        """S1: the target provider's account with the most cached headroom that lists ``target``, off-loop."""
        label = _PROVIDER_LABELS[account_provider(provider) or ""]
        try:
            context, account, problem = await await_joined_offload(self._target_account, provider, target)
        except Exception as exc:  # noqa: BLE001 - an account read failure keeps the hold
            return _failed(exc)
        if problem == "no_target_account":
            return _Refusal(problem, f"the parent has no {label} account; this child waits for its reset.")
        if problem == "target_account_held":
            return _Refusal(problem, f"the {label} account {account} is also at its limit; this child waits for its reset.")
        assert context is not None and account is not None
        return context, account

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
        except Exception as exc:  # noqa: BLE001 - a failed build keeps the hold
            return _failed(exc)
        if error is not None or backend is None:
            await self._close_built(backend)
            return _failed(getattr(error, "detail", None) or error or "no backend")
        return backend

    async def _point_marker(
        self, backend: Any, target: str, pins: dict[str, str], from_model: str,
    ) -> _Refusal | None:
        """S3: the marker names the target (compare-and-set); a restart resumes there."""
        # The marker follows adoption; ``_parent`` stays only the source of inherited settings.
        marker_store = self._parent._background_owner.parent_store(self._run_id, self._parent.store)
        marker = marker_store.agent_children().get(self._run_id)
        if marker is None or "resume" not in marker:
            return None
        command = _SwitchChildModelCommand(
            run_id=self._run_id, expected=(str(getattr(self._child.backend, "provider", "")), from_model),
            provider=backend.provider, model=target, pins=pins,
        )
        try:
            await marker_store._commit_storage_command(command)
        except asyncio.CancelledError:
            await self._close_built(backend)
            raise
        except Exception as exc:  # noqa: BLE001 - a refused commit keeps the hold
            await self._close_built(backend)
            return _failed(exc)
        return None

    async def close_retired(self, retired: Any) -> None:
        if retired is not None:
            await self._child.close_backend(retired, stage="provider_switch")

    def _target_account(self, provider: str, target: str) -> tuple[SessionAccountContext | None, Any, str | None]:
        parent_accounts = self._parent.account_context
        canonical = account_provider(provider)
        try:
            # a nested parent's frozen context raises when it never pinned this provider
            context = parent_accounts.child_snapshot(provider, target, spread=True)
            account = context.snapshot().get(canonical or "")
            if api_key_mode(provider) or account is None:
                return None, None, "no_target_account"
            context.store.require_available(account)
            # a pick of None keeps the parent pin; that pin can be spent, rejected, or share a spent login
            if failover_target_blocked(context.store.list_display(), account, datetime.now(UTC)):
                return None, account, "target_account_held"
        except (AccountError, OSError, ValueError):
            return None, None, "no_target_account"
        return context, account, None

    async def _close_built(self, backend: Any) -> None:
        if backend is not None and backend is not self._parent.backend and is_owned_completion_backend(backend):
            await self._parent.close_backend(backend, stage="child_construction")

    def _swap(self, backend: Any, context: SessionAccountContext, model: str, *, move: bool) -> Any:
        _model, budget = _child_model_and_budget(self._parent, backend, backend.provider, model)
        retired = self._child.apply_backend_state(PreparedBackendState(backend, budget))
        self._switched = self._switched or not move
        self._child.account_context = self._child.tool_registry.account_context = context
        self._child.tool_registry.image_policy = image_policy_for_provider(backend.provider)
        owner = getattr(self._child, "_child_run_owner", None)
        if owner is not None and owner.provider_recovery_enabled:
            owner.bind_provider_recovery(backend)
        return retired


async def reconcile_after_restart(store: ConversationStore, saved: Mapping[str, Any]) -> None:
    """Record a switch whose marker commit landed but whose lifecycle write did not."""
    lifecycle = store.agent_lifecycle()
    if lifecycle is None or "provider_switch" in lifecycle or lifecycle.get("model") in (None, saved["model"]):
        return
    record = {
        "state": "switched", "reason": "recovered", "from_model": str(lifecycle["model"]),
        "to_model": str(saved["model"]), "at": datetime.now(UTC).isoformat(),
    }
    await store._commit_storage_command(_RecordProviderSwitchCommand(
        model=saved["model"], selected_accounts=dict(saved["selected_accounts"]), record=record,
    ))
