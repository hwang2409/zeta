"""Move one held native child to its profile model on the other provider, once.

``HoldWake`` triggers an attempt on the first subscription hold of an episode; this
module owns the steps. The marker commit (S3) is the truth: the lifecycle write (S4)
follows it, and restart reconciliation repairs a lifecycle that missed it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ...accounts.session import SessionAccountContext, account_provider, api_key_mode
from ...accounts.status import AccountStatus
from ...accounts.store import AccountError
from ...accounts.usage import read_usage
from ...core.store._async_writes import (
    _RecordProviderSwitchCommand,
    _SwitchChildModelCommand,
)
from ...media.image_policy import image_policy_for_provider
from ...models.catalog import provider_for_model
from ...protocol.types import is_owned_completion_backend
from ...runtime.backend_state import PreparedBackendState
from ...runtime.offload import await_joined_offload
from ..child_context import _child_model_and_budget, resolve_child_backend
from ..presets import AgentPreset

if TYPE_CHECKING:
    from ...core.store import ConversationStore
    from ...runtime.loop import AgentLoop

logger = logging.getLogger(__name__)

# The writer owns the closed reason set; persisted readers check only types and bounds.
SWITCH_REASONS = frozenset({
    "subscription_limit", "target_account_held", "no_target_account", "no_fallback_model",
    "same_provider_headroom", "already_switched", "pinned", "switch_failed",
})
MAX_SWITCH_DETAIL = 160
_PROVIDER_LABELS = {"anthropic": "claude", "codex": "codex"}


def _named_provider(model: str) -> str | None:
    try:
        return account_provider(provider_for_model(model))
    except ValueError:
        return None


def failover_model(preset: AgentPreset, held_provider: str | None) -> str | None:
    """The profile model on the other named-account provider, or None."""
    for model in (preset.model, preset.fallback_model):
        if model is not None and (provider := _named_provider(model)) is not None and provider != held_provider:
            return model
    return None


@dataclass(frozen=True, slots=True)
class SwitchOutcome:
    record: dict[str, str | None]
    note: str
    accounts: SessionAccountContext | None = None
    retired: Any = None

    @property
    def switched(self) -> bool:
        return self.record["state"] == "switched"


def _bounded(text: str) -> str:
    return text if len(text) <= MAX_SWITCH_DETAIL else text[: MAX_SWITCH_DETAIL - 1] + "…"


def child_failover(
    parent: AgentLoop, child: AgentLoop, preset_name: str, run_id: str,
    child_store: ConversationStore, description: str,
) -> ChildFailover | None:
    """The failover of one native child with account pins; None without parent accounts."""
    if getattr(parent, "account_context", None) is None:
        return None
    return ChildFailover(
        parent, child, preset_name=preset_name, run_id=run_id, child_store=child_store, description=description,
    )


class ChildFailover:
    """Run S1-S5 of one child's provider switch; ``HoldWake`` runs the notice and close."""

    def __init__(
        self, parent: AgentLoop, child: AgentLoop, *, preset_name: str, run_id: str,
        child_store: ConversationStore, description: str,
    ) -> None:
        self._parent = parent
        self._child = child
        self._preset_name = preset_name
        self._run_id = run_id
        self._store = child_store
        self._description = description

    async def attempt(self, hold: Mapping[str, Any], status: AccountStatus | None) -> SwitchOutcome:
        held = account_provider(str(hold["provider"]))
        from_model = str(getattr(self._child.backend, "model", "") or "unknown")
        pins = self._child.account_context.snapshot() if self._child.account_context is not None else {}
        from_account = hold.get("account") or (str(pins[held]) if held in pins else None)

        def outcome(reason: str, note: str, detail: str | None = None) -> SwitchOutcome:
            assert reason in SWITCH_REASONS
            return SwitchOutcome({
                "state": "not_switched", "reason": reason, "from_model": from_model,
                "from_account": from_account, "to_model": None, "to_account": None,
                "detail": None if detail is None else _bounded(detail),
            }, f"No provider switch: {note}")

        def failed(detail: str) -> SwitchOutcome:
            return outcome("switch_failed", f"the switch failed ({_bounded(detail)}); this child waits for its reset.", detail)

        recorded = (self._store.agent_lifecycle() or {}).get("provider_switch")
        if isinstance(recorded, dict):
            if recorded.get("state") == "pinned":
                return outcome("pinned", "this child is pinned to its model; it waits and retries on its pinned account.")
            return outcome("already_switched", "this child already switched provider once; it waits and retries on its pinned account.")
        if status is None:
            return failed("account state unknown")
        if status["usable_alternatives"] > 0:
            return outcome(
                "same_provider_headroom",
                f"another {_PROVIDER_LABELS.get(held or '', held)} account has headroom; this child waits for its reset "
                "on its pinned account, and new children can use the other account.",
            )
        try:
            preset: AgentPreset | None = self._parent.tool_registry.agent_catalog.find(self._preset_name)
        except ValueError:
            preset = None
        target = failover_model(preset, held) if preset is not None else None
        if target is None:
            return outcome("no_fallback_model", f"the {self._preset_name} profile names no model on the other provider; this child waits for its reset.")
        provider = provider_for_model(target)
        label = _PROVIDER_LABELS[account_provider(provider) or ""]

        # S1: the parent's resolved account for the target provider, checked off-loop.
        try:
            context, account, problem = await await_joined_offload(self._target_account, provider)
        except Exception as exc:  # noqa: BLE001 - an account read failure keeps the hold
            return failed(str(exc) or type(exc).__name__)
        if problem == "no_target_account":
            return outcome(problem, f"the parent has no {label} account; this child waits for its reset.")
        if problem == "target_account_held":
            return outcome(problem, f"the {label} account {account} is also at its limit; this child waits for its reset.")
        assert context is not None and account is not None

        # S2: build the target backend under the target pins.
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
            return failed(str(exc) or type(exc).__name__)
        if error is not None or backend is None:
            await self._close_built(backend)
            return failed(str(getattr(error, "detail", None) or error or "no backend"))

        # S3: the marker names the target; a restart resumes there.
        target_pins = {name: str(pin) for name, pin in context.snapshot().items()}
        marker = self._parent.store.agent_children().get(self._run_id)
        if marker is not None and "resume" in marker:
            command = _SwitchChildModelCommand(
                run_id=self._run_id, expected=(str(getattr(self._child.backend, "provider", "")), from_model),
                provider=backend.provider, model=target, pins=target_pins,
            )
            try:
                await self._parent.store._commit_storage_command(command)
            except asyncio.CancelledError:
                await self._close_built(backend)
                raise
            except Exception as exc:  # noqa: BLE001 - a refused commit keeps the hold
                await self._close_built(backend)
                return failed(str(exc) or type(exc).__name__)

        record: dict[str, str | None] = {
            "state": "switched", "reason": "subscription_limit", "from_model": from_model,
            "from_account": from_account, "to_model": target, "to_account": str(account), "detail": None,
        }

        # S4: the durable lifecycle follows the marker; memory never stays behind disk.
        write = _RecordProviderSwitchCommand(
            model=target, selected_accounts=target_pins,
            record={**record, "at": datetime.now(UTC).isoformat()},
            current_step=f"switched to {target} after subscription limit",
        )
        try:
            await self._store._commit_storage_command(write)
        except asyncio.CancelledError:
            self._swap(backend, context, target)
            raise
        except Exception:
            logger.exception("could not record the provider switch of child %s", self._run_id)
        # S5: swap in memory, with no await.
        retired = self._swap(backend, context, target)
        return SwitchOutcome(record, "", accounts=context, retired=retired)

    async def close_retired(self, retired: Any) -> None:
        if retired is not None:
            await self._child.close_backend(retired, stage="provider_switch")

    def _target_account(self, provider: str) -> tuple[SessionAccountContext | None, Any, str | None]:
        parent_accounts = self._parent.account_context
        canonical = account_provider(provider)
        try:
            # a nested parent's frozen context raises when it never pinned this provider
            context = parent_accounts.child_snapshot(provider)
            account = context.snapshot().get(canonical or "")
            if api_key_mode(provider) or account is None:
                return None, None, "no_target_account"
            context.store.require_available(account)
            if read_usage(context.store, account).known_exhausted():
                return None, account, "target_account_held"
        except (AccountError, OSError, ValueError):
            return None, None, "no_target_account"
        return context, account, None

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
            owner.bind_provider_recovery(self._parent, backend, self._description)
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
