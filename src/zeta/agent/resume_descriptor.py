"""Validate the immutable spawn inputs kept in a recoverable child marker."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.delivery_tool_policy import (
    DELIVERY_POLICY_BOUNDS,
    PolicyRevision,
    current_policy_bounds,
    read_policy_bounds,
)
from ..protocol.types import bounded_child_harness
from ..storage_format import ACCEPTED_KEY_SETS, CLOSED_VARIANTS
from .presets import AgentPreset, valid_max_turns

if TYPE_CHECKING:
    from ..acp._child import _ExternalChild
    from ..providers.completion import CompletionBackend
    from ..runtime.loop.agent import AgentLoop


def child_resume_descriptor(
    loop: AgentLoop, external: _ExternalChild | None, backend: CompletionBackend | None,
    preset: AgentPreset, requested_model: str | None, model: str | None,
    requested_max_turns: object, effective_max_turns: int | None, depth: int, cwd: str,
    description: str, *, background: bool, follow_up: bool, explicit_finish: bool,
    selected_accounts: Mapping[str, object],
) -> dict[str, Any] | None:
    if external is not None:
        return external.resume_descriptor(cwd, description, depth, effective_max_turns)
    binding = loop.tool_registry.delivery_policy
    if not background or not loop.store.child_recovery_enabled or (
        binding is not None and not loop.store.child_delivery_policy_enabled
    ):
        return None
    bounds = current_policy_bounds(binding)
    if len(bounds) > 1 and not loop.store.deferred_delivery_policy_enabled:
        return None
    policy = (
        {} if not bounds else {"delivery_tool_policy": bounds[0].to_stored()} if len(bounds) == 1
        else {DELIVERY_POLICY_BOUNDS: [bound.to_stored() for bound in bounds]}
    )
    return {
        "preset": preset_snapshot(preset), "requested_model": requested_model,
        "model": model, "provider": getattr(backend, "provider", None) or "unconfigured",
        "requested_max_turns": requested_max_turns, "effective_max_turns": effective_max_turns,
        "depth": depth, "cwd": cwd, "description": description, "background": background,
        "follow_up": follow_up, "explicit_finish": explicit_finish, "account_pins": "selected",
        "selected_accounts": {name: str(account) for name, account in selected_accounts.items()},
        **policy,
    }

def preset_snapshot(preset: AgentPreset) -> dict[str, Any]:
    return {
        key: preset.tools if key == "tool_names" else getattr(preset, key)
        for key in ACCEPTED_KEY_SETS["child_resume_preset"]
    }


def restore_preset(data: dict[str, Any]) -> AgentPreset:
    return AgentPreset(
        **{**data, "tool_names": None if data["tool_names"] is None else frozenset(data["tool_names"])},
        selection_guidance="",
    )


def valid_external_session_id(value: object) -> bool:
    if not isinstance(value, str) or not 0 < len(value) <= 256:
        return False
    try:
        return len(value.encode()) <= 256
    except UnicodeError:
        return False


def child_policy_bounds(value: Mapping[str, Any]) -> tuple[PolicyRevision, ...]:
    if "delivery_tool_policy" in value:
        if DELIVERY_POLICY_BOUNDS in value:
            raise ValueError("child resume descriptor has conflicting policy bounds")
        return (PolicyRevision.from_stored(value["delivery_tool_policy"]),)
    return read_policy_bounds(value)


def validate_child_resume(value: object) -> None:
    # Account sessions import the store, which uses this decoder.
    from ..accounts.pins import pin_key_provider

    def require(valid: bool) -> None:
        if not valid:
            raise ValueError("invalid child resume descriptor")

    if type(value) is dict and child_policy_bounds(value):
        # Recovery fails an external marker with a cause closed; it must stay loadable.
        binding_fields = ACCEPTED_KEY_SETS["child_resume_policy_binding"]
        value = {key: item for key, item in value.items() if key not in binding_fields}
    if type(value) is dict and "harness" in value:
        require(set(value) == ACCEPTED_KEY_SETS["external_child_resume"])
        require(bounded_child_harness(value["harness"]) is not None)
        require(type(value["depth"]) is int and value["depth"] > 0)
        require(type(value["cwd"]) is str and Path(value["cwd"]).is_absolute())
        require(type(value["description"]) is str and bool(value["description"]))
        # The process owner treats unprovable identity as a recoverable failure,
        # not as permission to drop the entire child marker on load.
        require(value["process"] is None or type(value["process"]) is dict)
        session_id = value["session_id"]
        require(session_id is None or valid_external_session_id(session_id))
        seq, state = value["prompt_seq"], value["prompt_state"]
        require(type(seq) is int and seq >= 0)
        require(state is None if not seq else type(state) is str and state in CLOSED_VARIANTS["external_child_resume.prompt_state"])
        require(value["effective_max_turns"] is None or valid_max_turns(value["effective_max_turns"]))
        require(not seq or session_id is not None)
        return
    require(type(value) is dict and set(value) == ACCEPTED_KEY_SETS["child_resume"])
    assert isinstance(value, dict)
    preset = value["preset"]
    require(type(preset) is dict and set(preset) == ACCEPTED_KEY_SETS["child_resume_preset"])
    for key in ("name", "source", "preamble", "prompt_suffix"):
        require(type(preset[key]) is str and (bool(preset[key]) or key in {"preamble", "prompt_suffix"}))
    for key in ("allow_delegation", "accepts_follow_ups", "explicit_finish"):
        require(type(preset[key]) is bool)
    names = preset["tool_names"]
    require(names is None or type(names) is list and all(type(name) is str and name for name in names))
    require(preset["max_child_depth"] is None or type(preset["max_child_depth"]) is int and preset["max_child_depth"] >= 0)
    for turns in (preset["max_turns"], value["requested_max_turns"], value["effective_max_turns"]):
        require(turns is None or valid_max_turns(turns))
    for key in ("model", "provider", "cwd", "description"):
        require(type(value[key]) is str and bool(value[key]))
    require(value["requested_model"] is None or type(value["requested_model"]) is str and bool(value["requested_model"]))
    require(type(value["depth"]) is int and value["depth"] > 0)
    require(Path(value["cwd"]).is_absolute())
    require(value["background"] is True)
    require(type(value["follow_up"]) is bool and type(value["explicit_finish"]) is bool)
    phase = value["account_pins"]
    pins = value["selected_accounts"]
    require(phase in ("pending", "selected") and type(pins) is dict)
    require(phase != "pending" or not pins)
    require(all(
        type(key) is str and (provider := pin_key_provider(key)) is not None
        and type(pin) is str and pin.startswith(provider + ":") and len(pin) > len(provider) + 1
        for key, pin in pins.items()
    ))
