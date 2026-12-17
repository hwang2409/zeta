"""Shared bounded first-run error projection for terminal and wire adapters."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from .._unix_permissions import UnsafeKind
from ..accounts.inspection import AccountProvider, RegistryState
from . import HomeRole, NeedsSetup, SetupReason

ErrorCode = Literal["setup_required", "home_unsafe", "settings_malformed", "settings_unsafe"]


class Account(TypedDict):
    account: str
    label: str
    provider: AccountProvider
    available: bool


class Step(TypedDict):
    surface: Literal["cli", "serve"]
    command: str


class SetupData(TypedDict):
    code: ErrorCode
    reason: SetupReason
    provider: str | None
    accounts: list[Account]
    accounts_truncated: bool
    recoveries: list[list[Step]]
    recoveries_truncated: bool
    retryable: Literal[False]
    kind: NotRequired[UnsafeKind]
    evidence: NotRequired[list[str] | dict[str, HomeRole | int | str]]
    action: NotRequired[str]
    recovery_commands: NotRequired[list[str]]
    registry_state: NotRequired[RegistryState]
    evidence_truncated: NotRequired[bool]


_DESCRIPTIONS: dict[SetupReason, str] = {
    "provider_missing": "no provider or model is configured",
    "login_required": "provider login is required",
    "account_default_missing": "no default account is selected",
    "account_unavailable": "no usable account is selected",
    "account_registry_conflict": "accounts.json is missing but account directories exist",
    "account_registry_corrupt": "accounts.json is unreadable, malformed, or conflicting",
    "local_provider_unavailable": "Ollama is not reachable or the default model is missing",
    "home_unsafe": "the zeta or account home is unsafe",
    "settings_malformed": "settings.toml does not parse or validate",
    "settings_unsafe": "settings.toml is a link or not a regular, unshared file",
}


def message(outcome: NeedsSetup) -> str:
    text = _DESCRIPTIONS[outcome.reason]
    if (home := outcome.home) is not None:
        # The path itself stays local; serve carries it only inside the bounded inspection command.
        text += f" ({home.home_role}: {home.kind}): {home.component}: {home.reason}"
    return text


def exit_status(outcome: NeedsSetup) -> int:
    return 2 if outcome.reason in (
        "provider_missing", "login_required", "account_default_missing", "account_unavailable",
    ) else 1


def data(outcome: NeedsSetup, *, serve: bool = False) -> SetupData:
    code: ErrorCode = "setup_required"
    if outcome.reason in ("home_unsafe", "settings_malformed", "settings_unsafe"):
        code = outcome.reason
    recoveries: list[list[Step]] = []
    for sequence in outcome.recoveries:
        recoveries.append([
            {"surface": "serve", "command": step.serve_command}
            if serve and step.serve_command is not None else {"surface": "cli", "command": step.command}
            for step in sequence
        ])
    result: SetupData = {
        "code": code, "reason": outcome.reason, "provider": outcome.provider,
        "accounts": [{"account": row.account, "label": row.label, "provider": row.provider,
                      "available": row.available} for row in outcome.accounts],
        "accounts_truncated": outcome.accounts_truncated,
        "recoveries": recoveries, "recoveries_truncated": outcome.recoveries_truncated,
        "retryable": False,
    }
    if outcome.action is not None:
        result["action"] = outcome.action
    if (home := outcome.home) is not None:
        result.update(kind=home.kind, evidence={
            "home_role": home.home_role, "component_index": home.component_index, "reason": home.reason,
        }, recovery_commands=[home.command] if home.command is not None else [])
    if (registry := outcome.registry) is not None:
        result.update(registry_state=registry.registry_state, evidence=list(registry.directories),
                      evidence_truncated=registry.evidence_truncated)
    return result


def text_lines(outcome: NeedsSetup) -> list[str]:
    lines = [message(outcome)]
    for row in outcome.accounts:
        status = "available" if row.available else "unavailable"
        label = f" (label: {row.label})" if row.account.split(":", 1)[1] != row.label else ""
        lines.append(f"{row.account}{label} ({status})")
    if outcome.accounts_truncated:
        lines.append("more accounts not shown")
    if outcome.registry is not None:
        lines.extend(outcome.registry.directories)
        if outcome.registry.evidence_truncated:
            lines.append("more account directories not shown")
    if outcome.action:
        lines.append(outcome.action)
    if outcome.home is not None and outcome.home.command is not None:
        lines.append(outcome.home.command)
    for sequence in outcome.recoveries:
        lines.append("; then ".join(step.command for step in sequence))
    if outcome.recoveries_truncated:
        lines.append("more recovery sequences not shown")
    return lines
