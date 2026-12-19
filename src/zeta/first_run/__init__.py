"""Read-only launch readiness. Adapters own all prompting and session creation."""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from .._unix_permissions import Absent, UnsafeDirectory, UnsafeKind, private_dir
from ..accounts import AccountId, AccountStore
from ..accounts.inspection import (
    AccountProvider,
    AccountRow,
    Inventory,
    RegistryState,
    inspect,
)
from ..accounts.session import account_provider, api_key_mode
from ..config import home_settings
from ..config.settings import (
    LoadedSettings,
    ProviderMissing,
    ResolvedConfig,
    SettingsError,
    resolve,
)
from ..core.project_context import ProjectDiscovery, discover_project
from ..core.session_files import SessionError
from ..models.catalog import validate_provider

SetupReason = Literal[
    "provider_missing", "login_required", "account_default_missing", "account_unavailable",
    "account_registry_conflict", "account_registry_corrupt", "local_provider_unavailable",
    "home_unsafe", "settings_malformed", "settings_unsafe",
]
HomeRole = Literal["zeta", "account"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Resume:
    """Already-opened session metadata; no session is opened by preflight."""

    cwd: Path
    provider: str
    model: str | None
    explicit: bool
    selected_accounts: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchInput:
    home: Path
    account_home: Path
    cwd: Path
    user_home: Path | None = None
    cli_provider: str | None = None
    cli_model: str | None = None
    cli_account: str | None = None
    cli_yolo: bool | None = None
    enforce_approvals: bool | None = None
    require_account: bool = True
    cli_token_budget: int | None = None
    cli_tools: str | None = None
    cli_disallowed_tools: str | None = None
    cli_allow_hooks: bool | None = None
    cli_auto_memory: bool | None = None
    resume: Resume | None = None
    force_provider: bool = False


@dataclass(frozen=True, slots=True)
class Ready:
    config: ResolvedConfig
    loaded_settings: LoadedSettings
    discovery: ProjectDiscovery
    provider_model_override: bool
    selected_account: AccountId | None = None


@dataclass(frozen=True, slots=True)
class HomeEvidence:
    home_role: HomeRole
    kind: UnsafeKind
    component_index: int
    component: Path
    reason: str
    command: str | None


@dataclass(frozen=True, slots=True)
class RegistryEvidence:
    registry_state: RegistryState
    directories: tuple[str, ...]
    evidence_truncated: bool


@dataclass(frozen=True, slots=True)
class RecoveryStep:
    command: str
    serve_command: str | None = None


@dataclass(frozen=True, slots=True)
class NeedsSetup:
    reason: SetupReason
    provider: str | None = None
    accounts: tuple[AccountRow, ...] = ()
    accounts_truncated: bool = False
    recoveries: tuple[tuple[RecoveryStep, ...], ...] = ()
    recoveries_truncated: bool = False
    action: str | None = None
    home: HomeEvidence | None = None
    registry: RegistryEvidence | None = None


class SetupRequired(Exception):
    """Stop a launch without discarding its typed readiness outcome."""

    def __init__(self, outcome: NeedsSetup) -> None:
        super().__init__(outcome.reason)
        self.outcome = outcome


def check(launch: LaunchInput) -> Ready | NeedsSetup:
    """Check homes, discover geometry, resolve configuration and inspect account readiness.

    Call off-loop. An absent home is not created. Existing resolution errors
    (such as an unknown model or a resume mismatch) are not setup outcomes.
    A serve adapter passes request-over-server defaults as the CLI layer.
    """
    resume = launch.resume
    if launch.force_provider and resume is None:
        raise SessionError("--force-provider requires --continue or --resume")
    if launch.force_provider and launch.cli_model is None:
        raise SessionError("--force-provider requires --model")
    if launch.cli_account is not None and resume is not None:
        raise SessionError("--account cannot be used with --continue or --resume")
    requested_account = (
        _parse_launch_account(launch.cli_account)
        if launch.cli_account is not None
        else None
    )
    if resume is None:
        homes: tuple[tuple[HomeRole, Path], ...] = (("zeta", launch.home), ("account", launch.account_home))
        for role, path in homes:
            try:
                directory = private_dir(path, create=False)
                if not isinstance(directory, Absent):
                    with directory:
                        pass
            except UnsafeDirectory as exc:
                return _unsafe(role, exc)
    explicit = resume is not None and resume.explicit
    discovery = discover_project(resume.cwd if explicit else launch.cwd, user_home=launch.user_home)
    settings_root = launch.cwd if explicit else (discovery.primary_root or discovery.cwd)
    try:
        loaded = home_settings.load_launch_settings(launch.home, settings_root / ".zeta")
    except UnsafeDirectory as exc:
        return _unsafe("zeta", exc)
    except home_settings.HomeSettingsError as exc:
        if exc.code != "settings_unsafe":
            raise
        return NeedsSetup("settings_unsafe", action="inspect and repair settings.toml manually")
    except SettingsError:
        return NeedsSetup("settings_malformed", action="inspect and repair settings.toml manually")

    settings = loaded.settings if launch.enforce_approvals is None else replace(
        loaded.settings, enforce_approvals=launch.enforce_approvals,
    )
    try:
        config = resolve(
            settings,
            cli_provider=launch.cli_provider, cli_model=launch.cli_model,
            cli_yolo=launch.cli_yolo, cli_token_budget=launch.cli_token_budget,
            cli_tools=launch.cli_tools, cli_disallowed_tools=launch.cli_disallowed_tools,
            cli_allow_hooks=launch.cli_allow_hooks, cli_auto_memory=launch.cli_auto_memory,
            default_provider=resume.provider if resume is not None else None,
        )
    except ProviderMissing:
        setup = _check_accounts(launch.account_home, None)
        assert setup is not None
        return setup
    validate_provider(config.provider)
    override = False
    if resume is not None:
        config, override = _resolve_resume(launch, resume, loaded, config)
    provider = config.provider
    selected_account: AccountId | None = None
    if requested_account is not None:
        canonical = account_provider(provider)
        if canonical is None:
            raise SessionError(
                f"account {requested_account} cannot be used with provider {provider!r} "
                "(provider does not use named accounts)"
            )
        if requested_account.provider != canonical:
            raise SessionError(
                f"account {requested_account} does not match provider {provider!r}"
            )
        if api_key_mode(provider):
            raise SessionError("--account cannot be used with API-key authentication")
        resolved = _resolve_launch_account(
            launch.account_home,
            "claude" if provider == "claude" else "codex",
            requested_account,
        )
        if isinstance(resolved, NeedsSetup):
            return resolved
        selected_account = resolved
    elif launch.require_account and provider in ("claude", "codex") and not api_key_mode(provider) and not (
        resume is not None and account_provider(provider) in resume.selected_accounts
    ):
        setup = _check_accounts(launch.account_home, "claude" if provider == "claude" else "codex")
        if setup is not None:
            return setup
    return Ready(config, loaded, discovery, override, selected_account)


def _resolve_resume(
    launch: LaunchInput, resume: Resume, loaded: LoadedSettings, config: ResolvedConfig,
) -> tuple[ResolvedConfig, bool]:
    mismatches = []
    for field_name, flag, chosen, stored, cli in (
        ("provider", "--provider", launch.cli_provider or loaded.settings.provider, resume.provider, launch.cli_provider),
        ("model", "--model", launch.cli_model or loaded.settings.model, resume.model, launch.cli_model),
    ):
        if chosen is not None and chosen != stored:
            source = flag if cli else "settings.toml"
            mismatches.append(f"{field_name} {chosen!r} (from {source}) does not match {stored!r}")
    if mismatches and not launch.force_provider:
        raise SessionError(
            f"session override rejected: {'; '.join(mismatches)}; "
            f"to resume as stored, pass --provider {resume.provider} --model {resume.model}; "
            "to switch, pass --model <model> --force-provider"
        )
    return replace(config, model=launch.cli_model or loaded.settings.model or resume.model), bool(mismatches)


def _unsafe(role: HomeRole, exc: UnsafeDirectory) -> NeedsSetup:
    action = "inspect and relocate or repair the directory manually outside zeta, then retry"
    flag = "-lde" if exc.kind == "darwin_acl" else "-ldn"
    path = str(exc.component)
    command = f"ls {flag} -- {shlex.quote(path)}" if path.isprintable() and path.startswith("/") else None
    if command is not None and len(json.dumps({
        "home_role": role, "kind": exc.kind, "component_index": exc.component_index, "reason": exc.reason,
        "action": action, "recovery_commands": [command],
    })) > 512:
        command = None
    return NeedsSetup("home_unsafe", action=action, home=HomeEvidence(
        role, exc.kind, exc.component_index, exc.component, exc.reason, command,
    ))


def _parse_launch_account(value: str) -> AccountId:
    provider, sep, label = value.partition(":")
    if not sep:
        raise SessionError(
            f"invalid account {value!r}; expected provider:label (for example anthropic:work)"
        )
    try:
        return AccountId(provider, label)
    except ValueError as exc:
        raise SessionError(
            f"invalid account {value!r}; expected provider:label (anthropic or codex)"
        ) from exc


def _resolve_launch_account(
    home: Path, provider: AccountProvider, requested: AccountId
) -> AccountId | NeedsSetup:
    try:
        inventory = inspect(home, provider)
    except UnsafeDirectory as exc:
        return _unsafe("account", exc)
    if inventory.registry_state in ("missing_with_account_dirs", "corrupt_or_conflicting"):
        return NeedsSetup(
            "account_registry_conflict"
            if inventory.registry_state == "missing_with_account_dirs"
            else "account_registry_corrupt",
            provider,
            action="manually restore accounts.json from backup or relocate the account home for inspection",
            registry=RegistryEvidence(
                inventory.registry_state, inventory.evidence, inventory.evidence_truncated
            ),
        )
    resolved = AccountStore(home).registered_reference(requested)
    if resolved is None:
        raise SessionError(f"account {requested} does not exist")
    return resolved


def _check_accounts(home: Path, provider: AccountProvider | None) -> NeedsSetup | None:
    try:
        inventory = inspect(home, provider)
    except UnsafeDirectory as exc:
        return _unsafe("account", exc)
    if inventory.registry_state in ("missing_with_account_dirs", "corrupt_or_conflicting"):
        return NeedsSetup(
            "account_registry_conflict" if inventory.registry_state == "missing_with_account_dirs"
            else "account_registry_corrupt", provider,
            action="manually restore accounts.json from backup or relocate the account home for inspection",
            registry=RegistryEvidence(inventory.registry_state, inventory.evidence, inventory.evidence_truncated),
        )
    if provider is None:
        return _account_setup("provider_missing", provider, inventory)
    selected, = inventory.providers
    if selected.default is not None:
        return None if selected.default_available else _account_setup("account_unavailable", provider, inventory)
    if selected.has_accounts:
        reason = "account_default_missing" if selected.any_available else "account_unavailable"
        return _account_setup(reason, provider, inventory)
    if selected.legacy_available or selected.bootstrap_available:
        return None
    return _account_setup("login_required", provider, inventory)


def _account_setup(reason: SetupReason, provider: AccountProvider | None, inventory: Inventory) -> NeedsSetup:
    recoveries = []
    for row in inventory.accounts:
        stored = "anthropic" if row.provider == "claude" else "codex"
        steps = []
        if not row.available:
            steps.append(RecoveryStep(f"zeta login {stored} --account {row.label} --replace"))
        steps.append(RecoveryStep(f"zeta accounts default {stored}:{row.label}"))
        recoveries.append((*steps, _launch_step(row.provider)))
    if reason == "login_required" and provider is not None:
        stored = "anthropic" if provider == "claude" else "codex"
        recoveries.append((RecoveryStep(f"zeta login {stored} --account default"), _launch_step(provider)))
    if provider is None and not inventory.accounts:
        recoveries = [(step,) for step in (
            RecoveryStep("zeta login anthropic --account default"),
            RecoveryStep("zeta login codex --account default"),
            _launch_step("ollama"),
        )]
    return NeedsSetup(reason, provider, inventory.accounts, inventory.accounts_truncated,
                      tuple(recoveries), inventory.accounts_truncated)


def _launch_step(provider: str) -> RecoveryStep:
    return RecoveryStep(f"zeta --provider {provider}", f"new_session.provider={provider}")
