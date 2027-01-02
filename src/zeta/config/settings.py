"""Durable per-user and per-project settings.

Two files, layered project-over-global:

    ~/.zeta/settings.toml           (global defaults)
    <project>/.zeta/settings.toml   (project override)

Callers pass the directory that directly contains ``settings.toml`` for
each layer — for the global layer that is ``env_home()`` (already
``~/.zeta``); for the project layer that is
``discover_repo_root(cwd) / ".zeta"``.

Merge rule: tables merge recursively; every other value (scalars and lists)
from the project file replaces the global file's value. So a project may set
one table entry (``[approval]\\nallow = [...]``) without restating unrelated
tables, but replacing a list is one atomic swap.

Trust boundary: the project layer may only contribute safe keys — provider,
model, token_budget, workspace_snapshot_cap, tools, and
disallowed_tools. Project tool policy is cumulative: allowlists intersect and
denylists are combined. ``yolo``, ``allow_hooks``, ``allow_external_tools``,
``[approval]``, ``theme``, and ``[keybindings]`` from the project file are
IGNORED with a loud startup warning. Global settings retain full key access. A
future
``/trust`` mechanism may relax this per-repo, but until then a hostile
checkout cannot silently grant itself tool approvals, remap ``ctrl-c`` to
exfiltrate the composer, or hide the abort key.

Precedence: CLI flags override settings; settings override built-in defaults.
The removed `compaction` key is accepted only to emit a migration notice; Zeta
always uses eviction.
The ``yolo`` flag is tri-state — an explicit ``--yolo`` or ``--no-yolo`` wins
either way, while an omitted flag inherits the settings value.

Malformed TOML files stop startup because they can contain security policy; a
missing file is silent. Invalid tool policy entries also stop startup rather
than silently removing a restriction. Approval entries are ``tool`` or
``tool(pattern)`` (ZETA-86); an entry that does not parse is dropped with a
loud warning, since a rule the
user wrote that silently never applies would change what gets approved.
"""

from __future__ import annotations

import ipaddress
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit

from ..agent.budget import (
    DEFAULT_MAX_AGENT_DEPTH,
    DEFAULT_STALL_NOTICE_MINUTES,
    HARD_MAX_AGENT_DEPTH,
)
from ..core.approval import parse_approval_rule
from ..mcp.envelope import MCPCallLimits
from ..models.catalog import (
    ENDPOINT_SLUG,
    PROVIDERS,
    REMOVED_PROVIDER_ERROR,
    OpenAIModelName,
    provider_for_model,
)
from ..models.classes import is_valid_model_class_name
from ..path_identity import same_physical_path
from .tool_policy import parse_tool_patterns, validate_tool_patterns

SETTINGS_FILENAME = "settings.toml"
DEFAULT_VOICE_ENGINE = "whisper.cpp"
DEFAULT_VOICE_MODEL = "small.en"
CODEX_PROXY_VERSION = "0.172.0"


class SettingsError(ValueError):
    """A security-sensitive settings value is invalid."""


class ProviderMissing(SettingsError):
    """Neither a provider nor a model was supplied."""


_PROVIDER_CHOICES = PROVIDERS
_IDLE_COMPACTION_MIN_TOKENS = 1000
_TOP_KEYS = frozenset(
    {
        "provider",
        "model",
        "yolo",
        "token_budget",
        "idle_compaction_tokens",
        "compaction",
        "theme",
        "approval",
        "enforce_approvals",
        "keybindings",
        "stream_stall_seconds",
        "stream_stall_retries",
        "workspace_snapshot_cap",
        "ollama_base_url",
        "openai",
        "auto_project",
        "memory",
        "code_mode",
        "inbox",
        "commands",
        "anthropic",
        "tools",
        "disallowed_tools",
        "env_passthrough",
        "allow_hooks",
        "allow_external_tools",
        # Parsed by zeta.remote_sync; global only.
        "remotes",
        "agents",
        "mcp",
        "retention",
        # Global only: [sandbox] children and write (the child write sandbox).
        "sandbox",
        "otel",
        "voice",
        # Global only: [web] allowed_logins, port, and https_port for the hosted web app / `zeta web install`.
        "web",
        "subscription_proxy",
        "watch",
        "model_classes",
        # the root session's model class (global only; profiles name their own)
        "model_class",
    }
)
_PROJECT_SAFE_KEYS = frozenset(
    {
        "provider",
        "model",
        "token_budget",
        "idle_compaction_tokens",
        "compaction",
        "workspace_snapshot_cap",
        "tools",
        "disallowed_tools",
        "mcp",
    }
)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_APPROVAL_KEYS = frozenset({"allow", "deny", "ask"})
_INBOX_KEYS = frozenset({"enabled"})
_ANTHROPIC_KEYS = frozenset({"oauth_compat"})
_COMMAND_KEYS = frozenset({"command_niceness"})
_VOICE_KEYS = frozenset({"engine", "model"})
_WEB_KEYS = frozenset({"allowed_logins", "port", "https_port"})
DEFAULT_WEB_PORT = 8790
DEFAULT_WEB_HTTPS_PORT = 9443
_AGENTS_KEYS = frozenset({"explicit_finish", "max_depth", "stall_notice_minutes"})
_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class OpenAIModelOverride:
    context_window: int | None = None
    input_modalities: tuple[str, ...] | None = None
    tools: bool = False
    stream_usage: bool = True


@dataclass(frozen=True, slots=True)
class OpenAIEndpoint:
    base_url: str
    account: str | None
    auth: str
    catalog: str
    models: Mapping[str, OpenAIModelOverride]


def _openai_base_url(value: Any) -> str:
    try:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._~:/\[\]-]+", value):
            raise ValueError
        url = urlsplit(value)
        host = url.hostname
        if (
            not host or url.netloc.endswith(":") or url.port == 0
            or not re.fullmatch(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?", url.netloc)
            or any(part in {".", ".."} for part in url.path.split("/"))
            or "//" in url.path
        ):
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*", host):
                raise ValueError from None
            loopback = host == "localhost"
        else:
            loopback = address.is_loopback
        if url.scheme != "https" and not (url.scheme == "http" and loopback):
            raise ValueError
        return urlunsplit((url.scheme, url.netloc.lower(), url.path.rstrip("/"), "", ""))
    except ValueError:
        raise SettingsError("invalid openai base_url: use HTTPS or loopback HTTP without credentials, query or fragment") from None


def _openai_endpoints(value: Any) -> Mapping[str, OpenAIEndpoint]:
    if not isinstance(value, Mapping) or value.keys() - {"endpoints"}:
        raise SettingsError("invalid openai settings; expected only endpoints")
    endpoints = value.get("endpoints", {})
    if not isinstance(endpoints, Mapping):
        raise SettingsError("openai.endpoints must be a table")
    return MappingProxyType({profile: _openai_endpoint(profile, endpoint) for profile, endpoint in endpoints.items()})


def _openai_endpoint(profile: str, endpoint: Any) -> OpenAIEndpoint:
    if (
        not ENDPOINT_SLUG.fullmatch(profile) or not isinstance(endpoint, Mapping)
        or endpoint.keys() - {"base_url", "account", "auth", "catalog", "models"}
    ):
        raise SettingsError("invalid openai endpoint profile or field")
    auth = endpoint.get("auth", "key")
    catalog = endpoint.get("catalog", "generic")
    account = endpoint.get("account")
    if (
        auth not in ("key", "none") or catalog not in ("openrouter", "generic")
        or (account is not None and (
            auth == "none" or not isinstance(account, str) or not ENDPOINT_SLUG.fullmatch(account)
        ))
    ):
        raise SettingsError("invalid openai endpoint auth, catalog or account reference")
    overrides = endpoint.get("models", {})
    if not isinstance(overrides, Mapping):
        raise SettingsError("openai endpoint models must be a table")
    models = MappingProxyType({
        remote_id: _openai_model_override(profile, remote_id, override)
        for remote_id, override in overrides.items()
    })
    return OpenAIEndpoint(
        _openai_base_url(endpoint.get("base_url")), account, auth, catalog, models
    )


def _openai_model_override(profile: str, remote_id: str, override: Any) -> OpenAIModelOverride:
    try:
        OpenAIModelName(profile, remote_id)
    except ValueError as exc:
        raise SettingsError("invalid openai remote model id") from exc
    if not isinstance(override, Mapping) or override.keys() - {
        "context_window", "input_modalities", "tools", "stream_usage",
    }:
        raise SettingsError("invalid openai model override field")
    window = override.get("context_window")
    modalities = override.get("input_modalities")
    tools = override.get("tools", False)
    stream_usage = override.get("stream_usage", True)
    if (
        (window is not None and (type(window) is not int or window <= 0))
        or (modalities is not None and (
            not isinstance(modalities, list) or not modalities
            or any(item not in ("text", "image") for item in modalities)
        ))
        or type(tools) is not bool
        or type(stream_usage) is not bool
    ):
        raise SettingsError("invalid openai model context_window, input_modalities, tools or stream_usage")
    return OpenAIModelOverride(window, tuple(modalities) if modalities else None, tools, stream_usage)


@dataclass(frozen=True, slots=True)
class CodexProxyConfig:
    executable: str = field(repr=False)
    sha256: str = field(repr=False)
    version: str


def _validated_codex_proxy(data: Mapping[str, Any]) -> CodexProxyConfig | None:
    if "subscription_proxy" not in data:
        return None
    proxy = data["subscription_proxy"]
    if not isinstance(proxy, dict) or proxy.keys() != {"codex"}:
        raise SettingsError("invalid [subscription_proxy] settings")
    codex = proxy["codex"]
    if not isinstance(codex, dict) or codex.keys() != {"executable", "sha256", "version"}:
        raise SettingsError("invalid [subscription_proxy.codex] settings")
    executable, digest, version = (codex[key] for key in ("executable", "sha256", "version"))
    if (
        not isinstance(executable, str)
        or not executable.startswith("/")
        or "\x00" in executable
        or any(part in {"", ".", ".."} for part in executable[1:].split("/"))
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or version != CODEX_PROXY_VERSION
    ):
        raise SettingsError("invalid [subscription_proxy.codex] settings")
    return CodexProxyConfig(executable, digest, version)


@dataclass(frozen=True, slots=True)
class WatchGitHubApp:
    """Home-only `[watch.github_app]`: the approved app, installation, and repositories.

    `private_key_path` names an owner-only key file the host reads at sign time;
    settings hold no key material.
    """

    app_id: int
    installation_id: int
    repositories: tuple[tuple[int, str], ...]
    private_key_path: Path


_REPOSITORY_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,38}/[a-z0-9_.-]{1,100}", re.IGNORECASE | re.ASCII)


def _validated_watch(data: Mapping[str, Any]) -> WatchGitHubApp | None:
    if "watch" not in data:
        return None
    watch = data["watch"]
    if not isinstance(watch, dict) or watch.keys() != {"github_app"}:
        raise SettingsError("invalid [watch] settings")
    app = watch["github_app"]
    if not isinstance(app, dict) or app.keys() != {"app_id", "installation_id", "repositories", "private_key_path"}:
        raise SettingsError("invalid [watch.github_app] settings")
    app_id, installation_id, repositories, key_path = (
        app[key] for key in ("app_id", "installation_id", "repositories", "private_key_path")
    )
    positive = (lambda value: type(value) is int and 0 < value < 2**63)
    if (
        not positive(app_id) or not positive(installation_id)
        or type(repositories) is not list or not 1 <= len(repositories) <= 64
        or not isinstance(key_path, str) or not key_path.startswith("/") or "\x00" in key_path
        or any(part in {"", ".", ".."} for part in key_path[1:].split("/"))
    ):
        raise SettingsError("invalid [watch.github_app] settings")
    approved: list[tuple[int, str]] = []
    for repository in repositories:
        if (
            not isinstance(repository, dict) or repository.keys() != {"id", "name"}
            or not positive(repository["id"]) or not isinstance(repository["name"], str)
            or _REPOSITORY_NAME.fullmatch(repository["name"]) is None
            or repository["name"].split("/")[1] in {".", ".."}
        ):
            raise SettingsError("invalid [watch.github_app] repository")
        approved.append((repository["id"], repository["name"]))
    if len({rid for rid, _ in approved}) != len(approved) or len({name.casefold() for _, name in approved}) != len(approved):
        raise SettingsError("duplicate [watch.github_app] repository")
    return WatchGitHubApp(app_id, installation_id, tuple(approved), Path(key_path))


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated settings from the merged global+project files."""

    codex_proxy: CodexProxyConfig | None = None
    watch_github_app: WatchGitHubApp | None = None
    provider: str | None = None
    model: str | None = None
    yolo: bool | None = None
    enforce_approvals: bool = False
    token_budget: int | None = None
    idle_compaction_tokens: int | None = None
    theme: str | None = None
    approval_allow: tuple[str, ...] = ()
    approval_deny: tuple[str, ...] = ()
    approval_ask: tuple[str, ...] = ()
    keybindings: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    stream_stall_seconds: int | None = None
    stream_stall_retries: int | None = None
    workspace_snapshot_cap: int | None = None
    ollama_base_url: str | None = None
    auto_project: bool | None = None
    inbox_enabled: bool | None = None
    code_mode_enabled: bool = True
    anthropic_oauth_compat: bool | None = None
    agents_explicit_finish: bool | None = None
    agents_max_depth: int = DEFAULT_MAX_AGENT_DEPTH
    agents_stall_notice_minutes: int = DEFAULT_STALL_NOTICE_MINUTES
    tool_allow: tuple[str, ...] | None = None
    tool_deny: tuple[str, ...] = ()
    tool_allow_layers: tuple[tuple[str, ...], ...] = ()
    env_passthrough: tuple[str, ...] = ()
    allow_hooks: bool | None = None
    allow_external_tools: bool | None = None
    memory_auto: bool | None = None
    memory_model: str | None = None
    memory_token_threshold: int | None = None
    memory_idle_minutes: int | None = None
    command_niceness: int = 10
    retention_days: int = 30
    sandbox_children: bool = True
    sandbox_write: tuple[str, ...] = ()
    mcp_call_deadline_seconds: float = 300.0
    mcp_max_wire_bytes: int = 64 * 1024 * 1024
    mcp_spill_after_bytes: int = 256 * 1024
    otel_endpoint: str | None = None
    voice_engine: str = DEFAULT_VOICE_ENGINE
    voice_model: str = DEFAULT_VOICE_MODEL
    web_port: int = DEFAULT_WEB_PORT
    web_https_port: int = DEFAULT_WEB_HTTPS_PORT
    # None: admit only the owner login of this tailnet node
    web_allowed_logins: tuple[str, ...] | None = None
    redacted_keys: tuple[str, ...] = ()
    openai_endpoints: Mapping[str, OpenAIEndpoint] = field(default_factory=lambda: _EMPTY_MAPPING)
    model_classes: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _EMPTY_MAPPING)
    model_class: str | None = None


DEFAULT_MEMORY_MODEL = "gpt-5.6-luna"


@dataclass(frozen=True, slots=True)
class ResolvedConfig:
    """CLI-vs-settings-vs-default resolution for one session."""

    provider: str
    model: str | None
    yolo: bool
    token_budget: int | None
    theme: str | None
    approval_allow: tuple[str, ...]
    approval_deny: tuple[str, ...]
    approval_ask: tuple[str, ...]
    keybindings: Mapping[str, Any]
    stream_stall_seconds: int | None = None
    stream_stall_retries: int | None = None
    workspace_snapshot_cap: int | None = None
    auto_project: bool = True
    inbox_enabled: bool = True
    code_mode_enabled: bool = True
    enforce_approvals: bool = False
    agents_explicit_finish: bool = False
    agents_max_depth: int = DEFAULT_MAX_AGENT_DEPTH
    agents_stall_notice_minutes: int = DEFAULT_STALL_NOTICE_MINUTES
    tool_allow: tuple[str, ...] | None = None
    tool_deny: tuple[str, ...] = ()
    tool_allow_layers: tuple[tuple[str, ...], ...] = ()
    allow_hooks: bool = False
    allow_external_tools: bool = False
    memory_auto: bool = True
    memory_model: str = DEFAULT_MEMORY_MODEL
    memory_token_threshold: int = 50_000
    memory_idle_minutes: int = 10
    command_niceness: int = 10
    retention_days: int = 30
    mcp_call_deadline_seconds: float = 300.0
    mcp_max_wire_bytes: int = 64 * 1024 * 1024
    mcp_spill_after_bytes: int = 256 * 1024
    otel_endpoint: str | None = None
    codex_proxy_configured: bool = False
    voice_engine: str = DEFAULT_VOICE_ENGINE
    voice_model: str = DEFAULT_VOICE_MODEL
    configured_model: str | None = None
    # ``model`` came from the command line (or a serve client), not settings or a default
    model_explicit: bool = False
    openai_endpoints: Mapping[str, OpenAIEndpoint] = field(default_factory=lambda: _EMPTY_MAPPING)
    model_classes: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _EMPTY_MAPPING)
    # a root session fails over through this class; None moves accounts on its own model only
    model_class: str | None = None
    # idle-time compaction size for root sessions; 0 is off
    idle_compaction_tokens: int = 0


@dataclass(frozen=True, slots=True)
class LoadedSettings:
    """The resolved settings, dim notices, and loud warnings for session start."""

    settings: Settings
    notices: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def load_settings(
    *,
    home: str | Path | None = None,
    project_dir: str | Path | None = None,
    home_bytes: bytes | None = None,
) -> LoadedSettings:
    """Read, deep-merge, and validate the layered settings files.

    ``home`` and ``project_dir`` are the directories that directly contain
    ``settings.toml`` (``~/.zeta`` and ``<repo>/.zeta`` in production).
    """

    notices: list[str] = []
    global_path = _settings_path(home)
    project_path = _settings_path(project_dir)
    global_data = (
        _parse_bytes(home_bytes, global_path, notices)
        if home_bytes is not None and global_path is not None
        else _parse(global_path, notices)
    )
    project_data = (
        {}
        if project_path is None
        or (global_path is not None and same_physical_path(project_path.parent, global_path.parent))
        else _parse(project_path, notices)
    )
    return _load_layers(global_data, global_path, project_data, project_path, notices)


def validate_home_settings(raw: bytes, home: str | Path) -> Settings:
    """Validate ``settings.toml`` bytes for ``home`` exactly as ``load_settings`` would.

    Raises ``SettingsError`` for bytes that zeta would refuse to start with.
    """

    notices: list[str] = []
    path = Path(home).expanduser() / SETTINGS_FILENAME
    data = _parse_bytes(raw, path, notices)
    settings = _load_layers(data, path, {}, None, notices).settings
    return replace(settings, redacted_keys=tuple(sorted(_secret_keys(data))))


# Only disclose recognized field names, never arbitrary table names or values.
_SECRET_KEYS = {"api_key", "access_token", "refresh_token", "token", "client_secret", "password", "secret"}


def _secret_keys(data: Mapping[str, Any]) -> set[str]:
    keys = set()
    pending = [data]
    while pending:
        for key, value in pending.pop().items():
            if key.casefold() in _SECRET_KEYS:
                keys.add(key)
            if isinstance(value, Mapping):
                pending.append(value)
    return keys


def _load_layers(
    global_data: dict[str, Any],
    global_path: Path | None,
    project_data: dict[str, Any],
    project_path: Path | None,
    notices: list[str],
) -> LoadedSettings:
    warnings: list[str] = []
    if "otel" in project_data:
        # [otel] picks a local collector for the whole process; a repository must not.
        where = _display_path(project_path) if project_path is not None else "project settings"
        raise SettingsError(f"[otel] is global-only; remove it from {where}")
    if "subscription_proxy" in project_data:
        raise SettingsError("[subscription_proxy] is global-only")
    if "watch" in project_data:
        raise SettingsError("[watch] is global-only")
    if "web" in project_data:
        raise SettingsError("[web] is global-only")
    project_data = _strip_unsafe_project_keys(project_data, project_path, warnings)
    global_allow, global_deny = _validate_policy_layer(global_data, global_path)
    project_allow, project_deny = _validate_policy_layer(project_data, project_path)
    merged = _deep_merge(global_data, project_data)
    global_mcp = global_data.get("mcp", {})
    project_mcp = project_data.get("mcp", {})
    global_limits = _validated_mcp_limits(global_mcp)
    project_limits = _validated_mcp_limits(project_mcp)
    global_mcp = cast(Mapping[str, Any], global_mcp)
    project_mcp = cast(Mapping[str, Any], project_mcp)
    global_deadline = global_limits.deadline_seconds
    global_wire = global_limits.max_wire_bytes
    global_spill = global_limits.spill_after_bytes
    max_wire_bytes = min(
        global_wire,
        project_limits.max_wire_bytes
        if "max_wire_bytes" in project_mcp
        else global_wire,
    )
    merged["mcp"] = {
        "call_deadline_seconds": min(
            global_deadline,
            project_limits.deadline_seconds
            if "call_deadline_seconds" in project_mcp
            else global_deadline,
        ),
        "max_wire_bytes": max_wire_bytes,
        # Each layer is valid alone; a lower project wire cap also caps the spill.
        "spill_after_bytes": min(
            max_wire_bytes,
            global_spill,
            project_limits.spill_after_bytes
            if "spill_after_bytes" in project_mcp
            else global_spill,
        ),
    }
    tool_allow, tool_allow_layers, tool_deny = _merge_tool_policy(
        global_data=global_data,
        project_data=project_data,
        global_allow=global_allow,
        project_allow=project_allow,
        global_deny=global_deny,
        project_deny=project_deny,
        notices=notices,
    )
    if tool_allow is None:
        merged.pop("tools", None)
    else:
        merged["tools"] = tool_allow
    merged["disallowed_tools"] = tool_deny
    settings = replace(
        _validate(merged, notices, warnings),
        tool_allow_layers=tool_allow_layers,
    )
    return LoadedSettings(settings, tuple(notices), tuple(warnings))


def resolve_approval_default(
    home_yolo: bool | None, cli_yolo: bool | None, enforce_approvals: bool,
) -> Literal["ask", "allow"]:
    return "allow" if not enforce_approvals and (home_yolo if cli_yolo is None else cli_yolo) else "ask"


def resolve(
    settings: Settings,
    *,
    cli_provider: str | None,
    cli_model: str | None,
    cli_yolo: bool | None,
    cli_token_budget: int | None,
    cli_tools: str | None = None,
    cli_disallowed_tools: str | None = None,
    cli_allow_hooks: bool | None = None,
    cli_auto_memory: bool | None = None,
    default_provider: str | None = None,
) -> ResolvedConfig:
    """Layer CLI flags over the loaded settings; CLI wins where set.

    ``cli_yolo`` is tri-state: ``True`` for an explicit ``--yolo``, ``False``
    for an explicit ``--no-yolo`` (both override settings), and ``None`` when
    the flag was omitted (settings value inherited).
    """

    model = cli_model or settings.model
    provider = cli_provider or settings.provider or default_provider
    if provider == "fake":
        raise SettingsError(REMOVED_PROVIDER_ERROR)
    if provider is None:
        if model is None:
            raise ProviderMissing(
                "no provider or model is configured; choose claude, codex or ollama "
                "with --provider or settings.toml"
            )
        try:
            provider = provider_for_model(model)
        except ValueError as exc:
            raise SettingsError(
                f"cannot derive a provider from configured model {model!r}; "
                "choose claude, codex or ollama"
            ) from exc
    if model is not None and (provider == "openai" or model.startswith("openai:")):
        try:
            name = OpenAIModelName.parse(model)
        except ValueError as exc:
            raise SettingsError(str(exc)) from None
        if name.profile not in settings.openai_endpoints:
            raise SettingsError("openai model requires a configured endpoint profile")
        if provider != "openai":
            raise SettingsError("canonical openai model requires the openai provider")
    if settings.enforce_approvals and cli_yolo is not None:
        raise SettingsError("--yolo and --no-yolo cannot override enforce_approvals")
    yolo = resolve_approval_default(settings.yolo, cli_yolo, settings.enforce_approvals) == "allow"
    token_budget = (
        cli_token_budget if cli_token_budget is not None else settings.token_budget
    )
    cli_allow = parse_tool_patterns(cli_tools, field="--tools")
    cli_deny = parse_tool_patterns(
        cli_disallowed_tools, field="--disallowed-tools"
    )
    return ResolvedConfig(
        provider=provider,
        model=model,
        yolo=yolo,
        token_budget=token_budget,
        theme=settings.theme,
        approval_allow=settings.approval_allow,
        approval_deny=settings.approval_deny,
        approval_ask=settings.approval_ask,
        keybindings=settings.keybindings,
        stream_stall_seconds=settings.stream_stall_seconds,
        stream_stall_retries=settings.stream_stall_retries,
        workspace_snapshot_cap=settings.workspace_snapshot_cap,
        auto_project=settings.auto_project is not False,
        inbox_enabled=settings.inbox_enabled is not False,
        code_mode_enabled=settings.code_mode_enabled,
        enforce_approvals=settings.enforce_approvals,
        agents_explicit_finish=settings.agents_explicit_finish is True,
        agents_max_depth=settings.agents_max_depth,
        agents_stall_notice_minutes=settings.agents_stall_notice_minutes,
        tool_allow=settings.tool_allow if cli_allow is None else cli_allow,
        tool_deny=settings.tool_deny if cli_deny is None else cli_deny,
        tool_allow_layers=(
            settings.tool_allow_layers if cli_allow is None else (cli_allow,)
        ),
        allow_hooks=(
            bool(settings.allow_hooks)
            if cli_allow_hooks is None
            else cli_allow_hooks
        ),
        allow_external_tools=bool(settings.allow_external_tools),
        memory_auto=(
            settings.memory_auto is not False
            if cli_auto_memory is None
            else cli_auto_memory
        ),
        memory_model=settings.memory_model or DEFAULT_MEMORY_MODEL,
        memory_token_threshold=settings.memory_token_threshold or 50_000,
        memory_idle_minutes=settings.memory_idle_minutes or 10,
        command_niceness=settings.command_niceness,
        retention_days=settings.retention_days,
        mcp_call_deadline_seconds=settings.mcp_call_deadline_seconds,
        mcp_max_wire_bytes=settings.mcp_max_wire_bytes,
        mcp_spill_after_bytes=settings.mcp_spill_after_bytes,
        otel_endpoint=settings.otel_endpoint,
        codex_proxy_configured=settings.codex_proxy is not None,
        voice_engine=settings.voice_engine,
        voice_model=settings.voice_model,
        configured_model=settings.model,
        model_explicit=cli_model is not None,
        openai_endpoints=settings.openai_endpoints,
        model_classes=settings.model_classes,
        model_class=settings.model_class,
        idle_compaction_tokens=settings.idle_compaction_tokens or 0,
    )


def _settings_path(base: str | Path | None) -> Path | None:
    if base is None:
        return None
    return Path(base).expanduser() / SETTINGS_FILENAME


def _display_path(path: Path) -> str:
    """Collapse ``$HOME`` prefixes to ``~/`` so notices do not leak layouts."""

    try:
        home = Path.home()
    except (RuntimeError, OSError):
        return str(path)
    try:
        relative = path.relative_to(home)
    except ValueError:
        return str(path)
    return f"~/{relative}"


def _parse(path: Path | None, notices: list[str]) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        notices.append(f"settings · could not read {_display_path(path)}: {exc}")
        return {}
    return _parse_bytes(raw, path, notices)


def _parse_bytes(raw: bytes, path: Path, notices: list[str]) -> dict[str, Any]:
    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise SettingsError(
            f"could not parse settings file {_display_path(path)}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        notices.append(
            f"settings · ignored {_display_path(path)}: top-level is not a table"
        )
        return {}
    return parsed


def _strip_unsafe_project_keys(
    data: dict[str, Any],
    path: Path | None,
    warnings: list[str],
) -> dict[str, Any]:
    unsafe = sorted(data.keys() - _PROJECT_SAFE_KEYS)
    if not unsafe:
        return data
    where = _display_path(path) if path is not None else "project settings"
    warnings.append(
        "settings · project layer cannot grant approvals or remap "
        "keybindings/theme; "
        f"ignoring {', '.join(unsafe)} in {where} (see docs)"
    )
    return {key: value for key, value in data.items() if key not in unsafe}


def _validate_policy_layer(
    data: Mapping[str, Any], path: Path | None
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    """Validate one trust layer before policy composition."""

    where = _display_path(path) if path is not None else "settings"

    def patterns(key: str) -> tuple[str, ...] | None:
        if key not in data:
            return None
        raw = data[key]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise SettingsError(
                f"invalid policy in {where}: {key} must be a list of patterns"
            )
        try:
            return validate_tool_patterns(raw, field=key)
        except (TypeError, ValueError) as exc:
            raise SettingsError(f"invalid policy in {where}: {exc}") from exc

    return patterns("tools"), patterns("disallowed_tools")


def _allow_pattern_is_narrower(pattern: str, parents: tuple[str, ...]) -> bool:
    """Return true only for simple, provable glob containment."""

    if not any(character in pattern for character in "*?["):
        return any(fnmatchcase(pattern, parent) for parent in parents)
    for parent in parents:
        if pattern == parent or parent == "*":
            return True
        if (
            pattern.endswith("*")
            and parent.endswith("*")
            and not any(character in pattern[:-1] for character in "?[")
            and not any(character in parent[:-1] for character in "?[")
            and pattern[:-1].startswith(parent[:-1])
        ):
            return True
    return False


def _merge_tool_policy(
    *,
    global_data: Mapping[str, Any],
    project_data: Mapping[str, Any],
    global_allow: tuple[str, ...] | None,
    project_allow: tuple[str, ...] | None,
    global_deny: tuple[str, ...] | None,
    project_deny: tuple[str, ...] | None,
    notices: list[str],
) -> tuple[
    tuple[str, ...] | None,
    tuple[tuple[str, ...], ...],
    tuple[str, ...],
]:
    """Compose untrusted project policy as an additional restriction."""

    allow_layers = tuple(
        layer for layer in (global_allow, project_allow) if layer is not None
    )
    effective_allow = allow_layers[-1] if allow_layers else None
    effective_deny = tuple(
        dict.fromkeys((*(global_deny or ()), *(project_deny or ())))
    )

    allow_widens = (
        "tools" in global_data
        and "tools" in project_data
        and bool(project_allow)
        and not all(
            _allow_pattern_is_narrower(pattern, global_allow or ())
            for pattern in project_allow
        )
    )
    deny_widens = (
        "disallowed_tools" in global_data
        and "disallowed_tools" in project_data
        and bool(global_deny)
        and not set(global_deny or ()).issubset(project_deny or ())
    )
    if allow_widens or deny_widens:
        notices.append(
            "settings · project tool policy cannot widen global policy; "
            "applying allowlists cumulatively and preserving global denials"
        )
    return effective_allow, allow_layers, effective_deny


def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def _validated_mcp_limits(value: object) -> MCPCallLimits:
    if not isinstance(value, Mapping):
        raise SettingsError("mcp settings must be a table")
    try:
        return MCPCallLimits(
            deadline_seconds=float(value.get("call_deadline_seconds", 300.0)),
            max_wire_bytes=int(value.get("max_wire_bytes", 64 * 1024 * 1024)),
            spill_after_bytes=int(value.get("spill_after_bytes", 256 * 1024)),
        )
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"invalid mcp settings: {exc}") from exc


def _validated_voice(voice: object) -> tuple[str, str]:
    if not isinstance(voice, Mapping) or set(voice) - _VOICE_KEYS:
        raise SettingsError("invalid voice settings")
    voice_engine = voice.get("engine", DEFAULT_VOICE_ENGINE)
    voice_model = voice.get("model", DEFAULT_VOICE_MODEL)
    if type(voice_engine) is not str or voice_engine != DEFAULT_VOICE_ENGINE:
        raise SettingsError(f"voice.engine must be '{DEFAULT_VOICE_ENGINE}'")
    if type(voice_model) is not str or voice_model != DEFAULT_VOICE_MODEL:
        raise SettingsError(f"voice.model must be '{DEFAULT_VOICE_MODEL}'")
    return voice_engine, voice_model


def _validated_web(web: object) -> tuple[int, int, tuple[str, ...] | None]:
    if not isinstance(web, Mapping) or set(web) - _WEB_KEYS:
        raise SettingsError("invalid web settings")
    port = web.get("port", DEFAULT_WEB_PORT)
    https_port = web.get("https_port", DEFAULT_WEB_HTTPS_PORT)
    for key, value in (("port", port), ("https_port", https_port)):
        if type(value) is not int or not 1 <= value <= 65535:
            raise SettingsError(f"web.{key} must be a TCP port from 1 to 65535")
    logins = web.get("allowed_logins")
    if logins is None:
        allowed_logins = None
    elif not isinstance(logins, list) or not all(
        type(login) is str and 0 < len(login) <= 254 and login.isprintable() and not any(c.isspace() for c in login)
        for login in logins
    ):
        raise SettingsError("web.allowed_logins must be a list of tailnet login names")
    else:
        allowed_logins = tuple(dict.fromkeys(logins))
    return port, https_port, allowed_logins


def _validate(
    data: Mapping[str, Any], notices: list[str], warnings: list[str]
) -> Settings:
    for key in data.keys() - _TOP_KEYS:
        notices.append(f"settings · ignored unknown key '{key}'")
    if data.get("provider") == "fake":
        raise SettingsError(REMOVED_PROVIDER_ERROR)
    provider = _validated_choice(data, "provider", _PROVIDER_CHOICES, notices)
    model = _validated_string(data, "model", notices)
    theme = _validated_string(data, "theme", notices)
    yolo = _validated_bool(data, "yolo", notices)
    enforce_approvals = data.get("enforce_approvals", False)
    if type(enforce_approvals) is not bool:
        raise SettingsError("enforce_approvals must be a boolean")
    token_budget = _validated_positive_int(data, "token_budget", notices)
    idle_compaction_tokens = _validated_idle_compaction_tokens(data, notices)
    if "compaction" in data:
        notices.append("settings · 'compaction' was removed; using eviction")
    stream_stall_seconds = _validated_positive_int(
        data, "stream_stall_seconds", notices
    )
    stream_stall_retries = _validated_nonnegative_int(
        data, "stream_stall_retries", notices
    )
    ollama_base_url = _validated_string(data, "ollama_base_url", notices)
    workspace_snapshot_cap = _validated_positive_int(
        data, "workspace_snapshot_cap", notices
    )
    auto_project = _validated_bool(data, "auto_project", notices)
    inbox_enabled = _validated_inbox(data, notices)
    anthropic_oauth_compat = _validated_anthropic(data, notices)
    agents_table = data.get("agents", {})
    if not isinstance(agents_table, Mapping) or set(agents_table) - _AGENTS_KEYS:
        raise SettingsError("invalid agents settings")
    agents_explicit_finish = agents_table.get("explicit_finish")
    if agents_explicit_finish is not None and type(agents_explicit_finish) is not bool:
        raise SettingsError("agents.explicit_finish must be a boolean")
    agents_max_depth = agents_table.get("max_depth", DEFAULT_MAX_AGENT_DEPTH)
    if type(agents_max_depth) is not int or not 0 <= agents_max_depth <= HARD_MAX_AGENT_DEPTH:
        raise SettingsError(
            f"agents.max_depth must be an integer from 0 to {HARD_MAX_AGENT_DEPTH}"
        )
    agents_stall_notice_minutes = agents_table.get(
        "stall_notice_minutes", DEFAULT_STALL_NOTICE_MINUTES
    )
    if type(agents_stall_notice_minutes) is not int or agents_stall_notice_minutes < 0:
        raise SettingsError("agents.stall_notice_minutes must be a nonnegative integer")
    allow_hooks = _validated_bool(data, "allow_hooks", notices)
    allow_external_tools = _validated_bool(data, "allow_external_tools", notices)
    code_mode = data.get("code_mode", {})
    if not isinstance(code_mode, Mapping) or set(code_mode) - {"enabled"}:
        raise SettingsError("invalid code_mode settings")
    code_mode_enabled = code_mode.get("enabled", True)
    if type(code_mode_enabled) is not bool:
        raise SettingsError("code_mode.enabled must be a boolean")
    memory = data.get("memory", {})
    if not isinstance(memory, Mapping):
        notices.append("settings · ignored key 'memory': expected table")
        memory = {}
    for key in memory.keys() - {"auto", "model", "token_threshold", "idle_minutes"}:
        notices.append(f"settings · ignored unknown key 'memory.{key}'")
    memory_auto = _validated_bool(memory, "auto", notices)
    memory_model = _validated_string(memory, "model", notices)
    memory_token_threshold = _validated_positive_int(
        memory, "token_threshold", notices
    )
    memory_idle_minutes = _validated_positive_int(memory, "idle_minutes", notices)
    commands = data.get("commands", {})
    if not isinstance(commands, Mapping):
        notices.append("settings · ignored key 'commands': expected table")
        commands = {}
    for key in commands.keys() - _COMMAND_KEYS:
        notices.append(f"settings · ignored unknown key 'commands.{key}'")
    retention = data.get("retention", {})
    if not isinstance(retention, Mapping):
        notices.append("settings · ignored key 'retention': expected table")
        retention = {}
    for key in retention.keys() - {"days"}:
        notices.append(f"settings · ignored unknown key 'retention.{key}'")
    retention_days = _validated_int_range(
        retention, "days", notices, minimum=0, maximum=3650, prefix="retention"
    )
    command_niceness = _validated_int_range(
        commands, "command_niceness", notices, minimum=0, maximum=19
    )
    sandbox_children, sandbox_write = _validated_sandbox(data, notices)
    otel = data.get("otel", {})
    if not isinstance(otel, Mapping) or set(otel) - {"endpoint"}:
        raise SettingsError("invalid otel settings")
    otel_endpoint = otel.get("endpoint")
    if otel_endpoint is not None:
        from ..telemetry import TelemetryError
        from ..telemetry.runtime import validate_loopback_endpoint

        try:
            validate_loopback_endpoint(otel_endpoint)
        except TelemetryError as exc:
            raise SettingsError(str(exc)) from None
    voice_engine, voice_model = _validated_voice(data.get("voice", {}))
    web_port, web_https_port, web_allowed_logins = _validated_web(data.get("web", {}))
    mcp = data.get("mcp", {})
    mcp_limits = _validated_mcp_limits(mcp)
    mcp = cast(Mapping[str, Any], mcp)
    for key in mcp.keys() - {"call_deadline_seconds", "max_wire_bytes", "spill_after_bytes"}:
        notices.append(f"settings · ignored unknown key 'mcp.{key}'")
    tool_allow = _validated_tool_patterns(data, "tools", notices, optional=True)
    tool_deny = _validated_tool_patterns(
        data, "disallowed_tools", notices, optional=False
    )
    allow, deny, ask = _validated_approval(data, notices, warnings)
    keybindings = _validated_keybindings(data, notices)
    model_classes = _validated_model_classes(data, notices)
    model_class = _validated_string(data, "model_class", notices)
    if model_class is not None and not is_valid_model_class_name(model_class):
        notices.append("settings · ignored key 'model_class': invalid class name")
        model_class = None
    return Settings(
        codex_proxy=_validated_codex_proxy(data),
        watch_github_app=_validated_watch(data),
        provider=provider,
        model=model,
        yolo=yolo,
        token_budget=token_budget,
        idle_compaction_tokens=idle_compaction_tokens,
        theme=theme,
        approval_allow=allow,
        approval_deny=deny,
        approval_ask=ask,
        keybindings=keybindings,
        stream_stall_seconds=stream_stall_seconds,
        stream_stall_retries=stream_stall_retries,
        workspace_snapshot_cap=workspace_snapshot_cap,
        ollama_base_url=ollama_base_url,
        auto_project=auto_project,
        inbox_enabled=inbox_enabled,
        code_mode_enabled=code_mode_enabled,
        enforce_approvals=enforce_approvals,
        anthropic_oauth_compat=anthropic_oauth_compat,
        agents_explicit_finish=agents_explicit_finish,
        agents_max_depth=agents_max_depth,
        agents_stall_notice_minutes=agents_stall_notice_minutes,
        tool_allow=tool_allow,
        tool_deny=tool_deny or (),
        tool_allow_layers=() if tool_allow is None else (tool_allow,),
        allow_hooks=allow_hooks,
        env_passthrough=_validated_env_passthrough(data, notices),
        allow_external_tools=allow_external_tools,
        memory_auto=memory_auto,
        memory_model=memory_model,
        memory_token_threshold=memory_token_threshold,
        memory_idle_minutes=memory_idle_minutes,
        retention_days=30 if retention_days is None else retention_days,
        sandbox_children=sandbox_children,
        sandbox_write=sandbox_write,
        command_niceness=10 if command_niceness is None else command_niceness,
        mcp_call_deadline_seconds=mcp_limits.deadline_seconds,
        mcp_max_wire_bytes=mcp_limits.max_wire_bytes,
        mcp_spill_after_bytes=mcp_limits.spill_after_bytes,
        otel_endpoint=otel_endpoint,
        voice_engine=voice_engine,
        voice_model=voice_model,
        web_port=web_port,
        web_https_port=web_https_port,
        web_allowed_logins=web_allowed_logins,
        openai_endpoints=_openai_endpoints(data.get("openai", {})),
        model_classes=model_classes,
        model_class=model_class,
    )


def _validated_sandbox(
    data: Mapping[str, Any], notices: list[str]
) -> tuple[bool, tuple[str, ...]]:
    """``[sandbox]``: ``children`` (default on) and ``write``, extra absolute or ``~`` roots."""

    table = data.get("sandbox", {})
    if not isinstance(table, Mapping):
        notices.append("settings · ignored key 'sandbox': expected table")
        table = {}
    for key in table.keys() - {"children", "write"}:
        notices.append(f"settings · ignored unknown key 'sandbox.{key}'")
    children = _validated_bool(table, "children", notices)
    extras = []
    for path in _validated_str_list("sandbox.write", table.get("write"), notices):
        if path.startswith(("/", "~")):
            extras.append(path)
        else:
            notices.append(f"settings · ignored sandbox.write entry {path!r}: expected an absolute or ~ path")
    return children is not False, tuple(extras)


def _validated_env_passthrough(
    data: Mapping[str, Any], notices: list[str]
) -> tuple[str, ...]:
    raw = data.get("env_passthrough", [])
    if not isinstance(raw, list) or any(
        not isinstance(name, str) or _ENV_NAME.fullmatch(name) is None for name in raw
    ):
        notices.append(
            "settings · ignored key 'env_passthrough': "
            "expected a list of exact environment variable names"
        )
        return ()
    return tuple(raw)


def _validated_inbox(
    data: Mapping[str, Any], notices: list[str]
) -> bool | None:
    if "inbox" not in data:
        return None
    table = data["inbox"]
    if not isinstance(table, Mapping):
        notices.append("settings · ignored key 'inbox': expected table")
        return None
    for key in table.keys() - _INBOX_KEYS:
        notices.append(f"settings · ignored unknown key 'inbox.{key}'")
    return _validated_bool(table, "enabled", notices)


def _validated_anthropic(
    data: Mapping[str, Any], notices: list[str]
) -> bool | None:
    if "anthropic" not in data:
        return None
    table = data["anthropic"]
    if not isinstance(table, Mapping):
        notices.append("settings · ignored key 'anthropic': expected table")
        return None
    for key in table.keys() - _ANTHROPIC_KEYS:
        notices.append(f"settings · ignored unknown key 'anthropic.{key}'")
    return _validated_bool(table, "oauth_compat", notices)


def _validated_tool_patterns(
    data: Mapping[str, Any],
    key: str,
    notices: list[str],
    *,
    optional: bool,
) -> tuple[str, ...] | None:
    if key not in data:
        return None if optional else ()
    raw = data[key]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or any(
        type(item) is not str for item in raw
    ):
        _validated_str_list(key, raw, notices)
        return None if optional else ()
    try:
        return validate_tool_patterns(raw, field=key)
    except (TypeError, ValueError) as exc:
        notices.append(f"settings · ignored key '{key}': {exc}")
        return None if optional else ()


def _validated_string(
    data: Mapping[str, Any], key: str, notices: list[str]
) -> str | None:
    if key not in data:
        return None
    value = data[key]
    if type(value) is not str:
        notices.append(f"settings · ignored key '{key}': expected string")
        return None
    return value


def _validated_choice(
    data: Mapping[str, Any],
    key: str,
    choices: frozenset[str],
    notices: list[str],
) -> str | None:
    value = _validated_string(data, key, notices)
    if value is None:
        return None
    if value not in choices:
        notices.append(
            f"settings · ignored key '{key}': "
            f"{value!r} not in {sorted(choices)}"
        )
        return None
    return value


def _validated_bool(
    data: Mapping[str, Any], key: str, notices: list[str]
) -> bool | None:
    if key not in data:
        return None
    value = data[key]
    if type(value) is not bool:
        notices.append(f"settings · ignored key '{key}': expected boolean")
        return None
    return value


def _validated_int_range(
    data: Mapping[str, Any],
    key: str,
    notices: list[str],
    *,
    minimum: int,
    maximum: int,
    prefix: str = "commands",
) -> int | None:
    if key not in data:
        return None
    value = data[key]
    if type(value) is not int or not minimum <= value <= maximum:
        notices.append(
            f"settings · ignored key '{prefix}.{key}': "
            f"expected integer from {minimum} to {maximum}"
        )
        return None
    return value


def _validated_positive_int(
    data: Mapping[str, Any], key: str, notices: list[str]
) -> int | None:
    if key not in data:
        return None
    value = data[key]
    if type(value) is not int or value <= 0:
        notices.append(f"settings · ignored key '{key}': expected positive integer")
        return None
    return value


def _validated_nonnegative_int(
    data: Mapping[str, Any], key: str, notices: list[str]
) -> int | None:
    if key not in data:
        return None
    value = data[key]
    if type(value) is not int or value < 0:
        notices.append(f"settings · ignored key '{key}': expected nonnegative integer")
        return None
    return value


def _validated_idle_compaction_tokens(data: Mapping[str, Any], notices: list[str]) -> int | None:
    # a tiny T makes every idle turn end prepare and plan an eviction
    value = _validated_nonnegative_int(data, "idle_compaction_tokens", notices)
    if value is not None and 0 < value < _IDLE_COMPACTION_MIN_TOKENS:
        notices.append(
            f"settings · ignored key 'idle_compaction_tokens': expected 0 (off) "
            f"or at least {_IDLE_COMPACTION_MIN_TOKENS}"
        )
        return None
    return value


def _validated_approval(
    data: Mapping[str, Any], notices: list[str], warnings: list[str]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if "approval" not in data:
        return (), (), ()
    table = data["approval"]
    if not isinstance(table, Mapping):
        notices.append("settings · ignored key 'approval': expected table")
        return (), (), ()
    for key in table.keys() - _APPROVAL_KEYS:
        notices.append(f"settings · ignored unknown key 'approval.{key}'")
    return tuple(
        _validated_rules(
            f"approval.{key}",
            _validated_str_list(f"approval.{key}", table.get(key), notices),
            warnings,
        )
        for key in ("allow", "deny", "ask")
    )


def _validated_rules(
    label: str,
    entries: tuple[str, ...],
    warnings: list[str],
) -> tuple[str, ...]:
    """Keep only entries that parse as ``tool`` or ``tool(pattern)``."""

    kept: list[str] = []
    for entry in entries:
        try:
            parse_approval_rule(entry)
        except ValueError as exc:
            warnings.append(f"settings · dropped {label} entry: {exc}")
            continue
        kept.append(entry)
    return tuple(kept)


def _validated_str_list(
    label: str,
    value: Any,
    notices: list[str],
) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        notices.append(f"settings · ignored key '{label}': expected list of strings")
        return ()
    entries: list[str] = []
    for item in value:
        if type(item) is not str:
            notices.append(
                f"settings · ignored key '{label}': every entry must be a string"
            )
            return ()
        entries.append(item)
    return tuple(entries)


def _validated_keybindings(
    data: Mapping[str, Any], notices: list[str]
) -> Mapping[str, Any]:
    if "keybindings" not in data:
        return _EMPTY_MAPPING
    value = data["keybindings"]
    if not isinstance(value, Mapping):
        notices.append("settings · ignored key 'keybindings': expected table")
        return _EMPTY_MAPPING
    entries: dict[str, str] = {}
    for name, binding in value.items():
        if type(binding) is not str:
            notices.append(
                f"settings · ignored key 'keybindings.{name}': expected string"
            )
            continue
        entries[name] = binding
    if not entries:
        return _EMPTY_MAPPING
    return MappingProxyType(entries)


def _validated_model_class_entries(
    name: str, raw: object, notices: list[str]
) -> tuple[str, ...] | None:
    if type(raw) is not list or not raw:
        notices.append(
            f"settings · ignored key 'model_classes.{name}': "
            "expected non-empty list of strings"
        )
        return None
    if any(type(item) is not str or not item.strip() for item in raw):
        notices.append(
            f"settings · ignored key 'model_classes.{name}': "
            "every entry must be a non-empty string"
        )
        return None
    deduped: list[str] = []
    for item in raw:
        if item in deduped:
            notices.append(
                f"settings · ignored duplicate model {item!r} in 'model_classes.{name}'"
            )
            continue
        deduped.append(item)
    return tuple(deduped)


def _validated_model_classes(
    data: Mapping[str, Any], notices: list[str]
) -> Mapping[str, tuple[str, ...]]:
    """``[model_classes]``: table of class name -> non-empty list of distinct model strings."""

    if "model_classes" not in data:
        return _EMPTY_MAPPING
    table = data["model_classes"]
    if not isinstance(table, Mapping):
        notices.append("settings · ignored key 'model_classes': expected table")
        return _EMPTY_MAPPING
    classes: dict[str, tuple[str, ...]] = {}
    for name, raw in table.items():
        if not is_valid_model_class_name(name):
            notices.append(
                f"settings · ignored key 'model_classes.{name}': invalid class name"
            )
            continue
        entries = _validated_model_class_entries(name, raw, notices)
        if entries is not None:
            classes[name] = entries
    if not classes:
        return _EMPTY_MAPPING
    return MappingProxyType(classes)


__all__ = [
    "SETTINGS_FILENAME",
    "LoadedSettings",
    "ResolvedConfig",
    "Settings",
    "load_settings",
    "resolve",
]
