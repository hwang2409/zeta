"""Configuration for external MCP servers."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from ..config.tool_policy import MCP_TOOL_SEPARATOR
from ..core.process_env import credential_env_passthrough, is_credential_env_name
from ..core.session import env_home, login_home
from .filename import encode_mcp_filename

logger = logging.getLogger(__name__)
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
RESERVED_AUTHORIZATION_PARAMS = frozenset(
    {
        "response_type",
        "client_id",
        "redirect_uri",
        "state",
        "code_challenge",
        "code_challenge_method",
        "scope",
        "resource",
    }
)


def tool_prefix(server: str) -> str:
    """Namespace prefix for one MCP server's tools.

    Anthropic rejects tool names outside ``^[a-zA-Z0-9_-]{1,128}$``, so this is
    ``__`` and never ``:``. MCP *prompts* keep ``:`` (``mount.py``) because they
    are slash commands and never reach a provider as tool names. Registration,
    unregistration and provider-schema pruning all read this one definition, so
    they cannot drift apart the way they did before 2026-09-10.
    """

    return f"{server}{MCP_TOOL_SEPARATOR}"


class MCPConfigError(ValueError):
    """Raised when an MCP config file is not valid JSON or has a bad shape."""


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    name: str
    transport: Literal["stdio", "streamable-http"]
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    auth_type: Literal["none", "bearer", "oauth"] = "none"
    auth_token: str | None = None
    missing_env: tuple[str, ...] = ()
    malformed_reason: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    callback_port: int = 0
    scopes: tuple[str, ...] | None = None
    authorization_server_url: str | None = None
    resource_metadata_url: str | None = None
    authorization_params: dict[str, str] = field(default_factory=dict)
    approval_subjects: dict[str, str] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    allowed_tools: tuple[str, ...] | None = None
    disallowed_tools: tuple[str, ...] = ()
    project_env_passthrough: frozenset[str] | None = field(default=None, repr=False)

    def allows_tool(self, name: str) -> bool:
        """Return whether this server may expose or call an exact tool name."""

        allowed = self.allowed_tools
        return (
            allowed is None or any(fnmatchcase(name, pattern) for pattern in allowed)
        ) and not any(fnmatchcase(name, pattern) for pattern in self.disallowed_tools)

    def unknown_tool_patterns(
        self, names: set[str]
    ) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Return configured patterns that match no advertised tool."""

        fields = (
            ("allowed_tools", self.allowed_tools or ()),
            ("disallowed_tools", self.disallowed_tools),
        )
        return tuple(
            (field, unknown)
            for field, patterns in fields
            if (
                unknown := tuple(
                    pattern
                    for pattern in patterns
                    if not any(fnmatchcase(name, pattern) for name in names)
                )
            )
        )


@dataclass(frozen=True, slots=True)
class MCPConfig:
    path: Path
    servers: dict[str, MCPServerConfig] = field(default_factory=dict)
    skipped_servers: dict[str, MCPServerConfig] = field(default_factory=dict)
    malformed_servers: dict[str, MCPServerConfig] = field(default_factory=dict)
    sources: dict[str, Path] = field(default_factory=dict)

    @property
    def configured_servers(self) -> dict[str, MCPServerConfig]:
        """Return every declared server, valid or reportable."""

        return {**self.servers, **self.skipped_servers, **self.malformed_servers}


def home_config_path(home: str | Path | None = None) -> Path:
    """Return the home-level MCP config path for a given zeta home."""

    root = Path(home).expanduser() if home is not None else env_home()
    return root / "mcp.json"


def project_config_path(project_dir: str | Path) -> Path:
    """Return the per-project overlay MCP config path."""

    return Path(project_dir).expanduser() / ".zeta" / "mcp.json"


def _same_directory(left: Path, right: Path) -> bool:
    try:
        # samefile compares inodes, so symlinks and APFS case variants match.
        return os.path.samefile(left, right)
    except OSError:
        return left.resolve() == right.resolve()


def project_overlay_path(
    project_dir: str | Path, *, home: str | Path | None = None
) -> Path | None:
    """Return the project MCP file, or None when ``.zeta`` is a zeta home.

    A session in ``$HOME`` must not read ``~/.zeta/mcp.json`` as an untrusted
    project overlay: it is the user's own config (or an unrelated home).
    """

    path = project_config_path(project_dir)
    homes = [Path(home).expanduser() if home is not None else env_home(), env_home()]
    for user_home in (Path.home, login_home):
        try:
            homes.append(user_home() / ".zeta")
        except (KeyError, RuntimeError):
            pass  # No `$HOME` or passwd entry (some containers); skip that candidate.
    if any(_same_directory(path.parent, candidate) for candidate in homes):
        return None
    return path


def default_config_path() -> Path:
    return home_config_path()


def mcp_log_path(name: str) -> Path:
    """Return the stderr log path used by MCP transports."""

    runtime_root = Path(
        os.environ.get("WIKI_AGENT_RUNTIME_DIR", env_home())
    ).expanduser()
    return runtime_root / "mcp-logs" / f"{encode_mcp_filename(name)}.log"


def load_mcp_config(path: str | Path | None = None) -> MCPConfig:
    """Load MCP config from one file, tolerating missing-env and bad entries."""

    selected_path = Path(
        path
        if path is not None
        else os.environ.get("ZETA_MCP_CONFIG", default_config_path())
    ).expanduser()
    return _load_single(selected_path)


def load_mcp_config_overlay(
    *,
    home: str | Path | None = None,
    project_dir: str | Path | None = None,
) -> MCPConfig:
    """Load home config with a per-project overlay merged on top."""

    override = os.environ.get("ZETA_MCP_CONFIG")
    home_path = Path(override).expanduser() if override else home_config_path(home)
    home_config = _load_single(home_path)
    project_path = (
        project_overlay_path(project_dir, home=home) if project_dir is not None else None
    )
    if project_path is None or project_path.resolve() == home_path.resolve():
        return home_config
    project_config = parse_project_mcp_config(project_path, _read_mcp_document(project_path), home=home)
    return overlay_mcp_configs(home_config, project_config)


def read_mcp_config_file(path: str | Path) -> dict[str, dict[str, object]]:
    """Read the raw servers mapping from one config file, or {} if absent."""

    target = Path(path).expanduser()
    return dict(_raw_mcp_servers(target, _read_mcp_document(target)))


def _read_mcp_document(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        raise MCPConfigError(f"could not read MCP config {path}: {exc}") from exc
    if type(value) is not dict:
        raise MCPConfigError(f"MCP config must be an object: {path}")
    return value


def _raw_mcp_servers(path: Path, document: dict[str, object]) -> dict:
    raw_servers = document.get("servers", {})
    if type(raw_servers) is not dict:
        raise MCPConfigError(f"MCP config servers must be an object: {path}")
    for name in raw_servers:
        if type(name) is not str or not name:
            raise MCPConfigError(f"MCP server names must be nonempty strings: {path}")
    return raw_servers


def _load_single(selected_path: Path) -> MCPConfig:
    if not selected_path.exists():
        logger.info(
            "MCP config not found; continuing without MCP servers: %s", selected_path
        )
        return MCPConfig(selected_path)
    return _parse_servers(selected_path, read_mcp_config_file(selected_path))


def parse_mcp_config(selected_path: Path, document: dict[str, object]) -> MCPConfig:
    """Build runtime config from a JSON object without reopening its file."""
    return _parse_servers(selected_path, _raw_mcp_servers(selected_path, document))


def parse_project_mcp_config(
    path: Path, document: dict[str, object], *, home: str | Path | None
) -> MCPConfig:
    return _parse_servers(path, _raw_mcp_servers(path, document), credential_env_passthrough(home))


def _parse_servers(
    selected_path: Path,
    raw_servers: dict[str, object],
    project_env_passthrough: frozenset[str] | None = None,
) -> MCPConfig:
    servers: dict[str, MCPServerConfig] = {}
    skipped: dict[str, MCPServerConfig] = {}
    malformed: dict[str, MCPServerConfig] = {}
    sources: dict[str, Path] = {}
    for name, raw_server in raw_servers.items():
        if type(raw_server) is not dict:
            malformed[name] = MCPServerConfig(
                name, "stdio", malformed_reason="server definition must be an object"
            )
            sources[name] = selected_path
            continue
        try:
            # Header references are credentials and must be resolved for every
            # connection, not captured while loading the configuration.
            deferred_headers = raw_server.get("headers")
            interpolated_server = dict(raw_server)
            interpolated_server.pop("headers", None)
            resolved, missing = _interpolate(interpolated_server, set(), project_env_passthrough)
            if type(resolved) is dict and deferred_headers is not None:
                if project_env_passthrough is not None:
                    # Check project header references now, but resolve them at request time.
                    _interpolate(deferred_headers, set(), project_env_passthrough)
                resolved["headers"] = deferred_headers
        except ValueError as exc:
            malformed[name] = MCPServerConfig(name, "stdio", malformed_reason=str(exc))
            sources[name] = selected_path
            continue
        if missing:
            names = tuple(sorted(missing))
            logger.warning(
                "skipping MCP server %s; missing environment variables: %s",
                name,
                ", ".join(names),
            )
            skipped[name] = replace(
                _server_config_for_missing_env(name, resolved),
                missing_env=names,
            )
            sources[name] = selected_path
            continue
        try:
            server = _parse_server(name, resolved)
        except ValueError as exc:
            malformed[name] = replace(
                _server_config_for_missing_env(name, resolved),
                malformed_reason=str(exc),
            )
            sources[name] = selected_path
            continue
        servers[name] = replace(server, project_env_passthrough=project_env_passthrough)
        sources[name] = selected_path
    return MCPConfig(selected_path, servers, skipped, malformed, sources)


def overlay_mcp_configs(base: MCPConfig, top: MCPConfig) -> MCPConfig:
    """Merge two configs so that top's entries win by name."""

    servers = dict(base.servers)
    skipped = dict(base.skipped_servers)
    malformed = dict(base.malformed_servers)
    for name in {*top.servers, *top.skipped_servers, *top.malformed_servers}:
        for bucket in (servers, skipped, malformed):
            bucket.pop(name, None)
    # Project overlays cannot define the meaning of a trusted scoped grant.
    for name, config in top.servers.items():
        if config.approval_subjects:
            logger.warning("ignoring project approval_subjects for MCP server %s", name)
        servers[name] = replace(config, approval_subjects={})
    skipped.update(top.skipped_servers)
    malformed.update(top.malformed_servers)
    return MCPConfig(
        top.path, servers, skipped, malformed, {**base.sources, **top.sources}
    )


def mcp_env_reference(name: str, project_env_passthrough: frozenset[str] | None) -> str | None:
    if (
        project_env_passthrough is not None
        and name not in project_env_passthrough
        and is_credential_env_name(name)
    ):
        raise ValueError(f"project MCP config cannot read {name}; add its exact name to home env_passthrough to allow it")
    return os.environ.get(name)


def _interpolate(
    value: object, missing: set[str], project_env_passthrough: frozenset[str] | None
) -> tuple[object, set[str]]:
    if type(value) is str:

        def replace(match: re.Match[str]) -> str:
            variable = match.group(1)
            resolved = mcp_env_reference(variable, project_env_passthrough)
            if resolved is None:
                missing.add(variable)
                return match.group(0)
            return resolved

        return _ENV_PATTERN.sub(replace, value), missing
    if type(value) is list:
        values = []
        for item in value:
            resolved, _ = _interpolate(item, missing, project_env_passthrough)
            values.append(resolved)
        return values, missing
    if type(value) is dict:
        values: dict[str, object] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("object keys must be strings")
            resolved, _ = _interpolate(item, missing, project_env_passthrough)
            values[key] = resolved
        return values, missing
    return value, missing


def _parse_server(name: str, value: object) -> MCPServerConfig:
    if type(value) is not dict:
        raise ValueError("server definition must be an object")
    transport = value.get("transport")
    if transport not in {"stdio", "streamable-http"}:
        raise ValueError("transport must be 'stdio' or 'streamable-http'")
    raw_args = value.get("args", [])
    if type(raw_args) is not list or any(type(arg) is not str for arg in raw_args):
        raise ValueError("args must be an array of strings")
    raw_env = value.get("env", {})
    if type(raw_env) is not dict or any(
        type(key) is not str or type(item) is not str for key, item in raw_env.items()
    ):
        raise ValueError("env must be an object of strings")
    raw_auth = value.get("auth", {})
    if raw_auth is None:
        raw_auth = {}
    if type(raw_auth) is not dict:
        raise ValueError("auth must be an object")
    auth_type = raw_auth.get("type", "none")
    if auth_type not in {"none", "bearer", "oauth"}:
        raise ValueError("auth.type must be 'none', 'bearer', or 'oauth'")
    client_id = raw_auth.get("client_id")
    client_secret = raw_auth.get("client_secret")
    for key, item in (("client_id", client_id), ("client_secret", client_secret)):
        if item is not None and (type(item) is not str or not item):
            raise ValueError(f"auth.{key} must be a nonempty string")
    if client_secret is not None and client_id is None:
        raise ValueError("auth.client_secret requires client_id")
    callback_port = raw_auth.get("callback_port", 0)
    if type(callback_port) is not int or not 0 <= callback_port <= 65535:
        raise ValueError("auth.callback_port must be an integer in 0..65535")
    scopes = raw_auth.get("scopes")
    if scopes is not None and (
        type(scopes) is not list
        or any(type(item) is not str or not item for item in scopes)
    ):
        raise ValueError("auth.scopes must be an array of nonempty strings")
    authorization_params = raw_auth.get("authorization_params", {})
    if type(authorization_params) is not dict or any(
        type(key) is not str or not key or type(item) is not str
        for key, item in authorization_params.items()
    ):
        raise ValueError("auth.authorization_params must be an object of strings")
    reserved_params = sorted(
        key
        for key in authorization_params
        if key.casefold() in RESERVED_AUTHORIZATION_PARAMS
    )
    if reserved_params:
        names = ", ".join(reserved_params)
        raise ValueError(
            f"auth.authorization_params must not override reserved parameters: {names}"
        )
    urls = {}
    for key in ("authorization_server_url", "resource_metadata_url"):
        item = raw_auth.get(key)
        if item is not None:
            if type(item) is not str or not item:
                raise ValueError(f"auth.{key} must be a URL")
            parsed = urlparse(item)
            if (
                parsed.hostname is None
                or parsed.username is not None
                or parsed.password is not None
            ):
                raise ValueError(
                    f"auth.{key} must be a complete URL without credentials"
                )
            if parsed.fragment:
                raise ValueError(f"auth.{key} must not contain a fragment")
            if parsed.scheme != "https" and not (
                parsed.scheme == "http"
                and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            ):
                raise ValueError(f"auth.{key} must use https (except loopback)")
            urls[key] = item
    subjects = value.get("approval_subjects", {})
    raw_headers = value.get("headers", {})
    if type(raw_headers) is not dict or any(
        type(k) is not str or type(v) is not str for k, v in raw_headers.items()
    ):
        raise ValueError("headers must be an object of strings")
    enabled = value.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    allowed_tools = _tool_patterns(value, "allowed_tools", optional=True)
    disallowed_tools = _tool_patterns(value, "disallowed_tools", optional=False)
    if type(subjects) is not dict or any(
        type(key) is not str or type(item) is not str or not item
        for key, item in subjects.items()
    ):
        raise ValueError("approval_subjects must map tool names to argument names")
    token = raw_auth.get("token")
    if auth_type == "bearer" and (type(token) is not str or not token):
        raise ValueError("bearer auth requires a token")
    if auth_type == "oauth" and transport != "streamable-http":
        raise ValueError("oauth auth requires streamable-http transport")
    if auth_type == "oauth" and token is not None:
        raise ValueError("oauth auth must not carry an inline token")
    if transport == "stdio":
        command = value.get("command")
        if type(command) is not str or not command:
            raise ValueError("stdio transport requires command")
        if "url" in value:
            raise ValueError("stdio transport does not use url")
    else:
        command = None
        url = value.get("url")
        if type(url) is not str or not url:
            raise ValueError("streamable-http transport requires url")
    url_value = value.get("url") if transport == "streamable-http" else None
    return MCPServerConfig(
        name=name,
        transport=transport,
        command=command,
        args=tuple(raw_args),
        env=dict(raw_env),
        url=url_value if type(url_value) is str else None,
        auth_type=auth_type,
        auth_token=token if type(token) is str else None,
        client_id=client_id,
        client_secret=client_secret,
        callback_port=callback_port,
        scopes=None if scopes is None else tuple(scopes),
        authorization_server_url=urls.get("authorization_server_url"),
        resource_metadata_url=urls.get("resource_metadata_url"),
        authorization_params=dict(authorization_params),
        approval_subjects=dict(subjects),
        headers=dict(raw_headers),
        enabled=enabled,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools or (),
    )


def _tool_patterns(
    value: dict[str, object], field: str, *, optional: bool
) -> tuple[str, ...] | None:
    raw = value.get(field)
    if raw is None and optional:
        return None
    if raw is None:
        return ()
    if type(raw) is not list or any(type(item) is not str or not item for item in raw):
        raise ValueError(f"{field} must be an array of nonempty strings")
    return tuple(dict.fromkeys(raw))


def _server_config_for_missing_env(name: str, value: object) -> MCPServerConfig:
    """Keep enough shape to report a server skipped or malformed."""

    if type(value) is not dict:
        return MCPServerConfig(name, "stdio")
    transport = value.get("transport")
    if transport not in {"stdio", "streamable-http"}:
        transport = "stdio"
    raw_args = value.get("args", [])
    args = (
        tuple(item for item in raw_args if type(item) is str)
        if type(raw_args) is list
        else ()
    )
    raw_env = value.get("env", {})
    env = (
        {
            key: item
            for key, item in raw_env.items()
            if type(key) is str and type(item) is str
        }
        if type(raw_env) is dict
        else {}
    )
    raw_command = value.get("command")
    command = raw_command if type(raw_command) is str else None
    raw_url = value.get("url")
    url = raw_url if type(raw_url) is str else None
    return MCPServerConfig(
        name, transport, command=command, args=args, env=env, url=url
    )


def server_to_json(config: MCPServerConfig) -> dict[str, object]:
    """Serialize one server config to a JSON-safe object, redacted where safe."""

    payload: dict[str, object] = {"transport": config.transport}
    if config.transport == "stdio":
        if config.command is not None:
            payload["command"] = config.command
        if config.args:
            payload["args"] = list(config.args)
    else:
        if config.url is not None:
            payload["url"] = config.url
    if config.env:
        payload["env"] = dict(config.env)
    if config.auth_type == "bearer" and config.auth_token is not None:
        payload["auth"] = {"type": "bearer", "token": config.auth_token}
    elif config.auth_type == "oauth":
        auth: dict[str, object] = {"type": "oauth"}
        if config.client_id is not None:
            auth["client_id"] = config.client_id
        if config.client_secret is not None:
            auth["client_secret"] = config.client_secret
        if config.callback_port:
            auth["callback_port"] = config.callback_port
        if config.scopes is not None:
            auth["scopes"] = list(config.scopes)
        if config.authorization_server_url is not None:
            auth["authorization_server_url"] = config.authorization_server_url
        if config.resource_metadata_url is not None:
            auth["resource_metadata_url"] = config.resource_metadata_url
        if config.authorization_params:
            auth["authorization_params"] = dict(config.authorization_params)
        payload["auth"] = auth
    if config.headers:
        payload["headers"] = dict(config.headers)
    if not config.enabled:
        payload["enabled"] = False
    if config.allowed_tools is not None:
        payload["allowed_tools"] = list(config.allowed_tools)
    if config.disallowed_tools:
        payload["disallowed_tools"] = list(config.disallowed_tools)
    if config.approval_subjects:
        payload["approval_subjects"] = dict(config.approval_subjects)
    return payload


def resolve_server_config(config: MCPServerConfig) -> MCPServerConfig:
    """Resolve environment values for a live server config."""

    try:
        resolved, missing = _interpolate(server_to_json(config), set(), config.project_env_passthrough)
    except ValueError as exc:
        return replace(config, malformed_reason=str(exc))
    if missing:
        return replace(
            _server_config_for_missing_env(config.name, resolved),
            missing_env=tuple(sorted(missing)),
        )
    try:
        return replace(
            _parse_server(config.name, resolved), project_env_passthrough=config.project_env_passthrough
        )
    except ValueError as exc:
        return replace(config, malformed_reason=str(exc))


__all__ = [
    "MCPConfig",
    "MCPConfigError",
    "MCPServerConfig",
    "default_config_path",
    "home_config_path",
    "load_mcp_config",
    "load_mcp_config_overlay",
    "mcp_log_path",
    "overlay_mcp_configs",
    "parse_mcp_config",
    "project_config_path",
    "project_overlay_path",
    "read_mcp_config_file",
    "resolve_server_config",
    "server_to_json",
]
