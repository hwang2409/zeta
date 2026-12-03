"""Trusted home-only launch configuration for external ACP agents."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..storage_format import StorageFormatError, reject_unknown_keys

ACP_AGENT_ARGUMENT = "agent"

_MAX_CONFIG_BYTES = 64 * 1024
_MAX_PROFILES = 32
_MAX_NAME_CHARS = 64
_MAX_COMMAND_CHARS = 4096
_MAX_ARGS = 32
_MAX_ARG_CHARS = 4096
_AGENT_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")


class ACPConfigError(ValueError):
    """The home ACP configuration could not be read or validated."""


@dataclass(frozen=True, slots=True)
class ACPAgentConfig:
    command: str
    args: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ACPToolConfig:
    agents: Mapping[str, ACPAgentConfig]
    notices: tuple[str, ...] = ()


def acp_tool_config(home: Path | None = None) -> ACPToolConfig:
    """Resolve enabled Agents and the bounded tool-load notice, if any."""
    try:
        agents = load_acp_config(home)
    except ACPConfigError as exc:
        return ACPToolConfig(MappingProxyType({}), (f"tools · delegate_acp disabled: {exc}",))
    if not agents:
        return ACPToolConfig(
            agents, ("tools · delegate_acp disabled: no enabled Agents in home acp.json",)
        )
    return ACPToolConfig(agents)


def load_acp_config(home: Path | None = None) -> Mapping[str, ACPAgentConfig]:
    """Return immutable enabled agents, empty if absent; raise on any invalid entry."""
    from ..core.session import env_home

    try:
        path = (env_home() if home is None else home) / "acp.json"
        with path.open("rb", buffering=0) as stream:
            data = stream.read(_MAX_CONFIG_BYTES + 1)
        if len(data) > _MAX_CONFIG_BYTES:
            raise ACPConfigError("Invalid ACP config")
        text = data.decode("utf-8")
    except FileNotFoundError:
        return MappingProxyType({})
    except (OSError, UnicodeError):
        raise ACPConfigError("cannot read home acp.json") from None

    try:
        root = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ACPConfigError("invalid JSON in home acp.json") from None
    return MappingProxyType(_parse_agents(root))


def _parse_agents(root: object) -> dict[str, ACPAgentConfig]:
    root_error = "acp.json must contain only an agents object"
    if not isinstance(root, dict) or "agents" not in root:
        raise ACPConfigError(root_error)
    try:
        reject_unknown_keys(root, "acp_config")
    except StorageFormatError:
        raise ACPConfigError(root_error) from None
    agents = root["agents"]
    if not isinstance(agents, dict):
        raise ACPConfigError("acp.json agents must be an object")

    if len(agents) > _MAX_PROFILES:
        raise ACPConfigError("Invalid ACP config")

    seen = set()
    enabled_agents = {}
    for name, entry in agents.items():
        if len(name) > _MAX_NAME_CHARS or not _AGENT_NAME.fullmatch(name):
            raise ACPConfigError("invalid agent identifier in acp.json")
        identity = name.casefold()
        if identity in seen:
            raise ACPConfigError("Invalid ACP config")
        seen.add(identity)
        config = _parse_entry(entry)
        if config is not None:
            enabled_agents[name] = config
    return dict(sorted(enabled_agents.items()))


def _parse_entry(entry: object) -> ACPAgentConfig | None:
    entry_error = "acp.json agent fields must be command, args, and optional enabled"
    if not isinstance(entry, dict):
        raise ACPConfigError(entry_error)
    try:
        reject_unknown_keys(entry, "acp_agent_config")
    except StorageFormatError:
        raise ACPConfigError(entry_error) from None
    command, args, enabled = entry.get("command"), entry.get("args"), entry.get("enabled", True)
    if (
        not isinstance(command, str)
        or len(command) > _MAX_COMMAND_CHARS
        or not command.strip()
        or "\0" in command
    ):
        raise ACPConfigError("acp.json agent command must be a non-empty executable string")
    if (
        not isinstance(args, list)
        or len(args) > _MAX_ARGS
        or any(not isinstance(arg, str) or len(arg) > _MAX_ARG_CHARS or "\0" in arg for arg in args)
    ):
        raise ACPConfigError("acp.json agent args must be an array of argument strings")
    if not isinstance(enabled, bool):
        raise ACPConfigError("acp.json agent enabled must be a boolean")
    return ACPAgentConfig(command, tuple(args)) if enabled else None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result
