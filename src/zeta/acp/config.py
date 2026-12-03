"""Trusted home-only launch configuration for external ACP agents."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

_AGENT_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")


class ACPConfigError(ValueError):
    """The home ACP configuration could not be read or validated."""


@dataclass(frozen=True, slots=True)
class ACPAgentConfig:
    command: str
    args: tuple[str, ...]


def load_acp_config() -> Mapping[str, ACPAgentConfig]:
    """Return immutable enabled agents, empty if absent; raise on any invalid entry."""
    from ..core.session import env_home

    try:
        text = (env_home() / "acp.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return MappingProxyType({})
    except (OSError, UnicodeError):
        raise ACPConfigError("cannot read home acp.json") from None

    try:
        root = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ACPConfigError("invalid JSON in home acp.json") from None
    if not isinstance(root, dict) or root.keys() != {"agents"}:
        raise ACPConfigError("acp.json must contain only an agents object")
    agents = root["agents"]
    if not isinstance(agents, dict):
        raise ACPConfigError("acp.json agents must be an object")

    enabled_agents = {}
    for name, entry in agents.items():
        if not _AGENT_NAME.fullmatch(name):
            raise ACPConfigError("invalid agent identifier in acp.json")
        if not isinstance(entry, dict) or entry.keys() - {"command", "args", "enabled"}:
            raise ACPConfigError("acp.json agent fields must be command, args, and optional enabled")
        command, args, enabled = entry.get("command"), entry.get("args"), entry.get("enabled", True)
        if not isinstance(command, str) or not command.strip() or "\0" in command:
            raise ACPConfigError("acp.json agent command must be a non-empty executable string")
        if not isinstance(args, list) or any(not isinstance(arg, str) or "\0" in arg for arg in args):
            raise ACPConfigError("acp.json agent args must be an array of argument strings")
        if not isinstance(enabled, bool):
            raise ACPConfigError("acp.json agent enabled must be a boolean")
        if enabled:
            enabled_agents[name] = ACPAgentConfig(command, tuple(args))
    return MappingProxyType(enabled_agents)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result
