"""Local narrowing only; an upstream authority decision is always required."""

from __future__ import annotations

import os
import stat
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ..authority import wire
from ..authority.policy import Admission, AuthorityTarget
from ..config.tool_policy import ToolPolicy
from ..core.session_files import SessionError, child_directory
from ..core.session_operation.transaction import PreparedInitialSession
from ..core.session_tree_budget.ledger import BudgetError, BudgetLimits
from ..models.catalog import PROVIDERS
from ..project_schema import validate_project_id
from .request import (
    Action,
    Control,
    RegisteredSubdir,
    Spawn,
    bounded_text,
    launcher_id,
    subdir,
)

MAX_CONFIG_BYTES = 256 * 1024


class PolicyRefusal(ValueError):
    """Closed refusal; never includes input or local configuration text."""


@dataclass(frozen=True, slots=True)
class Tmux:
    zeta_executable: Path
    executable: Path
    socket: Path
    session: str


@dataclass(frozen=True, slots=True)
class Headless:
    zeta_executable: Path


@dataclass(frozen=True, slots=True)
class Launcher:
    adapter: Tmux | Headless
    profiles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Profile:
    projects: tuple[str, ...]
    provider: str
    default_model: str
    models: tuple[str, ...]
    approval_mode: str
    tools: ToolPolicy
    budget: BudgetLimits
    subdirs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Selection:
    project_id: str
    adapter: Tmux | Headless
    profile: Profile
    model: str
    config_digest: str

    def narrow(self, prepared: PreparedInitialSession, *, signed_budget: BudgetLimits) -> PreparedInitialSession:
        """Intersect profile with resolved local settings and the signed finite budget."""
        settings = prepared.settings
        if (prepared.project_id, settings.provider, settings.model) != (
            self.project_id, self.profile.provider, self.model,
        ):
            raise PolicyRefusal("policy_refused")
        modes = ("deny", "ask", "allow")
        approval = min((settings.approval_mode, self.profile.approval_mode), key=modes.index)
        budgets = (self.profile.budget, signed_budget)
        if settings.session_tree_budget is not None:
            budgets += (settings.session_tree_budget,)
        budget = BudgetLimits(min(b.request_limit for b in budgets), min(b.token_limit for b in budgets),
                              min(b.provider_turn_limit for b in budgets))
        return replace(prepared.narrow_tools(self.profile.tools), settings=replace(
            settings, approval_mode=approval, session_tree_budget=budget,
        ))


@dataclass(frozen=True, slots=True)
class NodeConfig:
    device_id: str
    max_active_launches: int
    launchers: Mapping[str, Launcher]
    profiles: Mapping[str, Profile]
    digest: str

    def select(self, request: Spawn) -> Selection:
        launcher = self.launchers.get(request.launcher_id)
        if launcher is None:
            raise PolicyRefusal("launcher_unavailable")
        profile = self.profiles.get(request.profile_id)
        if profile is None or request.profile_id not in launcher.profiles:
            raise PolicyRefusal("profile_unavailable")
        if request.project_id not in profile.projects:
            raise PolicyRefusal("policy_refused")
        if isinstance(request.workspace, RegisteredSubdir) and request.workspace.path not in profile.subdirs:
            raise PolicyRefusal("policy_refused")
        model = profile.default_model if request.model is None else request.model
        if model not in profile.models:
            raise PolicyRefusal("policy_refused")
        return Selection(request.project_id, launcher.adapter, profile, model, self.digest)


def require_launch_grant(
    request: Spawn | Control, *, admission: Admission, capability: str,
    signed_target: AuthorityTarget, local_target: AuthorityTarget,
    allowed_actions: frozenset[Action],
) -> None:
    """Narrow an exact upstream permit, never turn an admission into receipt proof.

    Caller must hold/prove the finalized outer receipt/effect and derive the action
    set from active signed and local constraints. Not a verifier or dispatch seam.
    """
    if (admission.result != "permit" or admission.principal != "front_door"
            or admission.authority != "agent_delegated"
            or capability != "work.request" or signed_target != local_target
            or local_target.session_id is None or local_target.attention_id is not None
            or local_target.project_id != request.project_id or request.action not in allowed_actions):
        raise PolicyRefusal("policy_refused")


def _list(value, max_count, item, *, required=False):
    wire.require(type(value) is list and int(required) <= len(value) <= max_count)
    parsed = tuple(item(entry) for entry in value)
    wire.require(len(set(parsed)) == len(parsed))
    return parsed


def _absolute(value: object) -> Path:
    text = bounded_text(value, 4096)
    path = Path(text)
    wire.require(path.is_absolute() and not text.startswith("//") and str(path) == text
                 and ".." not in path.parts)
    return path


def _launcher(row: dict) -> Launcher:
    wire.require(type(row) is dict)
    kind = wire.enum(row.get("kind"), ("tmux", "headless"))
    keys = "kind profile_ids zeta_executable"
    wire.exact(row, keys + " executable tmux_socket tmux_session" if kind == "tmux" else keys)
    zeta = _absolute(row["zeta_executable"])
    adapter = (Tmux(zeta, _absolute(row["executable"]), _absolute(row["tmux_socket"]),
                    bounded_text(row["tmux_session"], 256)) if kind == "tmux" else Headless(zeta))
    return Launcher(adapter, _list(row["profile_ids"], 64, launcher_id, required=True))


def _profile(row: dict) -> Profile:
    budgets = ["request_limit", "token_limit", "provider_turn_limit"]
    wire.require(type(row) is dict)
    keys = "projects provider default_model models approval_mode tool_deny registered_subdirs " + " ".join(budgets)
    wire.exact(row, keys + " tool_allow" if "tool_allow" in row else keys)
    models = _list(row["models"], 16, lambda v: bounded_text(v, 256), required=True)
    default = bounded_text(row["default_model"], 256)
    wire.require(default in models)
    def patterns(entries):
        return _list(entries, 128, lambda v: bounded_text(v, 256))

    return Profile(
        _list(row["projects"], 64, validate_project_id, required=True), wire.enum(row["provider"], PROVIDERS),
        default, models, wire.enum(row["approval_mode"], ("ask", "allow", "deny")),
        ToolPolicy.create(patterns(row["tool_allow"]) if "tool_allow" in row else None, patterns(row["tool_deny"])),
        BudgetLimits(**{k: row[k] for k in budgets}), _list(row["registered_subdirs"], 64, subdir),
    )


def _section(value, limit, parse):
    wire.require(type(value) is dict and len(value) <= limit)
    return MappingProxyType({launcher_id(key): parse(row) for key, row in value.items()})


def parse_node_config(data: bytes, *, device_id: str) -> NodeConfig:
    try:
        wire.require(type(data) is bytes and 0 < len(data) <= MAX_CONFIG_BYTES)
        row = wire.exact(tomllib.loads(data.decode("utf-8")), "version device_id max_active_launches launchers profiles")
        wire.require(type(row["version"]) is int and row["version"] == 1)
        wire.require(wire.device(row["device_id"]) == device_id)
        active = wire.integer(row["max_active_launches"], 1)
        wire.require(active <= 256)
        launchers = _section(row["launchers"], 32, _launcher)
        profiles = _section(row["profiles"], 64, _profile)
        wire.require(all(set(item.profiles) <= profiles.keys() for item in launchers.values()))
        return NodeConfig(device_id, active, launchers, profiles, wire.sha(wire.canonical(row)))
    except (ValueError, BudgetError, RecursionError):
        raise PolicyRefusal("launcher_unavailable") from None


def load_node_config(home_fd: int, *, device_id: str) -> NodeConfig:
    """Read an existing local config below a pinned home; never create anything."""
    try:
        with child_directory(home_fd, "mesh") as mesh:
            parent = os.fstat(mesh)
            wire.require(parent.st_uid == os.geteuid() and stat.S_IMODE(parent.st_mode) == 0o700)
            fd = os.open("node-launchers.toml", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=mesh)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                wire.require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                             and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600)
                data = stream.read(MAX_CONFIG_BYTES + 1)
                current = os.stat("node-launchers.toml", dir_fd=mesh, follow_symlinks=False)
                wire.require(os.path.samestat(info, current) and (
                    info.st_mtime_ns, info.st_ctime_ns, info.st_size,
                ) == (current.st_mtime_ns, current.st_ctime_ns, current.st_size))
        return parse_node_config(data, device_id=device_id)
    except (OSError, SessionError, ValueError):
        raise PolicyRefusal("launcher_unavailable") from None
