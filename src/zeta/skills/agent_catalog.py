"""Discover and load markdown sub-agent definitions for one session."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from pathlib import Path

from ..agent.budget import HARD_MAX_AGENT_DEPTH
from ..agent.presets import AGENT_PRESETS, AgentPreset, valid_max_turns
from ..models.catalog import provider_for_model
from ..models.classes import PACKAGED_MODEL_CLASSES, is_valid_model_class_name
from ..protocol.types import bounded_child_harness
from .discovery import (
    DiscoveryNotice,
    MarkdownDocument,
    discover_markdown,
    discover_session_items,
    snapshot_metadata,
    warn_discovery,
)

_logger = logging.getLogger(__name__)
AgentMeta = AgentPreset

_REMOVED_FALLBACK_NOTICE = "fallback_model was removed; use model_class"
_CLAUDE_TOOL_NAMES = {
    "Read": "read",
    "Grep": "search",
    "Edit": "edit",
    "Write": "write",
    "Bash": "bash",
    "WebFetch": "fetch",
    "WebSearch": "websearch",
    "TodoWrite": "todo",
}


@dataclass(frozen=True, slots=True)
class AgentCatalog:
    """The immutable agent definitions mounted into one session."""

    agents: tuple[AgentPreset, ...]
    notices: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> AgentCatalog:
        return cls(())

    def find(self, name: str) -> AgentPreset:
        for agent in self.agents:
            if agent.name == name:
                return agent
        available = ", ".join(agent.name for agent in self.agents) or "none"
        raise ValueError(f"unknown agent preset {name!r}; available presets: {available}")

    def names(self) -> list[str]:
        return [agent.name for agent in self.agents]

    def model_names(self) -> tuple[str, ...]:
        return tuple(sorted({agent.model for agent in self.agents if agent.model is not None}))

    def description(self) -> str:
        choices = "; ".join(
            f"{agent.name}: {agent.selection_guidance}" for agent in self.agents
        )
        return f"Choose one of: {choices}." if choices else "No agent presets are available."

    def to_snapshot(self) -> list[dict[str, object]]:
        """Return agent metadata without embedding prompt bodies."""

        snapshots = []
        for agent in self.agents:
            snapshot = snapshot_metadata(
                name=agent.name,
                description=agent.selection_guidance,
                source=agent.source,
                path=agent.path,
                root_name="agents_root",
                root=agent.agents_root,
            )
            snapshot.update(
                {
                    "tools": list(agent.tool_names)
                    if agent.tool_names is not None
                    else None,
                    "model": agent.model,
                    "preamble": agent.preamble,
                    "allow_delegation": agent.allow_delegation,
                    "accepts_follow_ups": agent.accepts_follow_ups,
                    "explicit_finish": agent.explicit_finish,
                    "max_turns": agent.max_turns,
                }
            )
            if agent.harness is not None:
                snapshot["harness"] = agent.harness
                snapshot.pop("tools", None)
                snapshot.pop("model", None)
            elif agent.model_class is not None:
                snapshot["model_class"] = agent.model_class
            if agent.requires_cwd:
                snapshot["requires_cwd"] = True
            snapshots.append(snapshot)
        return snapshots

    @classmethod
    def from_snapshot(cls, value: object) -> AgentCatalog:
        if type(value) is not list:
            raise ValueError("agent catalog snapshot must be a list")
        agents: list[AgentPreset] = []
        for item in value:
            if type(item) is not dict:
                raise ValueError("agent catalog snapshot entries must be mappings")
            name = item.get("name")
            description = item.get("description")
            tools = item.get("tools")
            model = item.get("model")
            model_class = item.get("model_class")
            harness = _external_harness(item)
            preamble = item.get("preamble", "")
            allow_delegation = item.get("allow_delegation", True)
            accepts_follow_ups = item.get("accepts_follow_ups", False)
            explicit_finish = item.get("explicit_finish", False)
            max_turns = item.get("max_turns")
            requires_cwd = item.get("requires_cwd", False)
            source = item.get("source", "")
            path = item.get("path")
            agents_root = item.get("agents_root")
            if agents_root is None and type(path) is str:
                agents_root = str(Path(path).parent)
            if (
                type(name) is not str
                or type(description) is not str
                or (
                    tools is not None
                    and (
                        type(tools) is not list
                        or any(type(tool) is not str for tool in tools)
                    )
                )
                or (model is not None and type(model) is not str)
                or (model_class is not None and type(model_class) is not str)
                or type(preamble) is not str
                or type(allow_delegation) is not bool
                or type(accepts_follow_ups) is not bool
                or type(explicit_finish) is not bool
                or type(requires_cwd) is not bool
                or (max_turns is not None and not valid_max_turns(max_turns))
                or type(source) is not str
                or (path is not None and type(path) is not str)
                or (agents_root is not None and type(agents_root) is not str)
            ):
                raise ValueError("agent catalog snapshot entry is invalid")
            agents.append(
                AgentPreset(
                    name=name,
                    tool_names=frozenset(tools) if tools is not None else None,
                    preamble=preamble,
                    prompt_suffix="",
                    selection_guidance=description,
                    model=model,
                    model_class=model_class,
                    source=source,
                    path=Path(path) if path is not None else None,
                    agents_root=Path(agents_root) if agents_root is not None else None,
                    allow_delegation=allow_delegation,
                    accepts_follow_ups=accepts_follow_ups,
                    explicit_finish=explicit_finish,
                    max_turns=max_turns,
                    requires_cwd=requires_cwd,
                    harness=harness,
                )
            )
        return cls(tuple(agents))


def _agents_dir(root: Path) -> Path:
    return root / "agents"


def _parse_tools(value: object, path: Path) -> frozenset[str] | None:
    if value is None:
        return None
    if type(value) is str:
        names = [name.strip() for name in value.split(",")]
    elif type(value) is list and all(type(name) is str for name in value):
        names = [name.strip() for name in value]
    else:
        raise ValueError(f"agent {path} frontmatter tools must be a list or string")
    if not names or any(not name for name in names):
        raise ValueError(f"agent {path} frontmatter tools must contain names")

    return frozenset(_CLAUDE_TOOL_NAMES.get(name, name) for name in names)


def _external_harness(metadata: dict) -> str | None:
    if "harness" not in metadata:
        return None
    harness = bounded_child_harness(metadata["harness"])
    if harness is None:
        raise ValueError("harness must be agy")
    if {"model", "model_class", "tools", "mcp_servers", "mcpServers"} & metadata.keys() or metadata.get("explicit_finish", False):
        raise ValueError("external profiles cannot declare model, model_class, tools, MCP servers, or explicit finish")
    return harness


def _warn_agent_notice(path: Path, error: str) -> DiscoveryNotice:
    message = DiscoveryNotice(f"agent {path}: {error}")
    message.path, message.error = path, error
    _logger.warning(message)
    return message


def _known_model_classes(home: str | Path | None) -> frozenset[str]:
    known = set(PACKAGED_MODEL_CLASSES)
    if home is not None:
        from ..config.settings import SettingsError, load_settings

        try:
            known.update(load_settings(home=home).settings.model_classes)
        except (OSError, SettingsError):
            pass
    return frozenset(known)


def build_agent(
    document: MarkdownDocument,
    source: str,
    notices: list[str] | None,
    *,
    known_model_classes: Collection[str] | None = None,
) -> AgentPreset:
    metadata = document.metadata
    name = metadata["name"]
    description = metadata["description"]
    harness = _external_harness(metadata)
    if "fallback_model" in metadata:
        notice = _warn_agent_notice(document.path, _REMOVED_FALLBACK_NOTICE)
        if notices is not None:
            notices.append(notice)
    model = metadata.get("model")
    model_class = metadata.get("model_class")
    if model is not None and model_class is not None:
        raise ValueError(
            f"agent {document.path} frontmatter cannot declare both model and model_class"
        )
    if model_class is not None and not is_valid_model_class_name(model_class):
        raise ValueError(
            f"agent {document.path} frontmatter model_class must be a nonempty class name"
        )
    if (
        model_class is not None
        and known_model_classes is not None
        and model_class not in known_model_classes
    ):
        notice = _warn_agent_notice(document.path, f"unknown model_class {model_class!r}")
        notice.error = "unknown model_class"
        if notices is not None:
            notices.append(notice)
    if model is not None and (type(model) is not str or not model.strip()):
        raise ValueError(f"agent {document.path} frontmatter model must be a nonempty string")
    if model is not None:
        try:
            provider_for_model(model)
        except ValueError:
            notice = warn_discovery(
                document.path,
                f"unknown model {model!r}; agent will inherit the parent model",
                "agent",
            )
            # Structured readers (the serve library catalog) get fixed text without the model value.
            notice.error = "unknown model; agent will inherit the parent model"
            if notices is not None:
                notices.append(notice)
            model = None
    allow_delegation = metadata.get("allow_delegation", True)
    if type(allow_delegation) is not bool:
        raise ValueError(
            f"agent {document.path} frontmatter allow_delegation must be a boolean"
        )
    accepts_follow_ups = metadata.get("accepts_follow_ups", False)
    if type(accepts_follow_ups) is not bool:
        raise ValueError(
            f"agent {document.path} frontmatter accepts_follow_ups must be a boolean"
        )
    explicit_finish = metadata.get("explicit_finish", False)
    if type(explicit_finish) is not bool:
        raise ValueError(
            f"agent {document.path} frontmatter explicit_finish must be a boolean"
        )
    # Opt in to requiring an explicit spawn directory instead of inheriting the parent's.
    requires_cwd = metadata.get("requires_cwd", False)
    if type(requires_cwd) is not bool:
        raise ValueError(
            f"agent {document.path} frontmatter requires_cwd must be a boolean"
        )
    max_turns = metadata.get("max_turns")
    if max_turns is not None and not valid_max_turns(max_turns):
        raise ValueError(
            f"agent {document.path} frontmatter max_turns must be a positive integer"
        )
    max_child_depth = metadata.get("max_child_depth")
    if max_child_depth is not None and (
        type(max_child_depth) is not int
        or not 0 <= max_child_depth <= HARD_MAX_AGENT_DEPTH
    ):
        raise ValueError(
            f"agent {document.path} frontmatter max_child_depth must be "
            f"an integer from 0 to {HARD_MAX_AGENT_DEPTH}"
        )
    assert isinstance(name, str)
    assert isinstance(description, str)
    return AgentPreset(
        name=name,
        tool_names=_parse_tools(metadata.get("tools"), document.path),
        preamble="",
        prompt_suffix=document.body,
        selection_guidance=description,
        model=model if isinstance(model, str) else None,
        model_class=model_class if isinstance(model_class, str) else None,
        path=document.entry_path.absolute(),
        source=source,
        agents_root=document.root,
        allow_delegation=allow_delegation,
        accepts_follow_ups=accepts_follow_ups,
        explicit_finish=explicit_finish,
        max_child_depth=max_child_depth,
        max_turns=max_turns,
        requires_cwd=requires_cwd,
        harness=harness,
    )


def discover_agents(
    root: Path,
    *,
    source: str,
    notices: list[str] | None = None,
    capture: Callable[[AgentPreset, MarkdownDocument], None] | None = None,
    agents_dir: Path | None = None,
    known_model_classes: Collection[str] | None = None,
) -> list[AgentPreset]:
    """Discover one tier of flat agent definitions."""

    agents_dir = agents_dir or _agents_dir(root)
    return discover_markdown(
        agents_dir,
        kind="agent",
        build=lambda document: build_agent(
            document, source, notices, known_model_classes=known_model_classes
        ),
        notices=notices,
        capture=capture,
    )


def discover_session_agents(
    *, home: str | Path | None = None, project_dir: str | Path | None = None,
    capture: Callable[[AgentPreset, MarkdownDocument], None] | None = None,
    known_model_classes: Collection[str] | None = None,
) -> AgentCatalog:
    """Discover packaged, home, and project agents for one session."""

    known = (
        frozenset(known_model_classes)
        if known_model_classes is not None
        else _known_model_classes(home)
    )
    agents, notices = discover_session_items(
        home=home,
        project_dir=project_dir,
        packaged=lambda _notices: [
            replace(preset, source="packaged") for preset in AGENT_PRESETS.values()
        ],
        discover=lambda root, source, notices: discover_agents(
            root,
            source=source,
            notices=notices,
            capture=capture,
            known_model_classes=known,
        ),
        warn_override=lambda agent: warn_discovery(
            agent.path or Path(agent.name),
            "custom definition overrides packaged preset",
            "agent",
        ),
    )
    return AgentCatalog(agents, notices)


def discover_packaged_agents() -> AgentCatalog:
    return discover_session_agents()


__all__ = [
    "AgentCatalog",
    "AgentMeta",
    "build_agent",
    "discover_agents",
    "discover_packaged_agents",
    "discover_session_agents",
]
