"""Resolve root-session profile and model-class overrides for serve, CLI, and TUI."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

from ..agent.presets import AgentPreset, compose_system_prompt
from ..config.settings import ResolvedConfig, Settings
from ..config.tool_policy import ToolPolicy
from ..core.project_context import ProjectContext
from ..models.catalog import provider_for_model
from ..models.classes import (
    PACKAGED_MODEL_CLASSES,
    is_valid_model_class_name,
    resolve_model_class,
)
from ..skills.agent_catalog import AgentCatalog, discover_session_agents
from .prompt import CHILD_PROFILE_BODY, child_profile_contribution

RootProfileReason = Literal["profile_not_found", "model_class_not_found", "invalid_profile"]


class RootProfileError(ValueError):
    """Typed refusal for an unknown or unusable root profile or model class."""

    def __init__(self, reason: RootProfileReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class RootProfileSelection:
    """Resolved root profile, model class, and derived initial model/provider."""

    preset: AgentPreset | None = None
    model_class: str | None = None
    # True when model_class (including None when explicit model or profile.model wins)
    # overrides settings.model_class for this session.
    model_class_override: bool = False
    model: str | None = None
    provider: str | None = None

    @property
    def profile_name(self) -> str | None:
        return None if self.preset is None else self.preset.name


def _provider_for(model: str | None) -> str | None:
    if model is None:
        return None
    try:
        return provider_for_model(model)
    except ValueError:
        return None


def _known_classes(model_classes: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
    return frozenset(PACKAGED_MODEL_CLASSES) | frozenset(model_classes)


def _require_model_class(name: str, known: frozenset[str]) -> None:
    if not is_valid_model_class_name(name) or name not in known:
        raise RootProfileError("model_class_not_found", f"unknown model class {name!r}")


def _pick_class_model(
    models: tuple[str, ...],
    selector: Callable[[tuple[str, ...]], str | None] | None,
) -> str | None:
    if not models:
        return None
    if selector is not None:
        picked = selector(models)
        if picked is not None:
            return picked
    return models[0]


def resolve_root_profile(
    *,
    profile: str | None,
    model_class: str | None,
    explicit_model: str | None,
    explicit_provider: str | None,
    settings: Settings,
    home: Path,
    repo_root: Path,
    agent_catalog: AgentCatalog | None = None,
    select_class_model: Callable[[tuple[str, ...]], str | None] | None = None,
) -> RootProfileSelection:
    """Resolve optional root ``profile`` and ``model_class`` with explicit ``model`` winning over both."""
    if profile is None and model_class is None:
        return RootProfileSelection()
    known = _known_classes(settings.model_classes)
    preset: AgentPreset | None = None
    if profile is not None:
        catalog = (
            agent_catalog
            if agent_catalog is not None
            else discover_session_agents(home=home, project_dir=repo_root, known_model_classes=known)
        )
        try:
            preset = catalog.find(profile)
        except ValueError:
            raise RootProfileError("profile_not_found", f"unknown profile {profile!r}") from None
        if preset.harness is not None:
            raise RootProfileError(
                "invalid_profile",
                f"external harness profile {profile!r} cannot be used for a root session",
            )
    if model_class is not None:
        _require_model_class(model_class, known)

    if explicit_model is not None:
        overrides_class = model_class is not None or (
            preset is not None and (preset.model is not None or preset.model_class is not None)
        )
        return RootProfileSelection(
            preset=preset,
            model_class=None,
            model_class_override=overrides_class,
            provider=_provider_for(explicit_model) if explicit_provider is None else None,
        )
    if model_class is not None:
        chosen_model = _pick_class_model(
            resolve_model_class(model_class, settings.model_classes),
            select_class_model,
        )
        return RootProfileSelection(
            preset=preset,
            model_class=model_class,
            model_class_override=True,
            model=chosen_model,
            provider=_provider_for(chosen_model) if explicit_provider is None else None,
        )
    if preset is not None and preset.model is not None:
        return RootProfileSelection(
            preset=preset,
            model_class=None,
            model_class_override=True,
            model=preset.model,
            provider=_provider_for(preset.model) if explicit_provider is None else None,
        )
    if preset is not None and preset.model_class is not None:
        _require_model_class(preset.model_class, known)
        chosen_model = _pick_class_model(
            resolve_model_class(preset.model_class, settings.model_classes),
            select_class_model,
        )
        return RootProfileSelection(
            preset=preset,
            model_class=preset.model_class,
            model_class_override=True,
            model=chosen_model,
            provider=_provider_for(chosen_model) if explicit_provider is None else None,
        )
    return RootProfileSelection(preset=preset)


def apply_profile_tools(config: ResolvedConfig, preset: AgentPreset) -> ResolvedConfig:
    """Narrow a root session's tool policy by ``preset`` (the same tool rules as a child preset)."""
    profile_allow = tuple(sorted(preset.tool_names)) if preset.tool_names is not None else None
    profile_deny = ("agent",) if not preset.allow_delegation else ()
    if profile_allow is None and not profile_deny:
        return config
    base = ToolPolicy.create(
        config.tool_allow,
        config.tool_deny,
        allow_layers=config.tool_allow_layers,
    )
    narrowed = base.narrowed_by(ToolPolicy.create(profile_allow, profile_deny))
    return replace(
        config,
        tool_allow=narrowed.allow,
        tool_deny=narrowed.deny,
        tool_allow_layers=narrowed.allow_layers,
    )


def apply_profile_prompt(context: ProjectContext, preset: AgentPreset) -> ProjectContext:
    """Apply ``preset`` preamble and custom body while keeping owned prompt spans valid."""
    if not preset.preamble and not preset.prompt_suffix:
        return context
    prompt = compose_system_prompt(context.system_prompt, preset.preamble)
    body = child_profile_contribution(preset.prompt_suffix)
    if body:
        prompt = cast(str, prompt) + body
    shift = len(preset.preamble) + 2 if preset.preamble and isinstance(prompt, str) else 0
    components = {
        key: {**component, "offset": int(component["offset"]) + shift}
        for key, component in context.prompt_components.items()
        if key != CHILD_PROFILE_BODY and isinstance(prompt, str)
    }
    return replace(
        context,
        system_prompt=cast(str, prompt),
        memory_offset=(
            context.memory_offset + shift if context.memory_offset is not None else None
        ),
        has_override=True,
        prompt_recipe="custom" if context.prompt_recipe is not None else None,
        prompt_components=components,
    )


def parse_slash_new_args(args: str) -> tuple[str | None, str | None]:
    """Parse ``/new [--profile <p>] [--class <c>]`` into ``(profile, model_class)``."""
    usage = "usage: /new [--profile <name>] [--class <name>]"
    stripped = args.strip()
    if not stripped:
        return None, None
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        raise ValueError(usage) from None
    profile: str | None = None
    model_class: str | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {"--profile", "--class"}:
            if index + 1 >= len(tokens):
                raise ValueError(usage)
            flag, value = token, tokens[index + 1]
            index += 2
        elif token.startswith(("--profile=", "--class=")):
            flag, value = token.split("=", 1)
            index += 1
        else:
            raise ValueError(usage)
        if not value:
            raise ValueError(usage)
        if flag == "--profile":
            if profile is not None:
                raise ValueError(usage)
            profile = value
        else:
            if model_class is not None:
                raise ValueError(usage)
            model_class = value
    return profile, model_class


def validate_slash_new_target(
    profile: str | None,
    model_class: str | None,
    *,
    agent_catalog: AgentCatalog,
    model_classes: Mapping[str, tuple[str, ...]],
) -> None:
    """In-memory validation for TUI ``/new`` before exiting the active session."""
    known = _known_classes(model_classes)
    preset: AgentPreset | None = None
    if profile is not None:
        try:
            preset = agent_catalog.find(profile)
        except ValueError:
            raise RootProfileError("profile_not_found", f"unknown profile {profile!r}") from None
        if preset.harness is not None:
            raise RootProfileError(
                "invalid_profile",
                f"external harness profile {profile!r} cannot be used for a root session",
            )
    if model_class is not None:
        _require_model_class(model_class, known)
    elif preset is not None and preset.model_class is not None:
        _require_model_class(preset.model_class, known)


__all__ = [
    "RootProfileError",
    "RootProfileReason",
    "RootProfileSelection",
    "apply_profile_prompt",
    "apply_profile_tools",
    "parse_slash_new_args",
    "resolve_root_profile",
    "validate_slash_new_target",
]
