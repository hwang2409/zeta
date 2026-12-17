"""Compose isolated project context and guidance for one child runtime."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..accounts import AccountCredentialLockTimeoutError
from ..core.delivery_tool_policy import EXTERNAL_HARNESS_CODE, EXTERNAL_HARNESS_MESSAGE
from ..core.project_context import (
    ProjectContext,
    discover_project,
    load_project_context,
    resolve_project_context_from_projects,
)
from ..core.session import env_home, login_home
from ..core.session_tree_budget import ExternalHarnessBudgetRefusal
from ..core.slash import effective_budget_for_model
from ..models.catalog import provider_for_model
from ..path_identity import same_physical_path
from ..project_context.projection import (
    ProjectContextProjection,
    compose_with_stable_projection,
)
from ..protocol.types import (
    CompletionBackend,
    Message,
    MessageRole,
    TextContent,
    assistant_text,
    is_owned_completion_backend,
)
from ..providers.factory import build_backend, child_credential_error, credential_store
from ..runtime.prompt import (
    CHILD_PROFILE_BODY,
    PromptFragment,
    RuntimePrompt,
    child_profile_contribution,
    owned_fragment,
    owned_span,
    replace_owned_fragment,
)
from ..tools import ToolRegistry
from .child_run_owner import ChildControlError
from .presets import AgentPreset, compose_system_prompt

if TYPE_CHECKING:
    from ..runtime.loop import AgentLoop


async def external_spawn_refusal(loop: AgentLoop, *, controller: bool) -> dict[str, object] | None:
    """Refuse a harness before selecting it, using the caller's error shape."""
    if loop.tool_registry.delivery_policy is not None:
        if controller:
            raise ChildControlError(EXTERNAL_HARNESS_CODE, detail=EXTERNAL_HARNESS_MESSAGE)
        return {
            "content": [{"type": "text", "text": EXTERNAL_HARNESS_MESSAGE}],
            "isError": True,
            "structuredContent": {"error_code": EXTERNAL_HARNESS_CODE},
        }
    try:
        await loop.check_external_child_budget()
    except ExternalHarnessBudgetRefusal as exc:
        if controller:
            raise ChildControlError(exc.code, detail=str(exc)) from exc
        return {
            "content": [{"type": "text", "text": str(exc)}],
            "isError": True,
            "structuredContent": {"error_code": exc.code},
        }
    return None


def resolve_child_backend(
    loop: AgentLoop, model: str, *, pinned_context: Any = None
) -> tuple[CompletionBackend | None, str | ChildControlError | None]:
    """Resolve a distinct backend owner, or refuse before construction."""
    provider = None
    if model == getattr(loop.backend, "model", None):
        if not is_owned_completion_backend(loop.backend):
            return loop.backend, None
        provider = loop.backend.provider
    if provider is None:
        try:
            provider = provider_for_model(model)
        except ValueError as exc:
            return None, f"agent error: {exc}"
    context = pinned_context if pinned_context is not None else getattr(loop, "account_context", None)
    try:
        account_kwargs = context.backend_kwargs(provider) if context is not None else {}
        store = credential_store(provider, **account_kwargs)
        if (error := child_credential_error(store, provider)) is not None:
            return None, error
    except AccountCredentialLockTimeoutError:
        return None, _credentials_busy()
    try:
        child_budget = effective_budget_for_model(
            provider, model, loop.context_assembler.token_budget
        )
        backend, _ = build_backend(
            provider, model, token_budget=child_budget, **account_kwargs
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"agent error: could not start {provider} backend: {exc}"
    return backend, None


def _credentials_busy() -> ChildControlError:
    return ChildControlError(
        "operation_busy", detail="agent error: credentials are busy; retry starting the child"
    )


def snapshot_child_accounts(
    loop: AgentLoop, model: str, *, spread: bool
) -> tuple[Any, ChildControlError | None]:
    """Freeze the child's account pins before its backend is built from them."""
    accounts = getattr(loop, "account_context", None)
    if accounts is None:
        return None, None
    if model == getattr(loop.backend, "model", None):
        provider = getattr(loop.backend, "provider", None)
    else:
        try:
            provider = provider_for_model(model)
        except ValueError:
            return None, None  # resolve_child_backend names the bad model
    try:
        return accounts.child_snapshot(provider, spread=spread), None
    except AccountCredentialLockTimeoutError:
        return None, _credentials_busy()


async def refuse_held_child_backend(
    loop: AgentLoop, child_backend: object, accounts: Any
) -> str | None:
    """Refusal text when the child's own account has a long cached hold, read off-loop.

    On refusal, a backend built only for this child is closed before returning.
    """
    if accounts is None:
        return None
    refusal = await asyncio.to_thread(
        accounts.spawn_hold_refusal, getattr(child_backend, "provider", None)
    )
    if (
        refusal is not None
        and child_backend is not loop.backend
        and is_owned_completion_backend(child_backend)
    ):
        await loop.close_backend(child_backend, stage="child_construction")
    return refusal

def _load_child_project_context(
    loop: AgentLoop,
    cwd_override: str | None,
    child_registry: ToolRegistry | None,
    *,
    projection: ProjectContextProjection | None = None,
) -> ProjectContext:
    """Compose one child's project context through the tolerant projection."""

    if child_registry is not None:
        child_registry.verify_cwd_identity()
    child_cwd = Path(
        cwd_override
        or (child_registry.cwd if child_registry is not None else loop.store.cwd)
    )
    home_hint = loop.active_home
    zeta_home = Path(home_hint) if home_hint else env_home()
    discovery = discover_project(child_cwd, user_home=login_home())
    registry = loop.project_registry
    if projection is None and registry is not None:
        projection = registry.project_context_projection(loop.root_project_id)
    def compose(
        current_projection: ProjectContextProjection | None,
    ) -> ProjectContext:
        session_project = (
            current_projection.session_project
            if current_projection is not None
            else None
        )
        cwd_project = (
            resolve_project_context_from_projects(
                discovery, current_projection.projects
            )
            if current_projection is not None
            else None
        )
        return load_project_context(
            cwd=child_cwd,
            repo_root=discovery.primary_root or discovery.cwd,
            zeta_home=zeta_home,
            catalog=(
                child_registry.skill_catalog
                if child_registry is not None
                else loop.tool_registry.skill_catalog
            ),
            session_project=session_project,
            cwd_project=cwd_project,
            inbox_enabled=False,
            registry=loop.tool_registry.project_registry_state,
            project_projection=current_projection,
        )

    context, _ = compose_with_stable_projection(
        registry, loop.root_project_id, projection, compose
    )
    return context


def _child_base_system_prompt(
    loop: AgentLoop,
    cwd_override: str | None,
    child_registry: ToolRegistry | None = None,
) -> ProjectContext:
    """Preserve inherited bytes while giving every child its own health."""

    if cwd_override is not None and not same_physical_path(
        cwd_override, loop.store.cwd
    ):
        return _load_child_project_context(loop, cwd_override, child_registry)
    registry = getattr(loop, "project_registry", None)
    projection = (
        registry.project_context_projection(loop.root_project_id)
        if registry is not None
        else None
    )
    runtime_prompt = (
        loop._skill_prompt_base()
        if hasattr(loop, "_skill_prompt_base")
        else RuntimePrompt(loop.context_assembler.system_prompt, {})
    )
    prompt = runtime_prompt.system_prompt
    health = projection.health if projection is not None else None
    if (
        projection is not None
        and isinstance(prompt, str)
        and "project_memory" in runtime_prompt.prompt_components
    ):
        projected = _load_child_project_context(
            loop, cwd_override, child_registry, projection=projection
        )
        projected_prompt = RuntimePrompt(
            projected.system_prompt, projected.prompt_components
        )
        health = projected.health
        replacement = (
            owned_fragment(projected_prompt, "project_memory")
            if "project_memory" in projected.prompt_components
            else PromptFragment("", {})
        )
        runtime_prompt = replace_owned_fragment(
            runtime_prompt, "project_memory", replacement
        )
        prompt = runtime_prompt.system_prompt
    components = (
        {
            key: dict(component)
            for key, component in runtime_prompt.prompt_components.items()
        }
        if isinstance(prompt, str)
        else {}
    )
    return ProjectContext(
        cast(str, prompt),
        (),
        prompt_recipe="custom",
        prompt_components=components,
        health=health,
    )


_EXPLICIT_FINISH_GUIDANCE = (
    "With explicit finish enabled, this run ends only when you call the `finish` "
    "tool with `status` and `summary` (plus `verdict` and `head_sha` when they "
    "apply). Ending a turn without calling `finish` leaves you idle for "
    "follow-ups; call it when the contract's exit criteria are met or when you "
    "are blocked."
)


def _compose_child_project_context(
    context: ProjectContext,
    preset: AgentPreset,
    *,
    explicit_finish: bool = False,
) -> ProjectContext:
    """Apply child guidance while retaining owned-span locations."""

    prompt = _compose_child_system_prompt(
        context.system_prompt,
        preset,
        explicit_finish=explicit_finish,
    )
    shift = (
        len(preset.preamble) + 2 if preset.preamble and isinstance(prompt, str) else 0
    )
    components = {
        key: {**component, "offset": int(component["offset"]) + shift}
        for key, component in context.prompt_components.items()
        if key != CHILD_PROFILE_BODY and isinstance(prompt, str)
    }
    if preset.path is not None and preset.prompt_suffix:
        text = prompt if isinstance(prompt, str) else assistant_text(prompt)
        length = len(child_profile_contribution(preset.prompt_suffix))
        finish_length = len(_EXPLICIT_FINISH_GUIDANCE) + 2 if explicit_finish else 0
        span = owned_span(text, len(text) - finish_length - length, length)
        components[CHILD_PROFILE_BODY] = {
            "offset": span.offset,
            "length": span.length,
            "digest": span.digest,
        }
    return replace(
        context,
        system_prompt=cast(str, prompt),
        memory_offset=(
            context.memory_offset + shift if context.memory_offset is not None else None
        ),
        prompt_components=components,
    )


def _child_model_and_budget(
    loop: AgentLoop, child_backend: object, child_provider: object, model: object
) -> tuple[str, int]:
    child_model = getattr(child_backend, "model", None)
    if type(child_model) is not str or not child_model:
        child_model = model if type(model) is str and model else "unknown"
    backend_budget = getattr(child_backend, "token_budget", None)
    child_budget = loop.context_assembler.token_budget
    if type(backend_budget) is int and backend_budget > 0:
        child_budget = backend_budget
    elif isinstance(child_provider, str):
        child_budget = effective_budget_for_model(
            child_provider, child_model, child_budget
        )
    return child_model, child_budget


def _prepare_child_project_context(
    loop: AgentLoop,
    cwd_override: Path | None,
    child_registry: ToolRegistry,
    preset: AgentPreset,
    explicit_finish: bool,
    projection: ProjectContextProjection,
) -> ProjectContext:
    context = _load_child_project_context(
        loop,
        cwd_override,
        child_registry,
        projection=projection,
    )
    return _compose_child_project_context(
        context,
        preset,
        explicit_finish=explicit_finish,
    )


def _compose_child_system_prompt(
    system_prompt: str | Message,
    preset: AgentPreset,
    *,
    explicit_finish: bool = False,
) -> str | Message:
    """Apply the preset preamble and custom body to the child prompt."""

    composed = compose_system_prompt(system_prompt, preset.preamble)
    body = child_profile_contribution(preset.prompt_suffix)
    if explicit_finish:
        body += "\n\n" + _EXPLICIT_FINISH_GUIDANCE
    if not body:
        return composed
    if isinstance(composed, Message):
        if preset.path is None:
            body = body.removeprefix("\n\n")
        return Message(
            MessageRole.SYSTEM,
            [*composed.content, TextContent(body)],
            metadata=dict(composed.metadata),
        )
    return composed + body
