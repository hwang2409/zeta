"""Build child runtimes and compose their isolated project context."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..accounts import AccountCredentialLockTimeoutError
from ..config.settings import Settings, SettingsError, load_settings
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
from ..durable_roles.records import RoleError
from ..media.image_policy import image_policy_for_provider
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
from ..runtime.offload import await_joined_offload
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
from ..tools._shared.write_scope import (
    ChildWriteScope,
    child_write_scope,
    production_temp_roots,
)
from ..tools.agent import ChildApprovalPolicy
from ..tools.ask_parent import register_ask_parent
from ..tools.finish import bind_finish_checks
from ..tools.finish import register as register_finish
from . import budget
from .background_lifecycle import _complete_despite_cancellation
from .child_run_owner import ChildControlError
from .explicit_finish import eligible as explicit_finish_eligible
from .explicit_finish import register_handoff
from .presets import AgentPreset, compose_system_prompt, resolve_child_profile_tools

if TYPE_CHECKING:
    from ..core.store import ConversationStore
    from ..runtime.loop import AgentLoop
    from .child_run_owner import ChildRunTransitionOwner
    from .source_recovery import SourceRecovery
    from .turn_limit import ChildTurnControl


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
    loop: AgentLoop | SourceRecovery, model: str, *, pinned_context: Any = None
) -> tuple[CompletionBackend | None, str | ChildControlError | None]:
    """Resolve a distinct backend owner, or refuse before construction."""
    from .source_recovery import recovery_source_of

    recovery_source = recovery_source_of(loop)
    if recovery_source is not None:
        recovery_source.assert_authorized()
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
    if recovery_source is not None:
        if context is None and provider in {"claude", "codex", "openai"}:
            return None, "agent error: original account authority required"
        if context is not None and (
            context.home.absolute() != recovery_source.source.home.absolute()
            or context.metadata.session_id != recovery_source.source.root_id
            or context.metadata.project_id != recovery_source.source.project_id
        ):
            raise RoleError("role source recovery unavailable")
    try:
        account_kwargs = context.backend_kwargs(provider, model) if context is not None else {}
        if recovery_source is not None:
            account_kwargs["home"] = recovery_source.source.home
        account = account_kwargs.get("account")
        if account is not None and (refusal := context.model_refusal(provider, model, account)) is not None:
            return None, ChildControlError("model_unavailable", detail=refusal.message(), refusal=refusal)
        store = credential_store(provider, **account_kwargs)
        if (error := child_credential_error(store, provider)) is not None:
            return None, error
    except RoleError:
        raise
    except AccountCredentialLockTimeoutError:
        return None, _credentials_busy()
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"agent error: could not start {provider} backend: {exc}"
    try:
        child_budget = effective_budget_for_model(
            provider, model, loop.context_assembler.token_budget
        )
        if provider == "openai":
            account_kwargs["require_credentials"] = True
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
        return accounts.child_snapshot(provider, model, spread=spread), None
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
    from .source_recovery import recovery_source_of

    recovery_source = recovery_source_of(loop)
    if recovery_source is not None:
        recovery_source.assert_authorized()
        zeta_home = recovery_source.source.home
    else:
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
            project_discovery=discovery,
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


def _build_write_scope(cwd: Path, child_key: str) -> ChildWriteScope:
    """The child's OS write scope from current global settings (blocking: git, mkdir)."""

    import zeta

    home = env_home()
    try:
        settings = load_settings(home=home).settings
    except SettingsError:
        settings = Settings()  # a broken settings edit keeps the default: sandboxed
    try:
        return child_write_scope(
            cwd, Path.home(), home, settings, zeta.__file__, production_temp_roots(), child_key
        )
    except OSError as error:
        # Fail open and show it: a scope that cannot be built must not stop the child.
        return ChildWriteScope("unavailable", f"scope build failed: {error.strerror or error}")


class ChildRecoveryPolicyError(ValueError):
    """A policy conflict with a safe, user-facing recovery reason."""


async def _build_child_loop(
    loop: AgentLoop | SourceRecovery,
    *,
    child_backend: CompletionBackend | None,
    child_store: ConversationStore,
    child_instance_id: str,
    child_depth: int,
    preset: AgentPreset,
    model: object,
    cwd_override: Path | None,
    follow_up_loop: bool,
    description: str,
    child_account_context: Any,
    run_owner: ChildRunTransitionOwner,
    child_turn_control: ChildTurnControl | None = None,
    recovered_explicit_finish: bool | None = None,
) -> tuple[AgentLoop, ChildApprovalPolicy | None]:
    """Build the child under current policy for both spawn and recovery."""
    child_registry: ToolRegistry | None = None
    child_policy: ChildApprovalPolicy | None = None
    child_loop: AgentLoop | None = None
    write_scope: ChildWriteScope | None = None

    async def close_construction(*, background_task_cause: str) -> None:
        if child_loop is not None:
            await child_loop.close(background_task_cause=background_task_cause)
        elif is_owned_completion_backend(child_backend):
            await loop.close_backend(child_backend, stage="child_construction")
        if child_registry is not None:
            await child_registry.close(background_task_cause=background_task_cause)
        elif write_scope is not None:
            await asyncio.to_thread(write_scope.release)

    try:
        recovering = recovered_explicit_finish is not None
        explicit_finish = (
            explicit_finish_eligible(
                global_enabled=loop.explicit_finish,
                preset=preset,
                background=follow_up_loop,
            )
            if recovered_explicit_finish is None
            else recovered_explicit_finish
        )
        runtime_tool_names = {"ask_parent"} if follow_up_loop and preset.harness is None else set()
        if explicit_finish and preset.harness is None:
            runtime_tool_names.update(("finish", "agent_handoff"))
        policy_allowed_runtime_names = frozenset(
            name
            for name in runtime_tool_names
            if loop.tool_registry.tool_is_allowed_by_policy(name)
        )
        try:
            excluded_names, profile_tool_allow = resolve_child_profile_tools(
                preset=preset,
                policy_allowed_names=loop.tool_registry.policy_allowed_registered_names,
                runtime_tool_names=policy_allowed_runtime_names,
            )
        except ValueError as exc:
            if recovering:
                raise ChildRecoveryPolicyError(
                    "current tool policy cannot satisfy the saved profile's required tools"
                ) from exc
            raise
        if preset.harness is not None:
            excluded_names = loop.tool_registry.registered_names
            profile_tool_allow = frozenset()
        child_provider = getattr(child_backend, "provider", None)
        child_image_policy = (
            image_policy_for_provider(child_provider)
            if isinstance(child_provider, str)
            else loop.tool_registry.image_policy
        )
        # External harness children run no zeta tools, so they get no scope.
        write_scope = None if preset.harness is not None else await asyncio.to_thread(
            _build_write_scope, cwd_override or loop.tool_registry.cwd, child_store.session_id
        )
        child_registry = loop.tool_registry.clone_for_session(
            child_store,
            exclude_names=excluded_names,
            exclude_mcp_servers=set(loop._mcp_bindings),
            profile_tool_allow=profile_tool_allow,
            cwd=cwd_override,
            image_policy=child_image_policy,
            write_scope=write_scope,
        )
        if child_account_context is not None:
            child_registry.account_context = child_account_context
        elif preset.harness is not None:
            child_registry.account_context = None
        loop._background_owner.leases(child_store).callback(
            child_registry.background_tasks.release_directory
        )
        if follow_up_loop and preset.harness is None:
            register_ask_parent(
                child_registry,
                channel=loop._background_owner.conversation_channel,
                child_instance_id=child_instance_id,
            )
        parent_policy = loop.tool_registry.approval_policy
        if parent_policy is not None:
            child_policy = ChildApprovalPolicy(
                parent_policy,
                child_store,
                description,
                child_instance_id,
                parent_cwd=loop.tool_registry.cwd,
                child_cwd=child_registry.cwd,
            )
            child_registry.set_approval_policy(child_policy)
        from ..runtime.loop import AgentLoop

        child_model, child_budget = _child_model_and_budget(
            loop, child_backend, child_provider, model
        )

        def record_child_usage(usage: Mapping[str, Any]) -> None:
            model = getattr(child_loop.backend, "model", None) if child_loop is not None else None  # after a switch, the new model
            loop.context_assembler.record_descendant_usage(
                {**usage, "_zeta_model": usage.get("_zeta_model", model or child_model)}
            )

        from .source_recovery import recovery_source_of

        recovery_source = recovery_source_of(loop)
        child_context = await await_joined_offload(
            _child_base_system_prompt, loop, cwd_override, child_registry
        )
        child_scope = None if recovery_source is not None else getattr(loop, "_live_config_scope", None)
        child_context = _compose_child_project_context(
            child_context,
            preset,
            explicit_finish=explicit_finish,
        )
        child_loop = AgentLoop(
            child_backend,
            child_store,
            registry=child_registry,
            skill_catalog=child_registry.skill_catalog,
            max_turns=None,
            token_budget=child_budget,
            retained_tail=loop.context_assembler.retained_tail,
            runtime_prompt=RuntimePrompt(
                child_context.system_prompt, child_context.prompt_components
            ),
            agent_catalog=child_registry.agent_catalog,
            skip_mcp_mount=True,
            agent_depth=child_depth,
            max_agent_depth=budget.depth_limit(
                loop.max_agent_depth, preset.max_child_depth
            ),
            agent_instance_id=child_instance_id,
            root_project_id=loop.root_project_id,
            root_session_dir=loop.root_session_dir,
            session_tree_budget=await loop.prepare_session_tree_budget(),
            project_registry=loop.project_registry,
            child_lineage_publisher=loop._child_lineage_publisher,
            background_owner=loop._background_owner,
            usage_sink=record_child_usage,
            child_turn_control=child_turn_control,
            live_config_home=child_scope.home if child_scope is not None else None,
            live_config_project_dir=(
                child_scope.project_dir if child_scope is not None else None
            ),
            configured_model=loop.configured_model,
            telemetry=loop.telemetry,
            capture_recorder=loop.capture_recorder,
        )
        child_loop._recovery_source = recovery_source

        if not recovering:
            child_loop.agent_profile = preset.name

        inherited_prompt = cwd_override is None or same_physical_path(
            cwd_override, loop.store.cwd
        )
        child_loop._configure_project_context_recovery(
            registry=loop.project_registry,
            project_id=loop.root_project_id,
            health=child_context.health,
            prepare=partial(
                _prepare_child_project_context,
                loop, cwd_override, child_registry, preset, explicit_finish,
            ),
            replace_component=("project_memory" if inherited_prompt else None),
        )
        child_loop._child_run_owner = run_owner
        child_loop.explicit_finish = explicit_finish
        child_loop.stall_notice_minutes = loop.stall_notice_minutes
        child_loop.one_shot = getattr(loop, "one_shot", False)
        child_loop.account_context = child_registry.account_context
        if child_loop.explicit_finish and preset.harness is not None:
            # An external child reports with a closing zeta-report block; it has no zeta tools.
            bind_finish_checks(child_loop)
        elif child_loop.explicit_finish:
            register_finish(child_registry, child_loop=child_loop)
            register_handoff(child_loop)
            # Only finish is required to complete the saved contract.
            if recovering and "finish" not in child_registry.registered_names:
                raise ChildRecoveryPolicyError(
                    "current policy blocks required explicit-finish tools: finish"
                )
        loop._background_owner.conversation_channel.register_loop(child_instance_id)
        await child_loop._ensure_step_delivery()
        if not recovering:
            # Fresh stores have no descendants to recover. Native children do
            # not run the frontend activation hook that marks the root ready.
            loop._background_owner.notification_recovery_ready(child_store)
        if loop.plan_mode:
            child_loop.set_plan_mode(True)
        child_loop.set_background_event_sink(loop._publish_background_event)
        return child_loop, child_policy
    except asyncio.CancelledError:
        cleanup = asyncio.create_task(
            close_construction(background_task_cause="child spawn setup canceled")
        )
        await _complete_despite_cancellation(cleanup)
        raise
    except BaseException:
        await close_construction(background_task_cause="child spawn setup failed")
        raise
