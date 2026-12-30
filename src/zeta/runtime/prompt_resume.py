"""Safe prompt adoption when a persisted session starts a new run."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from ..core.project_context import (
    CONTEXT_BYTE_CAP,
    REPO_AGENTS_IGNORED_NOTICE,
    ProjectContext,
    ProjectDiscovery,
    _format_section,
    budget_memory_block,
    load_project_context,
    repo_agents_ignored_at,
)
from ..core.session import SessionManager, SessionMetadata
from ..core.store import ConversationStore
from ..core.store.prompt_composition import PromptComposition
from ..memory.entry_store import utc_now
from ..memory.prompt_projection import MEMORY_PROMPT_BYTE_CAP, render_entry_memory
from ..project_context.projection import (
    ProjectContextProjection,
    compose_with_stable_projection,
)
from ..project_registry import Project, ProjectRegistry
from ..skills import SkillCatalog, discover_session_skills
from ..skills.agent_catalog import AgentCatalog, discover_session_agents
from ..telemetry.facts import (
    Decision,
    DecisionFact,
    Kind,
    Operation,
    OperationOutcome,
    Result,
    ResumeBranch,
    ResumeNotice,
)
from ..telemetry.recorder import ObservationRecorder
from .project_registry_state import ProjectRegistryState
from .prompt import PromptFragment, RuntimePrompt, replace_owned_fragment

ContextLoader = Callable[..., ProjectContext]


@dataclass(frozen=True, slots=True)
class ResumedPrompt:
    """The complete prompt inputs adopted for one resumed runtime."""

    context: ProjectContext
    skill_catalog: SkillCatalog
    agent_catalog: AgentCatalog


def _catalogs(*, home: Path, repo_root: Path) -> tuple[SkillCatalog, AgentCatalog]:
    return (
        discover_session_skills(home=home, project_dir=repo_root),
        discover_session_agents(home=home, project_dir=repo_root),
    )


def _projected_memory_block(
    *,
    home: Path,
    project_id: str,
    projection: ProjectContextProjection,
    prefix: str,
    suffix: str,
) -> str:
    remaining = max(
        0,
        CONTEXT_BYTE_CAP
        - len(prefix.encode("utf-8"))
        - len(suffix.encode("utf-8")),
    )
    if projection.entry_memory is not None:
        return render_entry_memory(
            projection.entry_memory.state,
            now=utc_now(),
            byte_cap=min(MEMORY_PROMPT_BYTE_CAP, remaining),
        ).block
    return budget_memory_block(
        home, project_id, projection.memory, remaining
    )[0]


def _conservative_context(
    metadata: SessionMetadata,
    *,
    home: Path,
    project_features_enabled: bool,
    projection: ProjectContextProjection | None,
) -> ProjectContext:
    """Refresh only a digest-owned memory span and preserve all unknown bytes."""

    prompt = metadata.system_prompt
    offset = metadata.project_memory_offset
    length = metadata.project_memory_length
    digest = metadata.project_memory_digest
    owned = False
    if offset is not None and length is not None and digest is not None:
        end = offset + length
        owned = (
            offset >= 0
            and length >= 0
            and end <= len(prompt)
            and hashlib.sha256(prompt[offset:end].encode()).hexdigest() == digest
        )
    if (
        not project_features_enabled
        and owned
        and offset is not None
        and length is not None
    ):
        prompt = prompt[:offset] + prompt[offset + length :]
        offset = None
        length = None
        digest = None
    components = {
        key: dict(component) for key, component in metadata.prompt_components.items()
    }
    selected_memory_unavailable = (
        projection is not None
        and metadata.project_id is not None
        and (
            projection.session_project is None
            or (
                projection.health is not None
                and projection.health.project_id == metadata.project_id
                and projection.health.code
                in {
                    "malformed_project",
                    "malformed_memory",
                    "project_not_found",
                }
            )
        )
    )
    if (
        selected_memory_unavailable
        and owned
        and offset is not None
        and length is not None
    ):
        prompt = prompt[:offset] + prompt[offset + length :]
        empty_digest = hashlib.sha256(b"").hexdigest()
        if metadata.prompt_recipe is not None:
            # A pre-recipe session keeps its span only in the legacy fields.
            components["project_memory"] = {
                "offset": offset,
                "length": 0,
                "digest": empty_digest,
            }
        return ProjectContext(
            prompt,
            tuple(Path(path) for path in metadata.context_files),
            memory_offset=offset,
            memory_length=0,
            memory_project_id=metadata.project_id,
            memory_digest=empty_digest,
            has_override=metadata.prompt_recipe == "custom",
            prompt_recipe=metadata.prompt_recipe,
            prompt_components=components,
            health=projection.health,
        )
    refreshed = prompt
    if (
        project_features_enabled
        and owned
        and offset is not None
        and length is not None
        and metadata.project_id is not None
        and projection is not None
    ):
        prefix = prompt[:offset]
        suffix = prompt[offset + length :]
        refreshed = prefix + _projected_memory_block(
            home=home,
            project_id=metadata.project_id,
            projection=projection,
            prefix=prefix,
            suffix=suffix,
        ) + suffix
    if not project_features_enabled:
        components.pop("project_memory", None)
    if owned and offset is not None and length is not None:
        suffix_length = len(prompt) - offset - length
        new_length = len(refreshed) - offset - suffix_length
        new_digest = hashlib.sha256(
            refreshed[offset : offset + new_length].encode()
        ).hexdigest()
        if "project_memory" in components:
            components["project_memory"] = {
                "offset": offset,
                "length": new_length,
                "digest": new_digest,
            }
        length = new_length
        digest = new_digest
    return ProjectContext(
        refreshed,
        tuple(Path(path) for path in metadata.context_files),
        memory_offset=offset,
        memory_length=length,
        memory_project_id=metadata.project_id,
        memory_digest=digest,
        has_override=metadata.prompt_recipe == "custom",
        prompt_recipe=metadata.prompt_recipe,
        prompt_components=components,
    )


def _replace_context_skill_index(
    context: ProjectContext, catalog: SkillCatalog
) -> ProjectContext:
    components = {
        key: dict(component) for key, component in context.prompt_components.items()
    }
    had_memory_component = "project_memory" in components
    if (
        not had_memory_component
        and context.memory_offset is not None
        and context.memory_length is not None
        and context.memory_digest is not None
    ):
        components["project_memory"] = {
            "offset": context.memory_offset,
            "length": context.memory_length,
            "digest": context.memory_digest,
        }
    if "skill_index" not in components:
        notice = (
            "skills changed, but this session's prompt predates owned skill spans; "
            "restart the session to refresh its skill index"
        )
        notices = (
            context.notices if notice in context.notices else (*context.notices, notice)
        )
        return replace(context, notices=notices)
    updated = replace_owned_fragment(
        RuntimePrompt(context.system_prompt, components),
        "skill_index",
        PromptFragment(catalog.index(), {}),
    )
    prompt = updated.system_prompt
    assert isinstance(prompt, str)
    components = updated.prompt_components
    memory = components.get("project_memory")
    if memory is None:
        return replace(context, system_prompt=prompt, prompt_components=components)
    offset = int(memory["offset"])
    length = int(memory["length"])
    digest = str(memory["digest"])
    if not had_memory_component:
        del components["project_memory"]
    return replace(
        context,
        system_prompt=prompt,
        memory_offset=offset,
        memory_length=length,
        memory_digest=digest,
        prompt_components=components,
    )


def _adopted_context(
    metadata: SessionMetadata, notices: tuple[str, ...]
) -> ProjectContext:
    return ProjectContext(
        metadata.system_prompt,
        tuple(Path(path) for path in metadata.context_files),
        notices,
        memory_offset=metadata.project_memory_offset,
        memory_length=metadata.project_memory_length,
        memory_project_id=metadata.project_id,
        memory_digest=metadata.project_memory_digest,
        has_override=metadata.prompt_recipe == "custom",
        prompt_recipe=metadata.prompt_recipe,
        prompt_components={
            key: dict(component)
            for key, component in metadata.prompt_components.items()
        },
    )


def _project_instruction_notice(
    metadata: SessionMetadata, *, home: Path, cwd_project: Project | None
) -> str | None:
    if cwd_project is None:
        return None
    path = home / "projects" / cwd_project.project_id / "AGENTS.md"
    old_path = str(path)
    if old_path not in metadata.context_files:
        return None
    if not path.is_file():
        return "project instructions removed since this session started; using the current file"
    current = _format_section(path, path.read_text(encoding="utf-8"))
    if current not in metadata.system_prompt:
        return "project instructions changed since this session started; using the current file"
    return None


def _resume_composition(
    current: SessionMetadata,
    *,
    home: Path,
    repo_root: Path,
    project_discovery: ProjectDiscovery | None,
    inbox_enabled: bool,
    session_project: Project | None,
    cwd_project: Project | None,
    system_override: str | None,
    system_append: str | None,
    context_loader: ContextLoader,
    skills: SkillCatalog,
    agents: AgentCatalog,
    explicit_custom: bool,
    project_features_enabled: bool,
    registry: ProjectRegistry | ProjectRegistryState,
    projection: ProjectContextProjection | None,
) -> tuple[PromptComposition, ResumeBranch]:
    if explicit_custom:
        branch = ResumeBranch.EXPLICIT
    elif current.prompt_recipe == "default" or (current.prompt_recipe is None and not current.system_prompt):
        branch = ResumeBranch.DEFAULT
    else:
        branch = ResumeBranch.CONSERVATIVE
    if branch is not ResumeBranch.CONSERVATIVE:
        context = context_loader(
            cwd=Path(current.cwd),
            repo_root=repo_root,
            project_discovery=project_discovery,
            zeta_home=home,
            system_override=system_override,
            system_append=system_append,
            catalog=skills,
            session_project=session_project,
            cwd_project=cwd_project,
            inbox_enabled=inbox_enabled,
            registry=registry,
            project_projection=projection,
        )
    else:
        context = _conservative_context(
            current,
            home=home,
            project_features_enabled=project_features_enabled,
            projection=projection,
        )
        if current.prompt_recipe is not None:
            context = _replace_context_skill_index(context, skills)
    notices = list(context.notices)
    if REPO_AGENTS_IGNORED_NOTICE not in notices and repo_agents_ignored_at(
        cwd_project, Path(current.cwd).expanduser().resolve()
    ):
        notices.append(REPO_AGENTS_IGNORED_NOTICE)
    changed_notice = _project_instruction_notice(
        current, home=home, cwd_project=cwd_project
    )
    if changed_notice is not None and changed_notice not in notices:
        notices.append(changed_notice)
    context = replace(context, notices=tuple(notices))
    return PromptComposition(
        system_prompt=context.system_prompt,
        context_files=tuple(str(path) for path in context.files),
        skill_catalog=skills,
        agent_catalog=agents,
        prompt_recipe=context.prompt_recipe,
        prompt_components=context.prompt_components,
        project_memory_offset=context.memory_offset,
        project_memory_length=context.memory_length,
        project_memory_digest=context.memory_digest,
        notices=context.notices,
        home_instruction_revision=(
            context.home_instruction_revision
            if branch is ResumeBranch.DEFAULT and context.prompt_recipe == "default"
            else None
        ),
    ), branch


def _notice_kind(value: str) -> ResumeNotice:
    if value == REPO_AGENTS_IGNORED_NOTICE:
        return ResumeNotice.REPO_INSTRUCTIONS_IGNORED
    for prefix, kind in (
        ("project instructions changed", ResumeNotice.PROJECT_INSTRUCTIONS_CHANGED),
        ("project instructions removed", ResumeNotice.PROJECT_INSTRUCTIONS_REMOVED),
        ("skills changed, but this session's prompt predates", ResumeNotice.LEGACY_SKILL_INDEX),
        ("context · could not", ResumeNotice.IDENTITY_SEED_FAILED),
        ("context · walked instructions exceeded", ResumeNotice.INSTRUCTION_BUDGET),
        ("context · project memory exceeded", ResumeNotice.MEMORY_BUDGET),
        ("context · project memory unavailable", ResumeNotice.MEMORY_UNAVAILABLE),
    ):
        if value.startswith(prefix):
            return kind
    return ResumeNotice.OTHER


def resume_prompt(
    metadata: SessionMetadata,
    *,
    manager: SessionManager,
    store: ConversationStore,
    home: Path,
    repo_root: Path,
    inbox_enabled: bool,
    project_discovery: ProjectDiscovery | None = None,
    session_project: Project | None = None,
    cwd_project: Project | None = None,
    system_override: str | None = None,
    system_append: str | None = None,
    context_loader: ContextLoader = load_project_context,
    project_features_enabled: bool = True,
    registry: ProjectRegistry | ProjectRegistryState,
    project_projection: ProjectContextProjection | None = None,
    capture_home: Path | None = None,
) -> ResumedPrompt:
    """Classify, safely recompose, persist, and adopt one resumed prompt.

    A recorded default recipe is fully rebuilt. A recipe-less empty prompt is
    also default because it has no unknown bytes to preserve. Every other
    stored recipe uses the conservative flow: unknown prompt bytes remain
    unchanged and only a digest-validated project-memory span can be replaced.
    Explicit prompt flags are a new user-authored custom recipe rather than a
    default rebuild. ``repo_root`` scopes the catalogs; ``project_discovery``
    supplies the active checkout geometry for rebuilt instruction context.
    """

    explicit_custom = system_override is not None or system_append is not None
    skills, agents = _catalogs(home=home, repo_root=repo_root)

    compose_with = partial(
        _resume_composition,
        home=home,
        repo_root=repo_root,
        project_discovery=project_discovery,
        inbox_enabled=inbox_enabled,
        session_project=session_project,
        cwd_project=cwd_project,
        system_override=system_override,
        system_append=system_append,
        context_loader=context_loader,
        skills=skills,
        agents=agents,
        explicit_custom=explicit_custom,
        project_features_enabled=project_features_enabled,
        registry=registry,
    )
    projection = project_projection
    capture = manager.project_registry if projection is not None else None

    branch = ResumeBranch.ADOPTED

    def compose(current: SessionMetadata) -> PromptComposition:
        nonlocal projection, branch
        (composition, branch), projection = compose_with_stable_projection(
            capture,
            current.project_id,
            projection,
            lambda current_projection: compose_with(
                current, projection=current_projection
            ),
        )
        return composition

    owns_skill_index = metadata.prompt_recipe is not None
    composition = manager.resume_prompt_composition(metadata, store, compose)
    context = replace(
        _adopted_context(metadata, composition.notices),
        health=(projection.health if projection is not None else None),
        home_instruction_revision=(
            composition.home_instruction_revision
            if metadata.prompt_recipe == "default"
            else None
        ),
    )
    if owns_skill_index:
        context = _replace_context_skill_index(context, skills)
    resumed = ResumedPrompt(context, skills, agents)
    if capture_home is not None and (recorder := ObservationRecorder.capture(capture_home, metadata.session_id)) is not None:
        operation = recorder.begin_operation(Operation(Kind.SESSION))
        operation.decision(DecisionFact(Decision.RESUME, resume_branch=branch))
        for notice in dict.fromkeys(map(_notice_kind, resumed.context.notices)):
            operation.decision(DecisionFact(Decision.RESUME, resume_branch=branch, resume_notice=notice))
        operation.finish(OperationOutcome(Kind.SESSION, Result.SUCCESS))
    return resumed


__all__ = ["ResumedPrompt", "resume_prompt"]
