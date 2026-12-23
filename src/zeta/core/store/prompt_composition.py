"""Persistence for session prompt recipes and composed snapshots."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ...locking import execution_lock
from ...skills import SkillCatalog
from ...skills.agent_catalog import AgentCatalog
from ...storage_format import StorageFormatError, reject_unknown_keys
from ..session_files import SessionError

logger = logging.getLogger(__name__)


def parse_prompt_recipe(
    value: Mapping[str, Any],
    *,
    system_prompt: object,
    has_context_snapshot: bool,
    path: Path,
) -> tuple[str | None, dict[str, dict[str, int | str]]]:
    """Validate persisted prompt ownership without marker scanning."""

    if not has_context_snapshot:
        return None, {}
    recipe = value.get("prompt_recipe")
    raw_components = value.get("prompt_components", {})
    if recipe not in (None, "default", "custom") or type(raw_components) is not dict:
        raise SessionError(f"session prompt recipe is invalid: {path}")
    components: dict[str, dict[str, int | str]] = {}
    for key, component in raw_components.items():
        if type(component) is dict:
            try:
                reject_unknown_keys(component, "prompt_component")
            except StorageFormatError as exc:
                raise SessionError(f"session prompt recipe is invalid: {path}") from exc
        if (
            type(system_prompt) is not str
            or type(key) is not str
            or not key
            or type(component) is not dict
            or type(component.get("offset")) is not int
            or type(component.get("length")) is not int
            or type(component.get("digest")) is not str
        ):
            raise SessionError(f"session prompt components are invalid: {path}")
        start, length = component["offset"], component["length"]
        end = start + length
        digest = component["digest"]
        if (
            start < 0
            or length < 0
            or end > len(system_prompt)
            or hashlib.sha256(system_prompt[start:end].encode()).hexdigest() != digest
        ):
            raise SessionError(f"session prompt components are invalid: {path}")
        components[key] = dict(component)
    if recipe is None and components:
        raise SessionError(f"session prompt components require a recipe: {path}")
    return recipe, components


def clone_prompt_composition(metadata: Any) -> dict[str, Any]:
    """Return the complete prompt-composition arguments for a cloned session."""

    return {
        "system_prompt": metadata.system_prompt,
        "context_files": list(metadata.context_files),
        "skill_catalog": (
            SkillCatalog.from_snapshot(metadata.skill_catalog)
            if metadata.skill_catalog is not None
            else None
        ),
        "agent_catalog": (
            AgentCatalog.from_snapshot(metadata.agent_catalog)
            if metadata.agent_catalog is not None
            else None
        ),
        "project_memory_offset": metadata.project_memory_offset,
        "project_memory_length": metadata.project_memory_length,
        "project_memory_digest": metadata.project_memory_digest,
        "prompt_recipe": metadata.prompt_recipe,
        "prompt_components": {
            key: dict(component)
            for key, component in metadata.prompt_components.items()
        },
    }


@dataclass(frozen=True, slots=True)
class PromptComposition:
    """One complete prompt composition returned by a resume composer."""

    system_prompt: str
    context_files: tuple[str, ...]
    skill_catalog: SkillCatalog
    agent_catalog: AgentCatalog
    prompt_recipe: str | None
    prompt_components: dict[str, dict[str, int | str]]
    project_memory_offset: int | None
    project_memory_length: int | None
    project_memory_digest: str | None
    notices: tuple[str, ...] = ()
    # Ephemeral runtime evidence of the exact home AGENTS.md bytes used for a
    # default base prompt. Never serialized to session metadata.
    home_instruction_revision: str | None = None


@dataclass(frozen=True, slots=True)
class PromptReplaceResult:
    """Closed outcome of one live prompt persistence transaction."""

    status: Literal["committed", "not_applicable", "not_committed"]
    composition: PromptComposition | None = None
    error: Exception | None = None


def _composition_from_metadata(metadata: Any) -> PromptComposition:
    return PromptComposition(
        system_prompt=metadata.system_prompt,
        context_files=tuple(metadata.context_files),
        skill_catalog=SkillCatalog.from_snapshot(metadata.skill_catalog or []),
        agent_catalog=AgentCatalog.from_snapshot(metadata.agent_catalog or []),
        prompt_recipe=metadata.prompt_recipe,
        prompt_components={
            key: dict(component)
            for key, component in metadata.prompt_components.items()
        },
        project_memory_offset=metadata.project_memory_offset,
        project_memory_length=metadata.project_memory_length,
        project_memory_digest=metadata.project_memory_digest,
    )


def _persisted_composition_fields(composition: PromptComposition) -> tuple[object, ...]:
    return (
        composition.system_prompt,
        list(composition.context_files),
        composition.skill_catalog.to_snapshot(),
        composition.agent_catalog.to_snapshot(),
        composition.prompt_recipe,
        {key: dict(component) for key, component in composition.prompt_components.items()},
        composition.project_memory_offset,
        composition.project_memory_length,
        composition.project_memory_digest,
    )


def _persisted_metadata_fields(metadata: Any) -> tuple[object, ...]:
    return (
        metadata.system_prompt,
        list(metadata.context_files),
        metadata.skill_catalog,
        metadata.agent_catalog,
        metadata.prompt_recipe,
        {key: dict(component) for key, component in metadata.prompt_components.items()},
        metadata.project_memory_offset,
        metadata.project_memory_length,
        metadata.project_memory_digest,
    )


def _apply_composition(target: Any, composition: PromptComposition) -> None:
    target.system_prompt = composition.system_prompt
    target.context_files = list(composition.context_files)
    target.skill_catalog = composition.skill_catalog.to_snapshot()
    target.agent_catalog = composition.agent_catalog.to_snapshot()
    target.prompt_recipe = composition.prompt_recipe
    target.prompt_components = {
        key: dict(component)
        for key, component in composition.prompt_components.items()
    }
    target.project_memory_offset = composition.project_memory_offset
    target.project_memory_length = composition.project_memory_length
    target.project_memory_digest = composition.project_memory_digest


class PromptCompositionMixin:
    """Own prompt composition persistence for an exclusively owned runtime."""

    def _validate_prompt_execution_owner(self, metadata: Any, store: Any) -> None:
        if store.session_id != metadata.session_id:
            raise SessionError("prompt execution lease does not match session metadata")
        store.assert_execution_owner()

    def resume_prompt_composition(
        self,
        metadata: Any,
        store: Any,
        compose: Callable[[Any], PromptComposition],
    ) -> PromptComposition:
        """Compose and atomically persist a prompt under the runtime capability."""

        self._validate_prompt_execution_owner(metadata, store)
        with (
            execution_lock(),
            store.execution_lease.serialize_mutation(),
            store.prompt_resume_lease() as should_compose,
        ):
            while True:
                with self._metadata_lock(metadata.session_id) as directory_fd:
                    current = self._read(metadata.session_id, directory_fd=directory_fd)
                if not should_compose:
                    composition = _composition_from_metadata(current)
                    self._copy_metadata(metadata, current)
                    return composition
                composition = compose(current)
                with self._metadata_lock(metadata.session_id) as directory_fd:
                    latest = self._read(metadata.session_id, directory_fd=directory_fd)
                    if latest != current:
                        continue
                    if _persisted_composition_fields(
                        composition
                    ) != _persisted_metadata_fields(latest):
                        _apply_composition(latest, composition)
                        self._write_unlocked(latest, directory_fd=directory_fd)
                    self._copy_metadata(metadata, latest)
                    return composition

    def replace_prompt_composition(
        self,
        metadata: Any,
        store: Any,
        compose: Callable[[Any], PromptComposition | None],
    ) -> PromptReplaceResult:
        """Persist one live prompt replacement without entering ``prompt_resume_lease``."""

        try:
            self._validate_prompt_execution_owner(metadata, store)
            with (
                execution_lock(),
                store.execution_lease.serialize_mutation(),
            ):
                while True:
                    with self._metadata_lock(metadata.session_id) as directory_fd:
                        current = self._read(metadata.session_id, directory_fd=directory_fd)
                    # Let domain composition errors (e.g. HomeInstructionError) propagate directly.
                    candidate = compose(current)
                    if candidate is None:
                        return PromptReplaceResult("not_applicable")
                    with self._metadata_lock(metadata.session_id) as directory_fd:
                        latest = self._read(metadata.session_id, directory_fd=directory_fd)
                        if latest != current:
                            continue
                        candidate_fields = _persisted_composition_fields(candidate)
                        if candidate_fields != _persisted_metadata_fields(latest):
                            _apply_composition(latest, candidate)
                            try:
                                self._write_unlocked(latest, directory_fd=directory_fd)
                            except Exception as exc:  # noqa: BLE001 - verify durable state before classifying commit
                                try:
                                    recovered = self._read(
                                        metadata.session_id, directory_fd=directory_fd
                                    )
                                except Exception:  # noqa: BLE001 - unreadable recovery keeps original publish error
                                    return PromptReplaceResult("not_committed", error=exc)
                                if _persisted_metadata_fields(recovered) != candidate_fields:
                                    return PromptReplaceResult("not_committed", error=exc)
                                latest = recovered
                        # Publication succeeded or durable state already matched candidate;
                        # post-publication bookkeeping cannot turn this into not_committed.
                        try:
                            self._copy_metadata(metadata, latest)
                        except Exception:
                            logger.warning(
                                "post-publication metadata sync failed for session %s",
                                metadata.session_id,
                                exc_info=True,
                            )
                            try:
                                _apply_composition(metadata, candidate)
                            except Exception:
                                logger.warning(
                                    "fallback metadata prompt copy failed for session %s",
                                    metadata.session_id,
                                    exc_info=True,
                                )
                        return PromptReplaceResult("committed", composition=candidate)
        except Exception as exc:
            if isinstance(exc, SessionError):
                return PromptReplaceResult("not_committed", error=exc)
            raise
