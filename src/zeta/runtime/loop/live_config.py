"""Frozen session catalogs: announce disk edits, apply them only on an explicit refresh."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ...agent.plan_mode import plan_mode_prompt
from ...config.live import (
    LiveConfigBase,
    LiveConfigListener,
    LiveConfigScope,
    LiveConfigWatcher,
    _change_payload,
    _delta,
    _prepared_agent_definition,
)
from ...core.store.prompt_composition import PromptComposition, PromptReplaceResult
from ...protocol.types import StreamEvent, StreamEventType, harness_notice
from ...skills import SkillCatalog
from ...skills.agent_catalog import AgentCatalog
from ...telemetry.fact_versions import artifact, versions
from ...telemetry.facts import Dimension, Kind, Result, VersionFact
from ..offload import join_offload
from ..prompt import RuntimePrompt, replace_runtime_prompt

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HomeInstructionRefreshOutcome:
    """Closed result of one idle resident home-instruction refresh."""

    status: Literal["committed", "not_applicable", "not_committed"]
    active_revision: str | None = None
    error: Exception | None = None


def _home_instruction_change_payload(
    base: LiveConfigBase, composition: PromptComposition, active_revision: str
) -> dict[str, object]:
    notice, payload = _change_payload(
        _delta(base.skill_catalog.skills, composition.skill_catalog.skills),
        _delta(base.agent_catalog.agents, composition.agent_catalog.agents),
        (),
    )
    changes = payload["changes"]
    assert isinstance(changes, dict)
    changes["home_instruction"] = {"active_revision": active_revision}
    message = "home instructions refreshed"
    payload["message"] = f"{message} · {payload['message']}" if notice else message
    return payload


def refresh_result(notice: str | None) -> str:
    """One `/refresh` result line, shared by the TUI and serve sessions."""

    return notice.replace("\n", " · ") if notice else "refresh: no changes"


class LiveConfigMixin:
    """Keep one running loop's catalogs, prompt, schemas, and surfaces atomic."""

    agent_profile: str
    tool_registry: Any
    context_assembler: Any
    tool_schemas: tuple[dict[str, Any], ...]
    _provided_tool_schemas: bool
    _plan_mode: bool
    _plan_mode_prior_prompt: RuntimePrompt | None

    def _configure_live_config(
        self,
        *,
        skill_catalog: SkillCatalog,
        agent_catalog: AgentCatalog,
        home: Path | None,
        project_dir: Path | None,
        runtime_prompt: RuntimePrompt | None,
    ) -> None:
        self._live_config_scope = (
            LiveConfigScope(home, project_dir)
            if home is not None and project_dir is not None
            else None
        )
        self._live_config_watcher = (
            LiveConfigWatcher(
                self._live_config_scope,
                skill_catalog=skill_catalog,
                agent_catalog=agent_catalog,
            )
            if self._live_config_scope is not None
            else None
        )
        self._live_config_lock = asyncio.Lock()
        self._live_config_generation = 0
        self._prompt_generation = 0
        # (notice, already shown live): /refresh shows its change at once; a pending notice does not.
        self._live_config_notices: list[tuple[str, bool]] = []
        self._live_config_listeners: list[LiveConfigListener] = []
        self._live_skill_catalog_snapshot: list[dict[str, object]] | None = None
        self._live_agent_catalog_snapshot: list[dict[str, object]] | None = None
        self._runtime_prompt = RuntimePrompt(
            self.context_assembler.system_prompt,
            (
                {
                    key: dict(component)
                    for key, component in runtime_prompt.prompt_components.items()
                }
                if runtime_prompt is not None
                else {}
            ),
        )

    def _set_runtime_prompt(self, runtime_prompt: RuntimePrompt) -> None:
        self._runtime_prompt = runtime_prompt
        self.context_assembler.update_system_prompt(runtime_prompt.system_prompt)
        self._prompt_generation += 1

    def _skill_prompt_base(self) -> RuntimePrompt:
        if self._plan_mode and self._plan_mode_prior_prompt is not None:
            return self._plan_mode_prior_prompt
        return self._runtime_prompt

    def _live_prompt_base(self) -> RuntimePrompt:
        return self._skill_prompt_base()

    def _prompt_base_is_current(self, generation: int, base: RuntimePrompt) -> bool:
        return generation == self._prompt_generation and base is self._skill_prompt_base()

    def _install_prepared_base_prompt(self, prepared: RuntimePrompt) -> None:
        if self._plan_mode:
            self._plan_mode_prior_prompt = prepared
            displayed = RuntimePrompt(
                plan_mode_prompt(prepared.system_prompt), prepared.prompt_components
            )
        else:
            displayed = prepared
        self._set_runtime_prompt(displayed)

    def _commit_prepared_prompt(
        self, generation: int, base: RuntimePrompt, prepared: RuntimePrompt
    ) -> bool:
        if not self._prompt_base_is_current(generation, base):
            return False
        self._install_prepared_base_prompt(prepared)
        return True

    async def refresh_home_instruction(
        self,
        persist: Callable[[], PromptReplaceResult],
        *,
        on_committed: Callable[[str], None] | None = None,
    ) -> HomeInstructionRefreshOutcome:
        """Persist and install one refreshed default base prompt under ``_live_config_lock``."""

        async with self._live_config_lock:
            self._live_config_generation += 1
            base = self._live_config_base(self._live_config_generation, listeners=True)

            def transaction() -> tuple[
                PromptReplaceResult,
                Any,
                tuple[Any, ...],
                tuple[tuple[LiveConfigListener, object], ...],
                list[dict[str, object]] | None,
                list[dict[str, object]] | None,
            ]:
                result = persist()
                if result.status != "committed" or result.composition is None:
                    return result, base.agent_definition, base.tool_schemas, (), None, None
                composition = result.composition
                try:
                    agents_changed = (
                        composition.agent_catalog.agents != base.agent_catalog.agents
                    )
                    definition, schemas = _prepared_agent_definition(
                        base, composition.agent_catalog, agents_changed
                    )
                    listener_updates = tuple(
                        (
                            listener,
                            listener.prepare_live_config(
                                composition.skill_catalog, composition.agent_catalog
                            ),
                        )
                        for listener in base.listeners
                    )
                    skill_snapshot = composition.skill_catalog.to_snapshot()
                    agent_snapshot = composition.agent_catalog.to_snapshot()
                except Exception:
                    logger.warning(
                        "post-publication live catalog preparation failed",
                        exc_info=True,
                    )
                    return (
                        result,
                        base.agent_definition,
                        base.tool_schemas,
                        (),
                        None,
                        None,
                    )
                return (
                    result,
                    definition,
                    schemas,
                    listener_updates,
                    skill_snapshot,
                    agent_snapshot,
                )

            (
                (result, definition, schemas, listener_updates, skill_snapshot, agent_snapshot),
                first_cancel,
            ) = await join_offload(transaction)

            if result.status == "committed":
                assert result.composition is not None
                composition: PromptComposition = result.composition
                active_revision = composition.home_instruction_revision
                assert active_revision is not None
                prepared = replace_runtime_prompt(
                    base.prompt_base,
                    composition.system_prompt,
                    composition.prompt_components,
                )
                self._install_prepared_base_prompt(prepared)
                self.tool_registry.skill_catalog = composition.skill_catalog
                self.tool_registry.agent_catalog = composition.agent_catalog
                self.agent_catalog = composition.agent_catalog
                if definition is not None and definition is not base.agent_definition:
                    self.tool_registry.commit_prepared_definition(
                        base.agent_definition, definition
                    )
                self.tool_schemas = schemas
                for listener, prepared_listener in listener_updates:
                    listener.commit_live_config(prepared_listener)
                self._live_skill_catalog_snapshot = skill_snapshot
                self._live_agent_catalog_snapshot = agent_snapshot
                watcher = self._live_config_watcher
                if watcher is not None:
                    watcher.skill_catalog = composition.skill_catalog
                    watcher.agent_catalog = composition.agent_catalog
                if on_committed is not None:
                    on_committed(active_revision)
                self._publish_background_event(
                    StreamEvent(
                        StreamEventType.CONFIG_CHANGED,
                        data=_home_instruction_change_payload(
                            base, composition, active_revision
                        ),
                    )
                )
                if first_cancel is not None:
                    raise first_cancel
                return HomeInstructionRefreshOutcome(
                    "committed", active_revision=active_revision
                )

            if first_cancel is not None:
                raise first_cancel
            return HomeInstructionRefreshOutcome(result.status, error=result.error)

    def add_live_config_listener(self, listener: LiveConfigListener) -> None:
        self._live_config_listeners.append(listener)

    def _live_config_base(self, generation: int, *, listeners: bool) -> LiveConfigBase:
        return LiveConfigBase(
            generation=generation,
            prompt_generation=self._prompt_generation,
            runtime_prompt=self._runtime_prompt,
            prompt_base=self._live_prompt_base(),
            plan_mode=self._plan_mode,
            agent_profile=self.agent_profile,
            skill_catalog=self.tool_registry.skill_catalog,
            agent_catalog=self.tool_registry.agent_catalog,
            agent_definition=self.tool_registry.definition_reference("agent"),
            tool_schemas=self.tool_schemas,
            explicit_tool_schemas=self._provided_tool_schemas,
            listeners=tuple(self._live_config_listeners) if listeners else (),
        )

    async def _announce_pending_live_config(self) -> None:
        """Queue one advisory notice for unapplied skill or profile edits; never commit."""

        watcher = self._live_config_watcher
        if watcher is None:
            return
        async with self._live_config_lock:
            base = self._live_config_base(self._live_config_generation, listeners=False)
            try:
                notice = await asyncio.to_thread(watcher.pending, base)
            except Exception:  # advisory only: a failed scan must not fail the turn
                logger.warning("pending live config check failed", exc_info=True)
                return
            if notice:
                self._live_config_notices.append((notice, False))

    async def refresh_live_config(self) -> str | None:
        """Prepare one complete candidate off-loop and commit it if still current.

        Returns the change notice, or ``None`` when nothing changed or the base went stale.
        """

        watcher = self._live_config_watcher
        if watcher is None:
            return None
        self._live_config_generation += 1
        base = self._live_config_base(self._live_config_generation, listeners=True)
        async with self._live_config_lock:
            recorder = getattr(self, "capture_recorder", None)

            def prepare():
                candidate = watcher.prepare(base)
                values = ()
                if recorder is not None and candidate.changed:
                    values = (
                        artifact(Dimension.SKILL_CATALOG, candidate.skill_snapshot) if candidate.skill_snapshot is not None
                        else VersionFact(Dimension.SKILL_CATALOG, reason='unavailable'),
                        artifact(Dimension.AGENT_CATALOG, candidate.agent_snapshot) if candidate.agent_snapshot is not None
                        else VersionFact(Dimension.AGENT_CATALOG, reason='unavailable'),
                        artifact(Dimension.TOOL_SCHEMA, candidate.tool_schemas),
                    )
                return candidate, values

            try:
                candidate, facts = await asyncio.to_thread(prepare)
            except Exception:  # Observe the failed preparation, then preserve its exception.
                if recorder is not None:
                    versions(recorder, Kind.SESSION, (
                        VersionFact(Dimension.SKILL_CATALOG, reason='unavailable'),
                        VersionFact(Dimension.AGENT_CATALOG, reason='unavailable'),
                        VersionFact(Dimension.TOOL_SCHEMA, reason='unavailable'),
                    ), result=Result.FAILED)
                raise
            if not self._live_config_base_is_current(base):
                return None
            watcher.commit(candidate)
            if not candidate.changed:
                return None
            self.tool_registry.skill_catalog = candidate.skill_catalog
            self.tool_registry.agent_catalog = candidate.agent_catalog
            self.agent_catalog = candidate.agent_catalog
            if candidate.agent_definition is not None:
                self.tool_registry.commit_prepared_definition(
                    base.agent_definition, candidate.agent_definition
                )
            self.tool_schemas = candidate.tool_schemas
            if candidate.runtime_prompt is not base.runtime_prompt:
                self._commit_prepared_prompt(
                    base.prompt_generation, base.prompt_base, candidate.prompt_base
                )
            for listener, prepared in candidate.listener_updates:
                listener.commit_live_config(prepared)
            self._live_skill_catalog_snapshot = candidate.skill_snapshot
            self._live_agent_catalog_snapshot = candidate.agent_snapshot
            if recorder is not None:
                versions(recorder, Kind.SESSION, facts)
            if candidate.notice:
                self._live_config_notices.append((candidate.notice, True))
            if candidate.payload is not None:
                self._publish_background_event(
                    StreamEvent(StreamEventType.CONFIG_CHANGED, data=candidate.payload)
                )
            return candidate.notice

    def _live_config_base_is_current(self, base: LiveConfigBase) -> bool:
        return (
            base.generation == self._live_config_generation
            and base.prompt_generation == self._prompt_generation
            and base.agent_profile == self.agent_profile
            and base.runtime_prompt is self._runtime_prompt
            and base.prompt_base is self._live_prompt_base()
            and base.skill_catalog is self.tool_registry.skill_catalog
            and base.agent_catalog is self.tool_registry.agent_catalog
            and base.agent_definition
            is self.tool_registry.definition_reference("agent")
            and base.tool_schemas is self.tool_schemas
            and base.listeners == tuple(self._live_config_listeners)
        )

    async def _flush_live_config_notices(self) -> None:
        """Persist queued notices after the turn's user message (after the cached prefix).

        The row also shows live unless every queued notice already showed through /refresh.
        """

        if not self._live_config_notices:
            return
        queued = self._live_config_notices[: len(self._live_config_notices)]
        message = harness_notice(
            "skill refresh", "\n".join(notice for notice, _ in queued), event="skill_refresh"
        )
        entry = await self._append_turn_message(message)
        del self._live_config_notices[: len(queued)]
        if all(shown for _, shown in queued):
            return
        self._publish_background_event(StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={"kind": "harness_notice", "notification_id": entry.id, "text": message.content[0].text},
            row_seq=entry.seq,
        ))


__all__ = ["HomeInstructionRefreshOutcome", "LiveConfigMixin", "refresh_result"]
