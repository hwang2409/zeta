"""Load one skill prompt from the session's static skill catalog."""

from __future__ import annotations

from ...skills import load_skill_prompt
from ...telemetry.fact_versions import artifact, versions
from ...telemetry.facts import (
    Dimension,
    Kind,
    Operation,
    OperationOutcome,
    Result,
    VersionFact,
)
from ...telemetry.final_body import current_tool_recorder
from ..registry import ToolRegistry


async def _load(registry: ToolRegistry, arguments: dict[str, str]) -> str:
    name = arguments["name"]
    recorder = current_tool_recorder()
    try:
        try:
            meta = registry.skill_catalog.find(name)
        except ValueError:
            await registry.refresh_live_config(force=True)
            meta = registry.skill_catalog.find(name)
    except ValueError:
        if recorder is not None:
            versions(recorder, Kind.TOOL, (VersionFact(Dimension.SKILL, reason='skill_unavailable'),),
                     result=Result.FAILED)
        raise
    try:
        text = load_skill_prompt(meta)
    except (OSError, ValueError):
        if recorder is not None:
            versions(recorder, Kind.TOOL, (VersionFact(Dimension.SKILL, reason='skill_read_failed'),),
                     result=Result.FAILED)
        raise
    if recorder is not None:
        operation = recorder.begin_operation(Operation(Kind.TOOL))
        operation.version(lambda: artifact(Dimension.SKILL, text))
        operation.finish(OperationOutcome(Kind.TOOL, Result.SUCCESS))
    return text


def register(registry: ToolRegistry) -> None:
    registry.register(
        "skill",
        lambda arguments, abort_signal: _load(registry, arguments),
        binding="shared",
        description="Load a skill prompt by name.",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1}},
            "required": ["name"],
            "additionalProperties": False,
        },
    )
