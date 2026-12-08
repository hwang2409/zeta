"""Session mutation, tree, and transcript repair request bodies."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from ...core.checkpoints import list_branches_from_entries
from ...core.session import SessionError, validate_session_id
from ...core.store._child_runs import parse_child_run_id
from ...core.transcript_recovery import RepairResult
from ...core.transcript_recovery.runtime import (
    TranscriptRepairRequiresUpgrade,
    repair_transcript_for_runtime,
)
from ...session_display import normalize_session_name
from ..protocol import ErrorDescriptor, ProtocolError
from ..runtime import ServerRuntime
from ..session_controllers import SessionControllers
from ..session_mutation import rename_session
from ..session_visibility import require_stored_visible
from . import validation


async def repair_transcript(params: dict[str, Any], controller) -> dict[str, object]:
    if params.get("confirm") is not True:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "repair_transcript requires confirm=true",
        )
    session_id = validation.required_string(params, "session_id")
    child_run_id = params.get("child_run_id")
    if child_run_id is not None and not isinstance(child_run_id, str):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "child_run_id must be a string",
        )
    await controller.control.require_idle()
    result = await repair_stored_transcript(controller.runtime, session_id, child_run_id)
    return {
        "session_id": session_id,
        "child_run_id": child_run_id,
        "quarantine_id": result.quarantine_id,
        "retained_last_sequence": result.retained_last_sequence,
        "memory_review_required": result.memory_review_required,
        "overlapping_memory_versions": list(result.overlapping_memory_versions),
    }


async def repair_stored_transcript(
    runtime: ServerRuntime, session_id: str, child_run_id: str | None
) -> RepairResult:
    """Validate, scope-check, and repair one stored transcript for the
    ``repair_transcript`` request and ``/repair-transcript``; the caller checks idle."""
    try:
        validate_session_id(session_id)  # a malformed id stays invalid_params, not unavailable
    except SessionError as exc:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc)) from exc
    if child_run_id is not None:
        try:
            parse_child_run_id(session_id, child_run_id)
        except ValueError as exc:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc)) from exc
    await require_stored_visible(runtime, session_id)
    try:
        return await repair_transcript_for_runtime(
            runtime.manager,
            session_id,
            child_run_id,
            parent_store=(
                runtime.opened.store if runtime.opened is not None else None
            ),
            memory_reconciler=(
                runtime.loop.memory_reconciler
                if runtime.loop is not None
                else None
            ),
        )
    except TranscriptRepairRequiresUpgrade:
        raise
    except (ValueError, SessionError) as exc:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc)) from exc


async def delete_session(
    runtime: ServerRuntime,
    controllers: SessionControllers,
    session_id: str,
    require_idle: Callable[[], Awaitable[None]],
) -> dict[str, object]:
    session_id = await asyncio.to_thread(runtime.manager.resolve_id, session_id)
    await require_stored_visible(runtime, session_id, corrupt_ok=True)
    await require_idle()
    if controllers.resident(session_id) is not None:
        raise ProtocolError(
            ErrorDescriptor.ACTIVE_SESSION,
            "select another session before deleting this session",
        )
    index_repair = await asyncio.to_thread(runtime.manager.delete, session_id)
    return {"session_id": session_id, "index_repair": index_repair}


async def rename(
    runtime: ServerRuntime, controllers: SessionControllers, session_id: str, name: object
) -> dict[str, object]:
    if not isinstance(name, str):
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "name must be a string")
    if name.strip():  # whitespace clears the label
        await asyncio.to_thread(normalize_session_name, name)
    session_id = await asyncio.to_thread(runtime.manager.resolve_id, session_id)
    await require_stored_visible(runtime, session_id)
    # The resident owner's lease writes, and its in-memory metadata follows.
    resident = controllers.resident(session_id)
    metadata = await rename_session(runtime if resident is None else resident.runtime, session_id, name)
    return {"session": metadata.to_dict()}


def tree(runtime: ServerRuntime) -> dict:
    store = runtime.opened.store
    # Read resident entries once as a shallow snapshot instead of the
    # deep-copying ``entries`` property: this read runs off the loop (via
    # run_read) and only inspects ids/parents, so a per-row copy of a 17k-row
    # branch is wasted.
    entries = tuple(store.entry(ref) for ref in store.resident_refs())
    children: dict[str, int] = {}
    for entry in entries:
        if entry.parent_id:
            children[entry.parent_id] = children.get(entry.parent_id, 0) + 1
    depths: dict[str, int] = {}
    for entry in entries:
        depths[entry.id] = depths.get(entry.parent_id, 0) + (
            children.get(entry.parent_id, 0) > 1
        )
    return {
        "branches": [
            {
                "id": branch.head.id,
                "label": branch.preview,
                "depth": depths[branch.head.id],
                "current": branch.is_current,
            }
            for branch in list_branches_from_entries(entries)
        ]
    }
