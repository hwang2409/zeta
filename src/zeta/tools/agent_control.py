"""Model-facing cancellation of child agents."""

from __future__ import annotations

import asyncio
from typing import Any

from ..agent import background_owner
from ..storage_format import CHILD_CANCEL_TOOL_REASONS
from .registry import AbortSignal, ToolExecutionContext, ToolRegistry, text_block


def _owner(registry: ToolRegistry) -> Any:
    owner = getattr(registry, "_agent_owner", None)
    if owner is None:
        raise TypeError("child control is unavailable outside an agent session")
    return owner


def _direct_terminal(registry: ToolRegistry, handle: str) -> bool:
    from .agent import _is_finished_agent_status, _read_agent_status

    if handle not in {item[0] for item in registry.session_store.active_agent_receipts()}:
        return False
    rows = _read_agent_status(registry.session_store, requested_handle=handle)
    return len(rows) == 1 and _is_finished_agent_status(rows[0])


def _not_own_child(registry: ToolRegistry, handle: str) -> str:
    store = registry.session_store
    own = store.agent_handle() or store.session_id
    parent = handle.rpartition(":")[0]
    if parent.startswith(own + ":"):
        return (
            f"{handle} is a child of {parent}, not of you; "
            f"ask {parent} with agent_send, or cancel {parent}"
        )
    return "unknown child handle"


def _seconds(value: float) -> str:
    return f"{value:g} second{'' if value == 1 else 's'}"


async def agent_cancel(
    registry: ToolRegistry, arguments: dict[str, Any], abort_signal: AbortSignal,
    stream_publisher: object = None,
    execution_context: ToolExecutionContext | None = None,
) -> dict[str, object]:
    del stream_publisher, execution_context
    from .agent import _agent_error, _bounded_agent_result

    max_bytes = registry.max_output_chars
    handle = arguments.get("handle")
    if type(handle) is not str or not handle:
        return _agent_error("handle must be a nonempty string", max_bytes)
    reason = arguments.get("reason", "unspecified")
    if reason not in CHILD_CANCEL_TOOL_REASONS:
        return _agent_error("reason must be one of " + ", ".join(sorted(CHILD_CANCEL_TOOL_REASONS)), max_bytes)
    try:
        if abort_signal.is_set():
            raise asyncio.CancelledError
        owner = _owner(registry)
        if not owner.controls_child(registry.session_store, handle):
            if await asyncio.to_thread(_direct_terminal, registry, handle):
                outcome_status = "already_finished"
                outcome_error = None
            else:
                return _agent_error(_not_own_child(registry, handle), max_bytes)
        else:
            outcome = await owner.cancel_and_wait(handle, reason)
            outcome_status = outcome.status
            outcome_error = outcome.error
        status = {
            "confirmed": "cancellation_confirmed",
            "unconfirmed": "cancellation_unconfirmed",
            "failed": "cancellation_failed",
            "already_finished": "already_finished",
        }[outcome_status]
        text = {
            "confirmed": "agent cancellation confirmed: ",
            "unconfirmed": (
                "agent cancellation not confirmed within "
                f"{_seconds(background_owner.AGENT_CANCEL_CONFIRM_TIMEOUT_SECONDS)}; "
                "it may still complete: "
            ),
            "failed": "agent cancellation failed: ",
            "already_finished": "agent already finished: ",
        }[outcome_status] + handle
        if outcome_error is not None:
            text += ": " + outcome_error
        structured_content = {"handle": handle, "status": status}
        if outcome_error is not None:
            structured_content["confirmation_error"] = outcome_error
        result = {
            "content": [text_block(text)],
            "isError": outcome_status in {"unconfirmed", "failed"},
            "structuredContent": structured_content,
        }
        return _bounded_agent_result(result, max_bytes)
    except (TypeError, ValueError) as exc:
        return _agent_error(str(exc), max_bytes)


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "agent_cancel", agent_cancel,
        binding="shared",
        description=("Cancel one running child agent owned by this agent tree. "
                     "The request is idempotent and never affects another session; "
                     "completion remains announced normally. A finished child returns "
                     "already_finished. Give a reason; the first one recorded wins. "
                     "A canceled child's worktree is kept, with its HEAD and dirty state, "
                     "so its work can be recovered."),
        parameters={"type": "object", "properties": {
            "handle": {"type": "string", "minLength": 1},
            "reason": {"type": "string", "enum": sorted(CHILD_CANCEL_TOOL_REASONS),
                       "description": "Why the child is canceled. Default: unspecified."},
        }, "required": ["handle"], "additionalProperties": False},
        parallel_safe=True, requires_approval=False,
    )
