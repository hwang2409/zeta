"""Wait inside `code` for the next event of background tasks or direct children."""

from __future__ import annotations

from typing import Any, TypedDict

from ...core.checkpoints import ConversationEntry
from ...protocol.types import StructuredToolResult
from .._results import _success_result, text_block
from ..registry import ToolRegistry

MAX_TARGETS = 20
MAX_TIMEOUT_SECONDS = 300
DEFAULT_TIMEOUT_SECONDS = 60
# Durable notification kind -> the kind the script sees.
_EVENT_KINDS = {
    "task_exited": "task_exit",
    "agent_completion": "child_completion",
    "child_idle": "child_idle",
    "child_question": "child_question",
    "child_hold": "child_hold",
    "child_stall": "child_stall",
}


class WaitArguments(TypedDict, total=False):
    task_ids: list[str]
    handles: list[str]
    after: int
    timeout: float


def _event(entry: ConversationEntry) -> dict[str, Any]:
    data = entry.data
    kind = _EVENT_KINDS[data["kind"]]
    event: dict[str, Any] = (
        {"kind": kind, "task_id": data["task_id"], "seq": entry.seq, "exit_code": data.get("exit_code")}
        if kind == "task_exit"
        else {"kind": kind, "handle": data["child_instance_id"], "seq": entry.seq}
    )
    for key in ("status", "question_id"):
        if kind != "task_exit" and isinstance(data.get(key), str):
            event[key] = data[key]
    return event


def _line(event: dict[str, Any]) -> str:
    target = event.get("task_id") or event["handle"]
    details = " ".join(
        f"{key} {event[key]}" for key in ("exit_code", "status", "question_id") if event.get(key) is not None
    )
    seq = f"seq {event['seq']}" if "seq" in event else ""
    return " ".join(filter(None, (event["kind"], target, seq, details)))


def _all_ended(registry: ToolRegistry, records: dict[str, Any], task_ids: frozenset[str],
               handles: frozenset[str]) -> bool:
    owner = registry._agent_owner
    running = owner.active_instance_ids if owner is not None else frozenset()
    tasks = registry.background_tasks
    return not handles & running and not any(
        records[task_id].running or tasks.exit_delivery_pending_for(task_id) for task_id in task_ids
    )


def _wait_result(events: list[dict[str, Any]], after: int, outcome: str | None) -> StructuredToolResult:
    cursor = max((event["seq"] for event in events if "seq" in event), default=after)
    structured: dict[str, Any] = {"events": events, "cursor": cursor, "timed_out": outcome == "timeout"}
    lines = [_line(event) for event in events]
    if outcome == "input":
        structured["interrupted"] = "input"
        lines.append("interrupted: new user input")
    elif outcome == "timeout":
        lines.append("timed out")
    return _success_result(text_block("\n".join(lines)), structured_content=structured)


async def _wait(
    registry: ToolRegistry,
    arguments: WaitArguments,
) -> StructuredToolResult:
    flow_of = registry.delivery_flow
    if flow_of is None:
        raise ValueError("wait needs an owning AgentLoop")
    task_ids = frozenset(arguments.get("task_ids", ()))
    handles = frozenset(arguments.get("handles", ()))
    if not task_ids and not handles:
        raise ValueError("wait needs at least one task_id or handle")
    if len(task_ids) + len(handles) > MAX_TARGETS:
        raise ValueError(f"wait takes at most {MAX_TARGETS} targets")
    after = arguments.get("after", 0)
    records = {record.task_id: record for record in registry.background_tasks.records}
    if unknown := sorted(task_ids - records.keys()):
        raise ValueError(f"unknown background task: {unknown[0]}")

    def match(entry: ConversationEntry) -> bool:
        data = entry.data
        kind = data.get("kind")
        if entry.seq <= after or kind not in _EVENT_KINDS:
            return False
        if kind == "task_exited":
            return data.get("task_id") in task_ids
        return data.get("child_instance_id") in handles

    flow = await flow_of()
    # From here to the wait nothing yields, so no event can land unseen.
    events = [_event(entry) for entry in flow.undelivered_notifications(match)]
    outcome = None
    if not events and _all_ended(registry, records, task_ids, handles):
        # Every target already ended and its event is behind the cursor or already delivered.
        events = [{"kind": "not_running", "task_id": task_id} for task_id in sorted(task_ids)] + [
            {"kind": "not_running", "handle": handle} for handle in sorted(handles)]
    if not events:
        outcome = await flow.wait_for_notification(match, arguments.get("timeout", DEFAULT_TIMEOUT_SECONDS))
        events = [_event(entry) for entry in flow.undelivered_notifications(match)]
    return _wait_result(events, after, outcome)


def register(registry: ToolRegistry) -> None:
    if not registry.code_mode_enabled:
        return
    registry.register_session_tool(
        "wait",
        _wait,
        binding="shared",
        requires_approval=False,
        code_only=True,
        description=(
            "Wait for the next event of these background tasks or direct children: "
            "task_exit, child_completion, child_idle, child_question, child_hold, or child_stall. "
            "Returns event metadata and a cursor; pass it as `after` to wait again. "
            "Read details with task_output or agent_output. In the root session, ordinary "
            "idle updates, notes, and recovering holds go only to the child board and are "
            "not returned; a completed or canceled child is returned here but is not sent "
            "to the model again. Every other event also reaches the model after the code call."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task_ids": {
                    "type": "array", "items": {"type": "string", "minLength": 1}, "maxItems": MAX_TARGETS,
                },
                "handles": {
                    "type": "array", "items": {"type": "string", "minLength": 1}, "maxItems": MAX_TARGETS,
                },
                "after": {"type": "integer", "minimum": 0},
                "timeout": {"type": "number", "minimum": 0, "maximum": MAX_TIMEOUT_SECONDS},
            },
            "additionalProperties": False,
        },
    )
