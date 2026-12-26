"""Background process management tools."""

from __future__ import annotations

from typing import Any, TypedDict

from ...core.approval import ApprovedCwdExecution
from ...core.delivery_tool_policy import current_policy_bounds
from ...protocol.types import StructuredToolResult
from .._shared.shell_cwd import bind_shell_cwd_async
from ..code import output_budget
from ..registry import ToolExecutionContext, ToolRegistry, _success_result, text_block

_COMPLETION_GUIDANCE = (
    "Completion wakes you automatically. Do other work or end your turn; "
    "do not poll or sleep to wait."
)


class BackgroundArguments(TypedDict, total=False):
    command: str
    cwd: str | None


def _result(content: str, structured: dict[str, Any]) -> StructuredToolResult:
    return _success_result(text_block(content), structured_content=structured)


async def _run_background(
    registry: ToolRegistry,
    arguments: BackgroundArguments,
    *,
    execution_context: ToolExecutionContext | None = None,
) -> StructuredToolResult:
    approved_execution = (
        execution_context.approved_execution
        if execution_context is not None
        else None
    )
    approved_cwd = (
        approved_execution
        if isinstance(approved_execution, ApprovedCwdExecution)
        else None
    )
    start_cwd, cwd_fd = await bind_shell_cwd_async(
        registry, arguments.get("cwd"), approved_cwd
    )
    environment = dict(execution_context.host_environment) if execution_context else {}
    environment["PWD"] = start_cwd
    task_id, pid = await registry.background_tasks.start(
        arguments["command"],
        start_cwd,
        cwd_fd=cwd_fd,
        environment=environment,
        policy_bounds=current_policy_bounds(registry.delivery_policy),
    )
    return _result(
        f"started background task {task_id} (pid {pid})\n{_COMPLETION_GUIDANCE}",
        {"task_id": task_id, "pid": pid, "running": True},
    )


async def _task_output(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    *,
    execution_context: ToolExecutionContext | None = None,
) -> StructuredToolResult:
    task_id = arguments["task_id"]
    since = arguments.get("since")
    budget = output_limit = output_budget(registry, execution_context)
    for _ in range(8):
        result = await registry.background_tasks.output(
            task_id,
            since,
            max_chars=output_limit,
        )
        output = result["output"]
        note = result.get("note")
        metadata = (
            f"task_id: {result['task_id']}\n"
            f"cursor: {result['cursor']}\n"
            f"running: {result['running']}\n"
            f"exit_code: {result['exit_code']}\n"
        )
        more = ""
        if result["has_more"]:
            more = (
                "\n"
                "has_more: true\n"
                f"next_cursor: {result['cursor']}\n"
                f"total_bytes: {result['total_bytes']}\n"
                f"remaining_bytes: {result['remaining_bytes']}\n"
                f"output_location: {result['output_location']}\n"
                f"retrieve with task_output (since={result['cursor']}); do not use read"
            )
        content = metadata + (output if output else (note or "")) + more
        if result["running"] and not output and not result["has_more"]:
            result["no_new_output"] = True
            content = f"{content.rstrip()}\nNo new output. {_COMPLETION_GUIDANCE}"
        overflow = len(content) - budget
        if overflow <= 0:
            break
        next_limit = max(0, output_limit - overflow)
        if next_limit == output_limit:
            break
        output_limit = next_limit
    return _result(content, result)


async def _task_input(
    registry: ToolRegistry,
    arguments: dict[str, Any],
) -> StructuredToolResult:
    result = await registry.background_tasks.input(
        arguments["task_id"],
        arguments.get("data", ""),
        eof=arguments.get("eof", False),
    )
    if result["status"] == "indeterminate":
        suffix = "; delivery indeterminate, do not retry"
    else:
        suffix = " and EOF closed" if result["eof"] else ""
    return _result(
        f"queued {result['bytes_written']} bytes to background task "
        f"{result['task_id']} stdin{suffix}",
        result,
    )


async def _task_kill(
    registry: ToolRegistry,
    arguments: dict[str, Any],
) -> StructuredToolResult:
    result = await registry.background_tasks.kill(
        arguments["task_id"],
        cause="task_kill tool requested by the agent",
        tui_presented=True,
    )
    if result["killed_by_this_call"]:
        status = f"killed by this call ({result['cause']})"
    elif result["running"]:
        status = "running"
    else:
        status = "exited"
    if result["exit_code"] is not None:
        status += f", code {result['exit_code']}"
    return _result(
        f"background task {result['task_id']} {status}",
        result,
    )


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "run_background",
        _run_background,
        binding="shared",
        approval_subject="command",
        description=(
            f"Start a shell command as a session-scoped background task. {_COMPLETION_GUIDANCE}"
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1},
                "cwd": {
                    "description": (
                        "Working directory override. Relative paths resolve from the "
                        "persisted session cwd. Absolute paths are used as given."
                    )
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    )
    registry.register_session_tool(
        "task_output",
        _task_output,
        binding="shared",
        description=(
            "Read background task status and available output at the since cursor. "
            f"{_COMPLETION_GUIDANCE} If has_more is true, use the returned cursor "
            "to retrieve remaining pages with task_output, not read, even when "
            "the output location is task-output://<task-id>."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1},
                "since": {"type": "integer", "minimum": 0},
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
        requires_approval=False,
    )
    registry.register_session_tool(
        "task_input",
        _task_input,
        binding="shared",
        approval_subject="data",
        description=(
            "Write bounded UTF-8 text to a live background task's stdin. "
            "Each data chunk is independently approval-scoped; approval for the "
            "original command does not authorize later input. Writes are serialized "
            "and backpressure-aware; set eof to close stdin."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1},
                "data": {"type": "string"},
                "eof": {"type": "boolean"},
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    )
    registry.register_session_tool(
        "task_kill",
        _task_kill,
        binding="shared",
        description="Terminate a background task's original process group, not detached descendants.",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1},
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
        requires_approval=False,
    )
