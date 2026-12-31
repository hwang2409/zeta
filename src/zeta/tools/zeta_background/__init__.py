"""Background process management tools."""

from __future__ import annotations

from typing import Any, TypedDict

from ...core.approval import ApprovedCwdExecution
from ...core.delivery_tool_policy import current_policy_bounds
from ...protocol.types import StructuredToolResult
from .._results import _error_result
from .._shared.background_task_types import UNSET_LIMIT
from .._shared.process_output import COMPLETION_GUIDANCE, OutputBudgetError
from .._shared.shell_cwd import bind_shell_cwd_async
from ..code import output_budget
from ..registry import ToolExecutionContext, ToolRegistry, _success_result, text_block


class BackgroundArguments(TypedDict, total=False):
    command: str
    cwd: str | None
    timeout: float
    max_output: int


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
        timeout=arguments.get("timeout", UNSET_LIMIT),
        max_output=arguments.get("max_output", UNSET_LIMIT),
    )
    return _result(
        f"started background task {task_id} (pid {pid})\n{COMPLETION_GUIDANCE}",
        {"task_id": task_id, "pid": pid, "running": True},
    )


async def _task_output(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    *,
    execution_context: ToolExecutionContext | None = None,
) -> StructuredToolResult:
    budget = output_budget(registry, execution_context)
    try:
        page = await registry.background_tasks.output_page(
            arguments["task_id"], arguments.get("since"), text_budget=budget,
        )
    except OutputBudgetError as exc:
        return _error_result(str(exc)[:budget])
    return _result(page.content, page.result)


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
            f"Start a shell command as a session-scoped background task. {COMPLETION_GUIDANCE}"
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1},
                "timeout": {
                    "type": "number", "exclusiveMinimum": 0, "maximum": 3600,
                    "description": (
                        "Seconds from spawn to start stopping the owned process group. "
                        "Omit for no deadline. Cleanup may take longer and cannot reach "
                        "descendants in another process session."
                    ),
                },
                "max_output": {
                    "type": "integer", "minimum": 4, "maximum": 1048576,
                    "description": (
                        "Raw merged stdout/stderr bytes consumed per task_output page, "
                        "not a capture or disk limit. Lower result limits still apply."
                    ),
                },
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
            "Read background task status and available output at the raw-byte since cursor. "
            f"{COMPLETION_GUIDANCE} If has_more is true and the cursor advanced, use the returned cursor "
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
