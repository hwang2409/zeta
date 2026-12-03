"""Packaged task delegation to a configured external ACP Agent."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from functools import partial
from typing import Any

from ...acp import ACPDelegation, ACPError
from ...acp.client import WIRE_BYTES
from ...acp.config import ACPAgentConfig, ACPConfigError, load_acp_config
from ...protocol.types import StructuredToolResult
from ...runtime.execution import AbortSignal, ToolExecutionContext, ToolStreamPublisher
from .._results import _error_result, _success_result, text_block
from .._shared.background_spawn import _DeferredCancellation
from ..registry import ToolRegistry


async def _delegate(
    agents: Mapping[str, ACPAgentConfig],
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,

    *,
    execution_context: ToolExecutionContext,
    stream_publisher: ToolStreamPublisher | None = None,
) -> StructuredToolResult:
    del abort_signal

    agent = arguments["agent"]
    if stream_publisher is not None:
        stream_publisher.set_metadata({"source": "acp", "agent": agent})

    async def stop() -> None:
        if not run.done() and not run.cancelling():
            run.cancel()
        await _DeferredCancellation().finish(asyncio.gather(run, return_exceptions=True))

    try:
        remove = registry.add_cleanup(stop)
    except RuntimeError:
        return _error_result("external ACP delegation canceled", kind="acp_canceled")
    run = asyncio.create_task(ACPDelegation(agents[agent]).run(
        task=arguments["task"],
        session_cwd=execution_context.session_cwd,
        # The wire bound limits collection; the registry caps and spills the result.
        max_output_chars=WIRE_BYTES,
        publish=None if stream_publisher is None else stream_publisher.publish,
        request_approval=lambda call, abort: registry.request_external_approval(
            call, abort, execution_context.stream_sink,
        ),
        agent_name=agent,
        outer_call_id=execution_context.tool_call.id,
    ), name="acp.delegate")
    try:
        result = await asyncio.shield(run)
    except asyncio.CancelledError:
        return _error_result("external ACP delegation canceled", kind="acp_canceled")
    except ACPError as exc:
        message = (
            "complete the configured ACP Agent login outside zeta"
            if exc.kind == "acp_auth_required" else str(exc)
        )
        return _error_result(message, kind=exc.kind)
    finally:
        await stop()
        remove()
    return _success_result(text_block(result.text), structured_content={
        "agent": agent,
        "protocol_version": 1,
        "stop_reason": result.stop_reason,
        "progress_truncated": result.progress_truncated,
    })


def register(registry: ToolRegistry) -> None:
    try:
        agents = load_acp_config()
    except ACPConfigError as exc:
        registry.tool_load_notices += (f"tools · delegate_acp disabled: {exc}",)
        return
    if not agents:
        registry.tool_load_notices += ("tools · delegate_acp disabled: no enabled Agents in home acp.json",)
        return
    registry.register_session_tool(
        "delegate_acp", partial(_delegate, agents), binding="shared",
        description=(
            "Delegate one complete task to an external ACP Agent. Streamed output is progress; "
            "the final result returns when that Agent finishes. This does not create a zeta child session."
        ),
        parameters={
            "type": "object", "additionalProperties": False, "required": ["agent", "task"],
            "properties": {
                "agent": {"type": "string", "enum": list(agents)},
                "task": {"type": "string", "minLength": 1, "maxLength": 100_000},
            },
        },
    )
