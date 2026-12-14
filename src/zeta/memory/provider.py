"""Completion backend for project-memory work, not live session requests."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..protocol.types import (
    CompletionBackend,
    Message,
    MessageRole,
    StreamEventType,
    TextContent,
    ToolSchema,
)
from ..providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
)
from ..telemetry.final_body import (
    current_capture_home,
    current_logical_call,
    logical_call_scope,
)
from ..telemetry.owner import ProjectOwner
from ..telemetry.recorder import ObservationRecorder
from .reconciler import ReconciliationResponse

_RESPONSE_BYTE_LIMIT: ContextVar[int | None] = ContextVar(
    "memory_response_byte_limit", default=None
)


@contextmanager
def use_response_byte_limit(limit: int) -> Iterator[None]:
    """Stop a reconciliation stream after this many response bytes."""
    token = _RESPONSE_BYTE_LIMIT.set(limit)
    try:
        yield
    finally:
        _RESPONSE_BYTE_LIMIT.reset(token)


_HOLD_LISTENER: ContextVar[Callable[[str | None], None] | None] = ContextVar(
    "memory_hold_listener", default=None
)


@contextmanager
def report_provider_holds(listener: Callable[[str | None], None]) -> Iterator[None]:
    """Report a provider rate-limit hold's text while it lasts, then None."""
    token = _HOLD_LISTENER.set(listener)
    try:
        yield
    finally:
        _HOLD_LISTENER.reset(token)


def _bounded_response(parts: list[str], limit: int) -> str:
    return "".join(parts).encode()[:limit].decode("utf-8", errors="ignore")


async def complete_reconciliation(
    backend: CompletionBackend,
    prompt: str,
    budget: CompletionRetryBudget,
    *,
    project_id: str | None = None,
    capture_home: Path | None = None,
    capture_recorder: ObservationRecorder | None = None,
    capture_socket_path: Path | None = None,
) -> ReconciliationResponse:
    """Return one accepted response under an explicit shared retry budget."""
    request = [Message(MessageRole.USER, [TextContent(prompt)])]
    final: Message | None = None
    usage: dict[str, int] = {}
    response_parts: list[str] = []
    response_bytes = 0
    response_limit = _RESPONSE_BYTE_LIMIT.get()
    hold_listener = _HOLD_LISTENER.get()
    held = False
    recorder = capture_recorder
    sock = capture_socket_path
    if recorder is None:
        if capture_home is not None:
            recorder = ObservationRecorder.for_owner(
                capture_home, ProjectOwner.for_project(project_id or "default")
            )
        elif (bound := current_capture_home()) is not None:
            home, bound_sock = bound
            sock = sock or bound_sock
            recorder = ObservationRecorder.for_owner(
                home, ProjectOwner.for_project(project_id or "default")
            )
        elif (active := current_logical_call()) is not None:
            sock = sock or active.socket_path
            if isinstance(active.recorder.owner, ProjectOwner) and project_id is None:
                recorder = active.recorder
            else:
                recorder = ObservationRecorder.for_owner(
                    active.recorder.home, ProjectOwner.for_project(project_id or "default")
                )
    with logical_call_scope(
        recorder=recorder,
        logical_owner_class="memory",
        socket_path=sock,
    ):
        completion = backend.complete(
            request,
            _NO_TOOLS,
            control=CompletionControl(
                abort=None,
                reset=ResetPolicy.ALLOW_ASSISTANT_RESET,
                budget=budget,
                task_deadline=None,
            ),
        )
        try:
            async for event in completion:
                if hold_listener is not None:
                    # the hold ends at the reset or on a re-login
                    hold = event.type is StreamEventType.RETRY and event.data.get("kind") == "provider_rate_limit_hold"
                    if hold:
                        hold_listener(str(event.data["text"]))
                    elif held:
                        hold_listener(None)
                    held = hold
                if event.type is StreamEventType.ASSISTANT_RESET:
                    response_parts.clear()
                    response_bytes = 0
                    final = None
                    usage = {}
                    continue
                if event.type is StreamEventType.ERROR and event.error is not None:
                    raise RuntimeError(event.error.message)
                if event.type is StreamEventType.MESSAGE_UPDATE and event.delta:
                    response_parts.append(event.delta)
                    response_bytes += len(event.delta.encode())
                    if response_limit is not None and response_bytes > response_limit:
                        return ReconciliationResponse(
                            _bounded_response(response_parts, response_limit),
                            usage,
                            truncated=True,
                        )
                if event.type is StreamEventType.MESSAGE_END and event.message is not None:
                    final = event.message
                    raw_usage = event.data.get("usage")
                    if isinstance(raw_usage, dict):
                        usage = {
                            key: value
                            for key, value in raw_usage.items()
                            if isinstance(key, str)
                            and type(value) is int
                            and value >= 0
                        }
        finally:
            if held and hold_listener is not None:
                hold_listener(None)
            await completion.aclose()
    if final is None:
        raise RuntimeError("memory reconciler returned no final message")
    text = "".join(
        block.text for block in final.content if isinstance(block, TextContent)
    )
    if response_limit is not None and len(text.encode()) > response_limit:
        return ReconciliationResponse(
            _bounded_response([text], response_limit), usage, truncated=True
        )
    return ReconciliationResponse(text, usage)


_NO_TOOLS: Sequence[ToolSchema] = ()
