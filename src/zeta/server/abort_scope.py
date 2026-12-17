"""Foreground and session abort request lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

from ..core.store._client_delivery import valid_client_delivery_id
from .protocol import ErrorDescriptor, ProtocolError

if TYPE_CHECKING:
    from ..runtime.loop.agent import AgentLoop

AbortScope = Literal["session", "foreground"]


def clear_pending_steering(
    features: set[str], loop: AgentLoop | None
) -> dict[str, int]:
    """Clear queued steering only for clients that negotiated abort scopes."""

    if "abort_scope" not in features:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "clear_steering requires the negotiated abort_scope feature",
        )
    if loop is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
    return {"cleared": loop.clear_pending_steering()}


def parse_abort_request(
    params: dict[str, object], features: set[str]
) -> tuple[AbortScope, str | None]:
    """Validate an abort request without changing legacy unscoped behavior."""

    scope = params.get("scope", "session")
    if "scope" in params and "abort_scope" not in features:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "scope requires the negotiated abort_scope feature",
        )
    if not isinstance(scope, str) or scope not in {"session", "foreground"}:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "scope must be 'session' or 'foreground'"
        )
    if "expected_delivery_id" not in params:
        return scope, None
    if "abort_expected_delivery" not in features:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "expected_delivery_id requires negotiated feature 'abort_expected_delivery'",
        )
    expected = params["expected_delivery_id"]
    if not valid_client_delivery_id(expected):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "expected_delivery_id must be 1-128 ASCII letters, digits, '.', '_', ':', or '-'",
        )
    return scope, expected


async def abort_active_turn(
    task: asyncio.Task[None] | None,
    *,
    scope: AbortScope,
    loop: AgentLoop | None,
    terminate_approvals: Callable[..., Awaitable[None]],
    before_cancel: Callable[[], None],
    cancel_task: bool = True,
) -> bool:
    """Cancel the captured turn using the selected ownership scope."""

    if task is None or task.done():
        return False
    foreground_only = scope == "foreground"
    if loop is not None:
        loop.abort(foreground_only=foreground_only, steering_drop_reason=None)
    await terminate_approvals(foreground_only=foreground_only)
    before_cancel()
    if cancel_task:
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return True
