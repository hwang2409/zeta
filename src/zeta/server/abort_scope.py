"""Foreground and session abort request lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

from ..core.store._client_delivery import valid_client_delivery_id
from . import event_contract
from .delivery import TurnOutcome
from .protocol import ErrorDescriptor, EventDescriptor, ProtocolError

if TYPE_CHECKING:
    from ..runtime.loop.agent import AgentLoop
    from .session_controllers import SessionUse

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


class TurnAbort:
    """Share one abort completion per turn generation."""

    def __init__(
        self,
        *,
        session_id: Callable[[], str | None],
        loop: Callable[[], AgentLoop | None],
        terminate_approvals: Callable[..., Awaitable[None]],
        mark_canceled: Callable[[TurnOutcome], None],
        cancel_task: Callable[[asyncio.Task[None]], bool],
        notify: Callable[[EventDescriptor, str | None], Awaitable[object]],
    ) -> None:
        self._session_id = session_id
        self._loop = loop
        self._terminate_approvals = terminate_approvals
        self._mark_canceled = mark_canceled
        self._cancel_task = cancel_task
        self._notify = notify
        self._claim: tuple[int, asyncio.Task[dict[str, object]]] | None = None

    def reset(self) -> None:
        """Forget the previous generation's claim when a new turn starts."""

        self._claim = None

    async def abort(
        self,
        generation: int,
        turn_task: asyncio.Task[None] | None,
        scope: AbortScope,
        *,
        owned: bool | None = None,
        use: SessionUse | None = None,
    ) -> dict[str, object]:
        """Join or start the abort of ``generation``; ``owned`` is set only
        for a conditional abort and says whether its delivery is in the turn."""

        claim = self._claim
        # Decided in this synchronous block, so no turn starts or ends between.
        if owned is not None and not (
            owned and claim is not None and claim[0] == generation
        ):
            if turn_task is None or turn_task.done():
                return {"aborted": False, "skipped": "no_turn"}
            if not owned:
                return {"aborted": False, "skipped": "other_turn"}
        if claim is not None and claim[0] == generation:
            return await asyncio.shield(claim[1])
        if turn_task is None or turn_task.done():
            return {"aborted": False}
        completion = asyncio.create_task(self._abort_turn(turn_task, scope))
        self._claim = (generation, completion)
        if use is not None:
            use.transfer_to(completion)
        return await asyncio.shield(completion)

    async def _abort_turn(
        self, turn_task: asyncio.Task[None], scope: AbortScope
    ) -> dict[str, object]:
        session_id = self._session_id()
        outcome = (
            TurnOutcome.FOREGROUND_CANCELED
            if scope == "foreground"
            else TurnOutcome.SESSION_CANCELED
        )

        def mark_canceled() -> None:
            if turn_task is not None and not turn_task.done():
                self._mark_canceled(outcome)

        aborted = await abort_active_turn(
            turn_task,
            scope=scope,
            loop=self._loop(),
            terminate_approvals=self._terminate_approvals,
            before_cancel=mark_canceled,
            cancel_task=self._cancel_task(turn_task),
        )
        if aborted:
            await self._notify(
                event_contract.AUXILIARY_WIRE_EVENTS[
                    event_contract.AuxiliaryEvent.TURN_ABORTED
                ],
                session_id,
            )
        return {"aborted": aborted}
