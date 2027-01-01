"""Prepare and commit a reserved watch singleton on the real dispatch path."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from ...agent.pending_delivery import PreparedRequest
from ...core.checkpoints.mutation import ConversationGenerationConflict
from ...core.context import BudgetExceeded
from ...protocol.types import ErrorInfo
from ._completion import account_generation

if TYPE_CHECKING:
    from ...agent.pending_delivery import StepDeliveryFlow
    from .agent import AgentLoop


def request_route(loop: AgentLoop) -> tuple[str, str]:
    return getattr(loop.backend, "provider", ""), getattr(loop.backend, "model", "")


def request_stamp(loop: AgentLoop) -> tuple:
    return (id(loop.backend), request_route(loop), account_generation(loop)(),
            loop.context_assembler.estimator_token_budget)


async def refuse(flow: StepDeliveryFlow, prepared: PreparedRequest) -> ErrorInfo:
    claim = prepared.watch
    dispatch = flow.watch_dispatch
    assert claim is not None and dispatch is not None
    retained = claim.route is not None or claim.row.watch_id in flow.store.delivery_fold.watch_results
    status = "watch_delivery_blocked" if retained else "watch_no_capacity"
    try:
        if not await dispatch.settle(claim, status):
            return ErrorInfo("watch_access_refused", "watch grant or candidate changed")
    except OSError:
        return ErrorInfo("watch_delivery_interrupted", "watch admission status did not settle")
    if retained:
        return ErrorInfo(status, "watch input retained; restore the provider route and retry the watch")
    return ErrorInfo(status, "watch result does not fit; change capacity and retry the watch")


class WatchDispatchRefused(Exception):
    def __init__(self, error: ErrorInfo) -> None:
        super().__init__(error.message)
        self.error = error


async def finalize(
    loop: AgentLoop, flow: StepDeliveryFlow, prepared: PreparedRequest,
) -> PreparedRequest | ErrorInfo:
    """Use the final registry schemas and never rewrite them after this gate."""
    claim = prepared.watch
    dispatch = flow.watch_dispatch
    assert claim is not None and dispatch is not None
    assembler = loop.context_assembler
    route = request_route(loop)
    stamp = request_stamp(loop)
    # An account/route change invalidates the assembled account-safe prefix.
    if not prepared.messages or prepared.watch_stamp != stamp or (claim.route is not None and claim.route != route):
        return await refuse(flow, prepared)
    schemas = deepcopy(loop._active_tool_schemas())
    try:
        admission = await assembler.admit_request(prepared.messages, schemas)
    except BudgetExceeded:
        return await refuse(flow, prepared)
    if stamp != request_stamp(loop) or schemas != loop._active_tool_schemas():
        return await refuse(flow, prepared)
    return replace(prepared, admitted_request=admission)


async def commit_for_dispatch(loop: AgentLoop, flow: StepDeliveryFlow, prepared: PreparedRequest) -> None:
    claim = prepared.watch
    dispatch = flow.watch_dispatch
    admission = prepared.admitted_request
    assert claim is not None and dispatch is not None and admission is not None
    stamp = prepared.watch_stamp
    generation = prepared.watch_generation
    assert generation is not None
    if generation != flow.store.conversation_generation:
        raise WatchDispatchRefused(ErrorInfo("watch_delivery_interrupted", "watch request generation changed"))
    schemas = list(admission.tool_schemas)
    if stamp != request_stamp(loop) or schemas != loop._active_tool_schemas():
        raise WatchDispatchRefused(await refuse(flow, prepared))
    if loop._abort_admitted:
        raise WatchDispatchRefused(ErrorInfo("watch_delivery_interrupted", "watch dispatch was interrupted"))
    try:
        if claim.route is None and claim.row.watch_id not in flow.store.delivery_fold.watch_results:
            await dispatch.commit(claim, request_route(loop), generation)
        publication = await dispatch.authorize_claim(claim)
    except ConversationGenerationConflict as exc:
        raise WatchDispatchRefused(ErrorInfo("watch_delivery_interrupted", "watch request generation changed")) from exc
    except OSError as exc:
        raise WatchDispatchRefused(ErrorInfo("watch_delivery_interrupted", "watch input write did not settle")) from exc
    except (LookupError, ValueError) as exc:
        raise WatchDispatchRefused(ErrorInfo("watch_access_refused", "watch owner, grant, or candidate changed")) from exc
    # The off-loop fenced write may have raced a route/limit/authority change.
    # Keep the commit, but do not send it under a different request plan.
    if stamp != request_stamp(loop) or schemas != loop._active_tool_schemas():
        raise WatchDispatchRefused(await refuse(flow, prepared))
    if loop._abort_admitted:
        raise WatchDispatchRefused(ErrorInfo("watch_delivery_interrupted", "watch dispatch was interrupted"))
    try:
        with publication:
            flow.activate_watch(prepared)
    except ValueError as exc:
        raise WatchDispatchRefused(ErrorInfo("watch_access_refused", "watch grant or candidate changed")) from exc
