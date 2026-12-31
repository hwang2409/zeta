"""Child-run list and safe-point follow-up request bodies."""

from __future__ import annotations

from typing import Any

from ...agent.pending_delivery import FollowUpQueued, send_rejection, send_to_run
from ...core.child_runs import child_run_rows
from ...protocol.types import MessageOrigin
from ..protocol import ErrorDescriptor, ProtocolError
from . import validation

_MAX_PAGE_SIZE = 100


def _page(params: dict[str, Any]) -> tuple[int, int]:
    offset = params.get("offset", 0)
    limit = params.get("limit", _MAX_PAGE_SIZE)
    if type(offset) is not int or offset < 0:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "offset must be a nonnegative integer"
        )
    if type(limit) is not int or not 1 <= limit <= _MAX_PAGE_SIZE:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            f"limit must be an integer from 1 to {_MAX_PAGE_SIZE}",
        )
    return offset, limit


async def list_runs(client: Any, params: dict[str, Any], controller) -> dict[str, object]:
    runtime = controller.runtime
    store = validation.active(runtime, params)
    offset, limit = _page(params)
    loop = runtime.loop
    running_handles = (
        loop._background_owner.active_instance_ids
        if loop is not None
        else frozenset()
    )
    rows = await client.connections.run_read(
        client, lambda: child_run_rows(store, running_handles=running_handles), controller
    )
    if not isinstance(rows, list):
        raise ProtocolError(
            ErrorDescriptor.STATE_UNAVAILABLE, "child run state is unavailable"
        )
    from ...core.child_runs import child_run_for_features

    # Owner state is live and loop-bound, so read it here rather than off-loop.
    markers = store.agent_children()
    page = [
        {
            **child_run_for_features(row, child_recovery="child_recovery" in client.features),
            "accepts_send": loop is not None
            and send_rejection(store, row["run_id"], markers, owner=loop._background_owner) is None,
        }
        for row in rows[offset : offset + limit]
    ]
    page = [project_policy(client, loop, row) for row in page]
    result: dict[str, object] = {"runs": page}
    next_offset = offset + len(page)
    if next_offset < len(rows):
        result["next_offset"] = next_offset
    return result


def project_policy(client: Any, loop: Any, row: dict[str, Any]) -> dict[str, Any]:
    if "delivery_tool_policy_v1" in client.features:
        from ...runtime.status import viewed_delivery_policy

        if (summary := viewed_delivery_policy(loop, row["run_id"])) is not None:
            return {**row, "delivery_tool_policy": summary}
    return row


async def send(params: dict[str, Any], controller) -> dict[str, object]:
    from ...input_redaction import redact_oauth_callbacks

    runtime = controller.runtime
    store = validation.active(runtime, params)
    run_id = params.get("run_id")
    text = params.get("text")
    if type(run_id) is not str or not run_id:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "run_id must be a nonempty string"
        )
    if type(text) is not str or not text.strip():
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "text must be a nonempty string"
        )
    loop = runtime.loop
    if loop is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
    sent = await send_to_run(
        store,
        run_id,
        redact_oauth_callbacks(text),
        owner=loop._background_owner,
        channel=loop._background_owner.conversation_channel,
        origin=MessageOrigin.USER,
    )
    if not isinstance(sent, FollowUpQueued):
        raise ProtocolError(ErrorDescriptor.STATE_UNAVAILABLE, sent)
    return {"accepted": True, "run_id": run_id}
