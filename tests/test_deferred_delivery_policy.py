from __future__ import annotations

from dataclasses import replace

import pytest

from zeta.core.delivery_tool_policy import PolicyRequest, PolicyRevision
from zeta.core.delivery_tool_policy._deferred import DeferredPolicies
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent


@pytest.mark.asyncio
@pytest.mark.platform
async def test_live_owner_does_not_authorize_unknown_historical_bound(tmp_path) -> None:
    with ConversationStore(tmp_path) as store:
        message = Message(MessageRole.USER, [TextContent("work")], metadata={"zeta.origin": MessageOrigin.USER.value})
        request = PolicyRequest.from_wire({"tools": ["read", "write"]})
        start = PolicyRevision("0" * 32, store.session_id, 1, 0, request.admit_send(), request.digest())
        store.append_client_delivery(
            "start", "send", "delivered",
            {"accepted": True, "session_id": store.session_id, "delivery_tool_policy": start.overlay.summary(inherited=False)},
            message=message, policy_request_digest=start.policy_request_digest, delivery_tool_policy=start,
        )
        patch = PolicyRequest.from_wire({"tools": ["read"]})
        latest = replace(start, revision=2, previous_revision=1, overlay=start.overlay.narrow(patch), policy_request_digest=patch.digest())
        store.append_client_delivery(
            "narrow", "steer", "queued",
            {"accepted": True, "delivery_tool_policy": latest.overlay.summary(inherited=False)},
            accepted_message=message, policy_request_digest=latest.policy_request_digest, delivery_tool_policy=latest,
        )
        policies = DeferredPolicies(store)
        live = (await policies.resolve((start,)))[start.causal_policy_id]
        assert live.current == latest
        invalid = replace(start, policy_request_digest="f" * 64)
        assert not await policies.resolve((invalid,)), "a live latest revision must not legitimize an uncommitted lower bound"
        assert (await policies.resolve((start,)))[start.causal_policy_id] is live
