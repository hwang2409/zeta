"""Guard relay tool identity, error redaction, and operator surfaces."""
from __future__ import annotations

from contextlib import asynccontextmanager
from secrets import token_urlsafe
from uuid import uuid4

import httpx
import pytest

from tests.support.branch_reads import branch_entries
from tests.support.fake_backend import FakeBackend
from tests.tool_card_snapshots import _render
from zeta.agent.tool_results import validated_tool_result
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    StreamEvent,
    StreamEventType,
    ToolCall,
    is_visible_harness_notice,
)
from zeta.relay.bridge import RelayBridge
from zeta.relay.credential import Credential, save_credential
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import notification_wire_event, tool_end
from zeta.skills import SkillCatalog
from zeta.tools.registry import ToolRegistry
from zeta.tools.relay import register_relay
from zeta.tui.render import render_event


@asynccontextmanager
async def _register(tmp_path, get_bridge):
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    register_relay(registry, get_bridge)
    try:
        yield registry
    finally:
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["project_id", "session_id", "from", "server"])
@pytest.mark.parametrize("action", ["join", "send"])
async def test_relay_rejects_identity_overrides(tmp_path, action, field):
    def unexpected_bridge():
        pytest.fail("identity override reached the relay bridge")

    fields = {"name": "runner"} if action == "join" else {
        "to": "machine/project/runner", "kind": "info", "title": "note", "body": "",
    }
    call = ToolCall("call", "relay", {"action": action, **fields, field: "override"})
    async with _register(tmp_path, unexpected_bridge) as registry:
        result = await registry.execute(call)
    assert result["isError"] is True
    assert result["structuredContent"]["error"]["kind"] == "invalid_arguments"
    assert f"does not allow {field}" in result["content"][0]["text"]


def _bridge(tmp_path, *, transport=None):
    # These calls stop during initial join, before there can be an inbox import.
    return RelayBridge(
        tmp_path, None, project_id="project", session_id=uuid4().hex, notify=lambda: None,
        notice=lambda _: None, transport=transport,
    )


@pytest.mark.asyncio
async def test_relay_transport_error_does_not_expose_authorization(tmp_path):
    bearer = token_urlsafe(32)
    save_credential(tmp_path, Credential("https://relay.invalid", uuid4().hex, "runner", bearer))

    def fail(request):
        if request.url.path == "/relay/healthz":
            assert "Authorization" not in request.headers
            return httpx.Response(200, json={"status": "ok"})
        assert request.url.path == "/relay/api/join"
        assert request.headers["Authorization"] == f"Bearer {bearer}"
        raise httpx.ConnectError(f"Authorization: {request.headers['Authorization']}", request=request)

    transport = httpx.MockTransport(fail)
    bridge = _bridge(tmp_path, transport=transport)
    try:
        async with _register(tmp_path, lambda: bridge) as registry:
            before = await registry.execute(ToolCall("before", "relay", {"action": "status"}))
            result = await registry.execute(ToolCall("call", "relay", {"action": "join", "name": "runner"}))
            status = await registry.execute(ToolCall("after", "relay", {"action": "status"}))
    finally:
        await bridge.aclose()
    assert result["isError"] is True
    assert result["content"][0]["text"] == "cannot reach the relay; try again later"
    assert status == before, "a failed join must not change the public status while off"
    assert status["structuredContent"] == {
        "state": "off", "address": None, "last_error": None, "text": "relay is off; join an address to become reachable",
    }
    assert bearer not in repr((result, status))
    assert "Authorization" not in repr((result, status))


@pytest.fixture
async def relay_join_event(tmp_path):
    bridge = _bridge(tmp_path)
    try:
        async with _register(tmp_path, lambda: bridge) as registry:
            call = ToolCall("call", "relay", {"action": "join", "name": "runner"})
            result = validated_tool_result(await registry.execute(call), call.id)
        return StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result)
    finally:
        await bridge.aclose()


@pytest.mark.asyncio
async def test_relay_not_enrolled_renders_in_tui(relay_join_event):
    rendered = _render(relay_join_event.tool_call, relay_join_event.tool_result)
    assert "relay" in rendered
    assert "this machine is not enrolled" in rendered


@pytest.mark.asyncio
async def test_relay_not_enrolled_maps_to_serve_tool_end(relay_join_event):
    mapped = tool_end(relay_join_event, fidelity=True)
    assert mapped["tool_call"]["name"] == "relay"
    assert mapped["tool_result"]["is_error"] is True
    assert mapped["tool_result"]["content"] == "this machine is not enrolled; henry runs `zeta relay enroll ...`"


@pytest.mark.asyncio
async def test_relay_notice_is_persisted_before_live_presentation(tmp_path):
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        events = []
        loop.set_background_event_sink(events.append)
        try:
            loop._notice_relay("revoked")
        finally:
            await loop.close()
        [event] = events
        [entry] = branch_entries(store)
        assert is_visible_harness_notice(entry.data["message"])
        assert event.row_seq == entry.seq
        assert event.data["notification_id"] == entry.id
        assert notification_wire_event(event.data["kind"], "1.2").value == "sub_agent_receipt"
        assert "relay: access was revoked" in render_event(event).plain
