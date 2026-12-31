"""Exercise durable relay presence through a headless serve controller."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import partial

import httpx
import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail
from tests.support.server_client import event, open_serve_tcp, request
from zeta.core.slash import UsageTracker, build_slash_status
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import TextContent, ToolCall
from zeta.relay.bridge import RelayBridge
from zeta.relay.client import RelayClient, exchange_enrollment
from zeta.relay.credential import save_credential
from zeta.runtime.status import capture_slash_status
from zeta.server import ZetaServer
from zeta.tui.app import _status_card_lines


@asynccontextmanager
async def _serve(home, cwd, backend):
    server = ZetaServer(
        home=home, cwd=cwd, port=0, provider="codex", auto_memory=False,
        backend_factory=lambda _, model, __: (backend, model or "offline"),
    )
    try:
        await server.start()
        reader, writer = await open_serve_tcp(server)
        try:
            async def rpc(method, params=None):
                response = (await request(reader, writer, method, method, params))[-1]
                assert "result" in response, response
                return response["result"]

            await rpc("hello", {"protocol_version": "1.2", "features": [
                "resume_attach", "projects", "state_read_v1", "session_cwd", "relay_assignment_senders_v1",
            ]})
            yield server, rpc, lambda name: event(reader, name)
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.close()


def _render_status(loop, viewed_session_id):
    snapshot = capture_slash_status(
        loop, session_id=loop.store.session_id, provider="codex", model="offline",
        context_files=(), vim_mode=False, pending_approvals=(), usage_tracker=UsageTracker(loop.context_assembler),
        project_context_health=None, transcript_session_id=viewed_session_id,
    )
    return "\n".join("".join(text for _, text in line) for line in _status_card_lines(build_slash_status(snapshot)))


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [False, True])
async def test_headless_serve_resume_restores_one_relay_owner(tmp_path, monkeypatch, revoked):
    home, cwd = tmp_path / "home", tmp_path / "checkout"
    cwd.mkdir()
    def create_project():
        registry = ProjectRegistry(home / "projects")
        try:
            return registry.create_project("test", "relay restart", cwd)
        finally:
            registry._storage_lease.close()

    project = await asyncio.to_thread(create_project)
    relay = FakeRelay(lambda: (datetime.now(UTC) - datetime(2026, 1, 1, tzinfo=UTC)).total_seconds())
    calls = Counter()
    wakes = []
    secrets = []
    ack = asyncio.Event()
    wake_claimed = asyncio.Event()
    event_loop = asyncio.get_running_loop()
    backend = FakeBackend([] if revoked else [ScriptedTurn(content=[TextContent("checked the inbox")])])
    receiver = await exchange_enrollment(ORIGIN, "receiver", relay.issue_token(), transport=relay.transport)
    sender = await exchange_enrollment(ORIGIN, "sender", relay.issue_token(), transport=relay.transport)
    await asyncio.to_thread(save_credential, home, receiver)
    secrets.extend((receiver.bearer, sender.bearer))

    async def handle(request):
        route = request.url.path.rsplit("/", 1)[-1]
        calls[route] += 1
        response = await relay.handle(request)
        if route == "join" and response.status_code == 201:
            secrets.append(response.json()["bearer"])
        if route == "ack":
            ack.set()
        return response

    monkeypatch.setattr("zeta.runtime.loop.relay.RelayBridge", partial(RelayBridge, transport=httpx.MockTransport(handle)))
    claim_wake = ProjectInbox.claim_wake

    def wake(inbox, project_id, message_ids):
        outcome = claim_wake(inbox, project_id, message_ids)
        wakes.append((tuple(message_ids), outcome))
        event_loop.call_soon_threadsafe(wake_claimed.set)
        return outcome

    monkeypatch.setattr(ProjectInbox, "claim_wake", wake)
    address = f"receiver/{project.project_id}/runner"
    async with _serve(home, cwd, backend) as (first, rpc, _):
        session_id = (await rpc("new_session"))["session"]["session_id"]
        loop = first.controllers.attached().runtime.loop
        assert loop is not None
        result = await asyncio.wait_for(loop.tool_registry.execute(
            ToolCall("join", "relay", {"action": "join", "name": "runner"}),
            _skip_approval=True,
        ), 10)
        assert result["structuredContent"] == {"address": address}, result
        await asyncio.wait_for(relay.stream_opened.wait(), 10)
    assert calls["stream"] == 1
    relay.stream_opened.clear()
    if revoked:
        relay.revoke(receiver.machine_id)
    else:
        assert not relay._active_streams(address)
    session_dir = home / "sessions" / session_id
    metadata = session_dir / "meta.json"

    async with _serve(home, cwd, backend) as (restarted, rpc, next_event):
        await rpc("resume", {"session_id": session_id})
        assert calls["join"] == 2, "headless resume must rejoin without a model turn"
        assert not backend.calls
        assert json.loads(metadata.read_text())["relay_address"] == address
        loop = restarted.controllers.attached().runtime.loop
        assert loop is not None
        status = (await rpc("status"))["relay"]
        assert status["address"] == address
        if revoked:
            assert status["state"] == "degraded"
            assert "authorization" in status["last_error"]
            assert (await rpc("status"))["relay"] == status
            assert calls["stream"] == 1
            assert not relay._active_streams(address)
            assert not backend.calls
        else:
            assert status == {"state": "live", "address": address, "last_error": None}
            assert calls["stream"] == 2
            assert len(relay._active_streams(address)) == 1
            async with RelayClient(sender, transport=relay.transport) as client:
                source = await client.join(project.project_id, "d" * 32, "peer")
                await client.send(source, "a" * 32, address, "info", "one delivery", "hello")
                await asyncio.wait_for(ack.wait(), 10)
                await asyncio.wait_for(wake_claimed.wait(), 10)
            inbox = ProjectInbox(restarted.manager.project_registry, sessions_root=home / "sessions")
            imported = (await await_or_fail(asyncio.to_thread(inbox.snapshot, project.project_id), what="inbox snapshot"))["new"]
            assert [(row["id"], row["origin"]) for row in imported] == [("a" * 32, "relay")]
            assert all(ids == ("a" * 32,) for ids, _ in wakes)
            assert sum(outcome is True for _, outcome in wakes) == 1
            assert len(relay._active_streams(address)) == 1
            await asyncio.wait_for(next_event("turn_end"), 10)
            assert len(backend.calls) == 1
        assert f"relay: {status['state']} {address}" in _render_status(loop, session_id)
        assert "relay:" not in _render_status(loop, "viewed-child")
        stored = [file.read_bytes() for file in session_dir.rglob("*") if file.is_file()]
        assert all(secret.encode() not in data for secret in secrets for data in stored)
        assert not {"bearer", "join_id", "lease", "lease_expires_at"} & json.loads(metadata.read_text()).keys()
        left = await loop.tool_registry.execute(ToolCall("leave", "relay", {"action": "leave"}), _skip_approval=True)
        assert left["structuredContent"] == {"ok": True}
        assert "relay_address" not in json.loads(metadata.read_text())
        assert (await rpc("status"))["relay"] == {"state": "off", "address": None, "last_error": None}
        assert not relay._active_streams(address)
