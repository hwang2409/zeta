"""Serve reclaims connections that finish hello but never attach, and names capacity refusals.

Real unix and websocket sockets. The idle deadline is a server attribute the
tests shorten; every wait is bounded and no test sleeps.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    ReplayClient,
    Transport,
    connect_peer,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.test_server_replay_table import _backend_factory
from tests.test_server_session_park import _until
from zeta.server.connections import MAX_CONNECTIONS
from zeta.server.handlers import registry
from zeta.server.protocol import MethodDescriptor

IDLE_EXPIRED = {
    "jsonrpc": "2.0",
    "id": None,
    "error": {
        "code": -32001,
        "message": "unattached connection idle deadline expired",
        "data": {"code": "unattached_idle_timeout"},
    },
}
MULTI = ("multi_controller",)
# long enough that a client's next request after hello always beats it, short enough to wait out
DEADLINE = 1.0


async def _next_frame(client: ReplayClient) -> dict[str, Any] | None:
    """The next frame, or None at EOF or after 10 s without one."""
    try:
        return await asyncio.wait_for(client._read_or_eof(), 10)
    except TimeoutError:
        return None


async def _close(server: Any, clients: list[ReplayClient]) -> None:
    for client in clients:
        await asyncio.wait_for(client.close(), 10)
    await asyncio.wait_for(server.close(), 10)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_unattached_client_gets_typed_error_then_close(tmp_path: Path, transport: Transport) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = DEADLINE
    await server.start()
    client, peer = await connect_peer(server, transport)
    try:
        assert "result" in await negotiate(client, replay=False, extra=MULTI)
        assert await _next_frame(client) == IDLE_EXPIRED, "the unattached connection was not expired"
        assert await _next_frame(client) is None, "the expired connection stayed open"
        await _until(lambda: peer not in server.connections.clients(), "expired client unregistered")
    finally:
        await _close(server, [client])
    # a repeated close after the expiry close is a no-op
    await asyncio.wait_for(server.close(), 10)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("claim", ("session", "subscription"))
@pytest.mark.asyncio
async def test_attached_idle_client_outlives_an_unattached_deadline(
    tmp_path: Path, transport: Transport, claim: str
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = DEADLINE
    await server.start()
    owner = await connect_replay(server, transport)
    clients = [owner]
    try:
        assert "result" in await negotiate(owner, replay=False, extra=MULTI)
        created = await owner.request(2, "new_session", {})
        attached = owner
        if claim == "subscription":
            attached = await connect_replay(server, transport)
            clients.append(attached)
            assert "result" in await negotiate(attached, observer=True)
            joined = await attached.request(2, "session_history_and_subscribe", {
                "session_id": created["result"]["session"]["session_id"],
            })
            assert "result" in joined, joined
        # the probe's deadline starts after the attached client went idle, so it expires later
        probe = await connect_replay(server, transport)
        clients.append(probe)
        assert "result" in await negotiate(probe, replay=False, extra=MULTI)
        assert await _next_frame(probe) == IDLE_EXPIRED
        assert "result" in await attached.request(3, "status", {}), "an attached idle client was closed"
    finally:
        await _close(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_a_request_before_attaching_restarts_the_deadline(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = DEADLINE
    await server.start()
    started, gate = asyncio.Event(), asyncio.Event()
    status = registry.HANDLERS[MethodDescriptor.STATUS]

    async def gated(client: Any, request_id: Any, params: Any, controller: Any) -> object:
        if not gate.is_set():
            started.set()
            await await_or_fail(gate.wait(), what="probe expiry releases the gated status")
        return await status(client, request_id, params, controller)

    monkeypatch.setitem(registry.HANDLERS, MethodDescriptor.STATUS, gated)
    active = await connect_replay(server, transport)
    probe = await connect_replay(server, transport)
    clients = [active, probe]
    try:
        assert "result" in await negotiate(active, replay=False, extra=MULTI)
        assert "result" in await negotiate(probe, replay=False, extra=MULTI)
        await active.send(2, "status", {})
        await await_or_fail(started.wait(), what="gated status started")
        # the probe connected after the active client, so its deadline proves the active one's elapsed
        assert await _next_frame(probe) == IDLE_EXPIRED
        gate.set()
        assert "result" in await active.response(2)
        assert "result" in await active.request(3, "status", {}), "the deadline did not restart after a request"
        # with no further request the restarted deadline still closes it
        assert await _next_frame(active) == IDLE_EXPIRED
    finally:
        gate.set()
        await _close(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_connection_over_capacity_gets_typed_refusal(tmp_path: Path, transport: Transport) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.hello_timeout = 60  # the held slots stay open for the whole test
    await server.start()
    clients: list[ReplayClient] = []
    try:
        for _ in range(MAX_CONNECTIONS):
            client, _peer = await connect_peer(server, transport)
            clients.append(client)
        refused = await connect_replay(server, transport)
        clients.append(refused)
        assert await _next_frame(refused) == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32001, "message": "connection limit reached"},
        }, "the over-capacity connection closed without a typed error"
        assert await _next_frame(refused) is None
        assert len(server.connections.clients()) == MAX_CONNECTIONS
    finally:
        await _close(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_shutdown_with_a_pending_deadline_closes_once_without_the_idle_error(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = 60  # pending for the whole test
    await server.start()
    client = await connect_replay(server, transport)
    try:
        assert "result" in await negotiate(client, replay=False, extra=MULTI)
        connections = server.connections
        closing = asyncio.create_task(server.close())
        frames = []
        while (frame := await _next_frame(client)) is not None:
            frames.append(frame)
        await await_or_fail(closing, what="server close with a pending unattached deadline")
        # server_closing is queued, not promised before the transport closes; the idle error never appears
        assert all(frame.get("params", {}).get("event") == "server_closing" for frame in frames), frames
        assert connections.clients() == (), "shutdown left the unattached client registered"
    finally:
        await _close(server, [client])
