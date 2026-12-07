"""Serve reclaims connections that finish hello but never attach.

In multi-controller mode only an observer without a subscription is unattached:
the controller role is a claim. Real unix and websocket sockets. The idle deadline is a server attribute the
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


async def _connected(server: Any, transport: Transport, clients: list[ReplayClient], **hello: Any) -> ReplayClient:
    client = await connect_replay(server, transport)
    clients.append(client)
    assert "result" in await negotiate(client, **{"replay": False, **hello})
    return client


async def _unattached_observer(
    server: Any, transport: Transport, clients: list[ReplayClient], replay: bool = False
) -> ReplayClient:
    """A multi-mode observer with no subscription; the caller made the server multi first."""
    return await _connected(server, transport, clients, observer=True, replay=replay)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_unattached_client_gets_typed_error_then_close(tmp_path: Path, transport: Transport) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = DEADLINE
    await server.start()
    clients: list[ReplayClient] = []
    try:
        await _connected(server, transport, clients, extra=MULTI)
        client, peer = await connect_peer(server, transport)
        clients.append(client)
        assert "result" in await negotiate(client, replay=False, observer=True)
        assert await _next_frame(client) == IDLE_EXPIRED, "the unattached connection was not expired"
        assert await _next_frame(client) is None, "the expired connection stayed open"
        await _until(lambda: peer not in server.connections.clients(), "expired client unregistered")
    finally:
        await _close(server, clients)
    # a repeated close after the expiry close is a no-op
    await asyncio.wait_for(server.close(), 10)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("claim", ("controller", "subscription"))
@pytest.mark.asyncio
async def test_attached_idle_client_outlives_an_unattached_deadline(
    tmp_path: Path, transport: Transport, claim: str
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = DEADLINE
    await server.start()
    clients: list[ReplayClient] = []
    try:
        # a multi controller with no session (a hosted tab with no chat yet) holds the controller role
        attached = owner = await _connected(server, transport, clients, extra=MULTI)
        if claim == "subscription":
            created = await owner.request(2, "new_session", {})
            attached = await _unattached_observer(server, transport, clients, replay=True)
            joined = await attached.request(2, "session_history_and_subscribe", {
                "session_id": created["result"]["session"]["session_id"],
            })
            assert "result" in joined, joined
        # the probe's deadline starts after the attached client went idle, so it expires later
        probe = await _unattached_observer(server, transport, clients)
        assert await _next_frame(probe) == IDLE_EXPIRED
        assert "result" in await attached.request(3, "status", {}), "an attached idle client was closed"
    finally:
        await _close(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_a_legacy_observer_without_a_subscription_outlives_the_deadline(
    tmp_path: Path, transport: Transport
) -> None:
    legacy = replay_server(tmp_path / "legacy", transport, _backend_factory)
    clock = replay_server(tmp_path / "clock", transport, _backend_factory)
    for server in (legacy, clock):
        server.unattached_idle_timeout = DEADLINE
        await server.start()
    legacy_clients: list[ReplayClient] = []
    clock_clients: list[ReplayClient] = []
    try:
        await _connected(legacy, transport, legacy_clients)
        observer = await _unattached_observer(legacy, transport, legacy_clients)
        # a multi server started after the legacy observer went idle measures its deadline
        await _connected(clock, transport, clock_clients, extra=MULTI)
        probe = await _unattached_observer(clock, transport, clock_clients)
        assert await _next_frame(probe) == IDLE_EXPIRED
        assert "result" in await observer.request(2, "status", {}), "a legacy observer was closed for idleness"
    finally:
        await _close(clock, clock_clients)
        await _close(legacy, legacy_clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_a_request_before_attaching_restarts_the_deadline(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = DEADLINE
    await server.start()
    started, gate = asyncio.Event(), asyncio.Event()
    list_sessions = registry.HANDLERS[MethodDescriptor.LIST_SESSIONS]

    async def gated(client: Any, request_id: Any, params: Any, controller: Any) -> object:
        if not gate.is_set():
            started.set()
            await await_or_fail(gate.wait(), what="probe expiry releases the gated list_sessions")
        return await list_sessions(client, request_id, params, controller)

    monkeypatch.setitem(registry.HANDLERS, MethodDescriptor.LIST_SESSIONS, gated)
    clients: list[ReplayClient] = []
    try:
        owner = await _connected(server, transport, clients, extra=MULTI)
        active = await _unattached_observer(server, transport, clients)
        await active.send(2, "list_sessions", {})
        await await_or_fail(started.wait(), what="gated list_sessions started")
        # the probe connects after the request started, so its expiry proves a full deadline passed during it
        probe = await _unattached_observer(server, transport, clients)
        assert await _next_frame(probe) == IDLE_EXPIRED
        gate.set()
        assert "result" in await active.response(2)
        # a round trip elsewhere lets a deadline wrongly counted from the request start fire first
        assert "result" in await owner.request(2, "list_sessions", {})
        assert "result" in await active.request(3, "list_sessions", {}), "the deadline counted time inside a request"
        # with no further request the restarted deadline still closes it
        assert await _next_frame(active) == IDLE_EXPIRED
    finally:
        gate.set()
        await _close(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_shutdown_with_a_pending_deadline_closes_once_without_the_idle_error(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    server.unattached_idle_timeout = 60  # pending for the whole test
    await server.start()
    clients: list[ReplayClient] = []
    try:
        await _connected(server, transport, clients, extra=MULTI)
        client = await _unattached_observer(server, transport, clients)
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
        await _close(server, clients)
