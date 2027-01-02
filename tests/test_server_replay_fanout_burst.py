"""A parallel agent fan-out must not evict fast replay subscribers.

Every test runs a real ``zeta serve`` over a unix socket and a websocket. One
model response starts many background children at once; their events reach the
owner and the observers faster than one loop turn can write them.
"""
from __future__ import annotations

import asyncio
import functools
import socket
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.replay_transport import (
    ReplayClient,
    Transport,
    connect_replay,
    negotiate,
)
from tests.support.sockets import short_socket_path
from zeta.protocol.types import TextContent, ToolCall
from zeta.server import ZetaServer, session_replay
from zeta.server import transport as serve_transport
from zeta.server.protocol import EventDescriptor
from zeta.server.server import _Client
from zeta.server.session_replay import output as replay_output

pytest_plugins = ("tests.support.socket_fixtures",)

TRANSPORTS: tuple[Transport, ...] = ("unix", "websocket")
FEATURES = ("session_replay_seq", "child_runs", "child_run_events", "child_recovery")


@pytest.fixture(autouse=True)
def _keepalive_pings_without_a_pong_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """These clients share serve's loop, so the kernel buffers a whole burst ahead of them and
    a pong waits behind it. On a slow runner that lag passes the 20 s pong deadline and serve
    closes a fast reader mid-burst, which is not the eviction under test (ZETA-657)."""
    # test-contract: seam serve still pings; an in-process client's pong lag is serve's own load
    monkeypatch.setattr(serve_transport, "serve", functools.partial(serve_transport.serve, ping_timeout=None))


def _server(tmp_path: Path, transport: Transport, width: int) -> ZetaServer:
    """A real serve whose children run their tools without approval prompts, as with --yolo."""
    endpoint: dict[str, Any] = (
        {"socket_path": short_socket_path(tmp_path)} if transport == "unix" else {"port": 0, "ws_port": 0}
    )
    return ZetaServer(
        home=tmp_path, cwd=tmp_path, provider="codex", cli_yolo=True,
        backend_factory=lambda provider, model, home: (_fanout_backend(width), model or "offline"),
        **endpoint,
    )


def _fanout_backend(width: int) -> PerActorFakeBackend:
    calls = [
        ToolCall(f"agent-{index}", "agent", {
            "prompt": f"child-{index}", "description": f"worker {index}", "background": True,
        })
        for index in range(width)
    ]
    return PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=calls),
            ScriptedTurn([TextContent("parent done")]),
            *(ScriptedTurn([TextContent("noted")]) for _ in range(width)),
        ],
        {
            f"child-{index}": [
                # each child runs four tools at once, as orchestrated workers do
                ScriptedTurn(tool_calls=[
                    ToolCall(f"work-{index}-{call}", "bash", {"command": "seq 1 50"}) for call in range(4)
                ]),
                ScriptedTurn([TextContent(f"child {index} done")]),
            ]
            for index in range(width)
        },
        parent_prompt="delegate",
    )


async def _joined(server: Any, transport: Transport, session_id: str, *, observer: bool) -> ReplayClient:
    client = await connect_replay(server, transport)
    await negotiate(client, observer=observer, extra=FEATURES, protocol_version="1.2")
    joined = await client.request(50, "session_history_and_subscribe", {"session_id": session_id})
    assert "error" not in joined, joined
    return client


async def _until_children_end(client: ReplayClient, width: int) -> list[dict[str, Any]]:
    """Every frame up to the last child's terminal tool_end, or the stream's end."""
    frames: list[dict[str, Any]] = []
    done: set[str] = set()
    while len(done) < width:
        frame = await client.read()
        frames.append(frame)
        params = frame.get("params") or {}
        if "error" in frame or params.get("event") == "replay_stream_ended":
            break
        call = (params.get("tool_call") or {}).get("id", "")
        if params.get("event") == "tool_end" and call.startswith("agent-") and "notification_id" in (params.get("data") or {}):
            done.add(call)
    return frames


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("width", (10, 60))
async def test_parallel_agent_fanout_keeps_fast_owner_and_observers(
    tmp_path: Path, transport: Transport, width: int
) -> None:
    server = _server(tmp_path, transport, width)
    await server.start()
    clients: list[ReplayClient] = []
    try:
        owner = await connect_replay(server, transport)
        clients.append(owner)
        await negotiate(owner, extra=FEATURES, protocol_version="1.2")
        created = await owner.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        assert "error" not in await owner.request(3, "session_history_and_subscribe", {"session_id": session_id})
        for _ in range(2):
            clients.append(await _joined(server, transport, session_id, observer=True))
        await owner.send(4, "send", {"text": "delegate"})
        # every subscriber reads as it arrives, like a live client
        received = await await_or_fail(
            asyncio.gather(*(_until_children_end(client, width) for client in clients)),
            what=f"{width} children end", timeout=60,
        )
        for frames in received:
            ended = [frame for frame in frames if (frame.get("params") or {}).get("event") == "replay_stream_ended"]
            errors = [frame["error"] for frame in frames if "error" in frame]
            assert not ended, f"a fast subscriber was evicted by a {width}-wide fan-out: {ended}"
            assert not errors, f"a fast subscriber got an output error in a {width}-wide fan-out: {errors}"
    finally:
        for client in clients:
            await client.close()
        await server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_a_stuck_observer_is_still_evicted_within_the_record_cap(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    width = 60
    server = _server(tmp_path, transport, width)
    await server.start()
    clients: list[ReplayClient] = []
    stuck: list[_Client] = []
    release = asyncio.Event()
    original_write = _Client._write_physical

    async def stall_one_observer(owner: _Client, payload: bytes) -> bool:
        if owner.role == "observer" and (not stuck or stuck[0] is owner) and b"agent-" in payload:
            if not stuck:
                stuck.append(owner)
            await await_or_fail(release.wait(), what="release the stuck observer", timeout=60)
        return await original_write(owner, payload)

    peaks: dict[object, int] = {}
    try:
        owner = await connect_replay(server, transport)
        clients.append(owner)
        await negotiate(owner, extra=FEATURES, protocol_version="1.2")
        created = await owner.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        assert "error" not in await owner.request(3, "session_history_and_subscribe", {"session_id": session_id})
        for _ in range(2):
            clients.append(await _joined(server, transport, session_id, observer=True))
        replay = server.connections.replay
        reserve = replay.reserve

        def measured(key: Any, size: int, *rest: Any) -> Any:
            victim = reserve(key, size, *rest)
            charges = replay._charges.get(key)
            peaks[key] = max(peaks.get(key, 0), charges.records if charges else 0)
            return victim

        # test-contract: seam record each stream's peak queued records
        monkeypatch.setattr(replay, "reserve", measured)
        evicted = asyncio.Event()
        invalidate = server.connections.invalidate_replay_connection

        def observed_eviction(connection: Any, *args: Any, reason: str | None = None, **kwargs: Any) -> Any:
            if reason == "evicted":
                evicted.set()
            return invalidate(connection, *args, reason=reason, **kwargs)

        # test-contract: seam release the stuck socket only after the server evicts its stream
        monkeypatch.setattr(server.connections, "invalidate_replay_connection", observed_eviction)
        # test-contract: seam one observer's socket stops draining at its first child frame
        monkeypatch.setattr(_Client, "_write_physical", stall_one_observer)
        await owner.send(4, "send", {"text": "delegate"})
        # every subscriber reads as it arrives; the stuck one reads again once evicted
        reads = asyncio.gather(*(_until_children_end(client, width) for client in clients))

        try:
            try:
                await await_or_fail(evicted.wait(), what="the stuck observer is evicted", timeout=60)
            finally:
                release.set()
            frames, *observed = await await_or_fail(reads, what="every child ends", timeout=60)
        finally:
            reads.cancel()
        assert stuck, "the stall never engaged"
        ends = [
            [f["params"] for f in received if (f.get("params") or {}).get("event") == "replay_stream_ended"]
            for received in (frames, *observed)
        ]
        assert [len(end) for end in ends] in ([0, 1, 0], [0, 0, 1]), f"only the stuck observer ends: {ends}"
        ended = next(end[0] for end in ends if end)
        assert ended["reason"] == "evicted"
        assert peaks[ended["stream_id"]] <= session_replay.REPLAY_BURST_STREAM_RECORDS, (
            "a stuck observer outgrew the burst cap"
        )
    finally:
        release.set()
        for client in clients:
            await client.close()
        await server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_a_write_older_than_the_stall_time_keeps_up_while_its_peer_reads(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy loop or host makes a fast peer's write wait past the stall time; only a
    peer that reads none of its backlog for that long has stopped (ZETA-657)."""
    # test-contract: seam a short stall time stands in for a slow runner
    monkeypatch.setattr(replay_output, "WRITER_STALL_SECONDS", 0.05)
    server = _server(tmp_path, transport, 1)
    await server.start()
    clients: list[ReplayClient] = []
    try:
        owner = await connect_replay(server, transport)
        clients.append(owner)
        await negotiate(owner, extra=FEATURES, protocol_version="1.2")
        created = await owner.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        assert "error" not in await owner.request(3, "session_history_and_subscribe", {"session_id": session_id})
        observer = await _joined(server, transport, session_id, observer=True)
        clients.append(observer)
        connections = server.connections
        state = next(state for state in connections._connections.values() if state.role == "observer")
        output, stream = state.output, connections.replay.stream_id(state.connection)
        assert output is not None and stream is not None
        transport_buffer = state.connection.writer.transport
        # test-contract: seam a write waits until its peer read the whole backlog, so one read cannot end it
        transport_buffer.set_write_buffer_limits(high=512_000, low=0)
        peer_socket = observer.writer.transport

        def pending() -> bool:
            return output.current_write is not None and not output.current_write.done()

        # small fixed kernel buffers on both ends: the kernel fills with a few KB of the backlog at
        # once, so the server transport's own buffer passes its high mark and stops moving while
        # the peer is paused, on any kernel (Linux TCP loopback autotunes them to MBs, which hid
        # every write from the peer)
        peer_socket.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        transport_buffer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        # the observer's socket reads nothing while frames arrive, so one write waits on its peer
        peer_socket.pause_reading()
        # publish until a write waits, at most 8 MB: far past the 512 KB high mark plus the
        # kernel buffers
        for published in range(48_000, 8_000_000, 48_000):
            connections.publish_connection(
                state.connection, EventDescriptor.ASSISTANT_DELTA, session_id, delta="x" * 48_000,
            )
            await asyncio.sleep(0)
            if pending():
                break
        assert pending(), (
            f"no write waited on the peer after {published} bytes: "
            f"transport holds {transport_buffer.get_write_buffer_size()}"
        )
        # test-contract: latency the stall rule ages a pending write on the loop clock
        await asyncio.sleep(0.1)
        assert not connections._stream_keeps_up(stream), "a peer that read nothing keeps up"
        unread = transport_buffer.get_write_buffer_size()
        # the peer reads again, and stops once the server's backlog moved
        peer_socket.resume_reading()
        try:
            # the kernel's window update or retransmit takes real time: wait on bytes, not turns
            async with asyncio.timeout(hang_guard(10)):
                while transport_buffer.get_write_buffer_size() >= unread:
                    await asyncio.sleep(0)
        except TimeoutError:
            pass
        peer_socket.pause_reading()
        assert transport_buffer.get_write_buffer_size() < unread, "the peer's read moved no bytes"
        assert pending(), "the write finished: the peer read its whole backlog"
        assert connections._stream_keeps_up(stream), "a peer that reads its backlog was called stalled"
    finally:
        for client in clients:
            await client.close()
        await server.close()


def test_burst_room_spares_only_a_fast_largest_holder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the normal global record cap the largest holder is the victim, as on main,
    unless it is a stream that keeps up: burst room is not a new global order."""
    replay = session_replay.SessionReplay(session_replay._ReceiptLedger())
    monkeypatch.setattr(replay, "connection_for", lambda key: object())
    holder, fast = session_replay.ReplayScopeId.top("holder"), "fast-stream"

    def keeps_up(key: object) -> bool:
        return key == fast

    assert replay.reserve(holder, 5) is None
    monkeypatch.setattr(session_replay, "REPLAY_MAX_RECORDS", 1)
    assert replay.reserve(fast, 1, keeps_up) == holder, "a fast charge did not end the largest holder"
    replay.drop_charges(holder)
    for _ in range(3):
        assert replay.reserve(fast, 10, keeps_up) is None, "a fast largest holder was ended below the burst cap"


def test_a_stalled_charge_never_evicts_a_fast_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under global record pressure a stalled stream or a scope ends the largest stalled stream, not a fast one."""
    replay = session_replay.SessionReplay(session_replay._ReceiptLedger())
    monkeypatch.setattr(replay, "connection_for", lambda key: object())
    fast, stalled = "fast-stream", "stalled-stream"

    def keeps_up(key: object) -> bool:
        return key == fast

    for _ in range(3):
        assert replay.reserve(fast, 10, keeps_up) is None
    assert replay.reserve(stalled, 1, keeps_up) is None
    monkeypatch.setattr(session_replay, "REPLAY_MAX_RECORDS", 2)
    assert replay.reserve(stalled, 1, keeps_up) == stalled, "a stalled charge evicted a fast stream"
    scope = session_replay.ReplayScopeId.top("scope")
    assert replay.reserve(scope, 1, keeps_up) == stalled, "a scope charge evicted a fast stream"
    assert replay.reserve(fast, 10, keeps_up) == stalled, "a fast burst past the normal cap ends the stalled stream"


def test_a_scope_charge_without_a_stalled_stream_never_ends_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """A scope charge past the normal cap with only fast streams is admitted up to the burst cap."""
    replay = session_replay.SessionReplay(session_replay._ReceiptLedger())
    monkeypatch.setattr(replay, "connection_for", lambda key: object())
    fast = "fast-stream"

    def keeps_up(key: object) -> bool:
        return key == fast

    for _ in range(3):
        assert replay.reserve(fast, 10, keeps_up) is None
    monkeypatch.setattr(session_replay, "REPLAY_MAX_RECORDS", 2)
    scope = session_replay.ReplayScopeId.top("scope")
    assert replay.reserve(scope, 1, keeps_up) is None, "a scope charge ended the session's streams"
    assert replay.reserve("slow-join", 1, keeps_up) == "slow-join", "a slow join past the normal cap did not end itself"


@pytest.mark.asyncio
async def test_the_websocket_replay_client_answers_a_serve_keepalive_ping(tmp_path: Path) -> None:
    """Serve pings an idle websocket after 20 s; a slow run must read on past it."""
    server = _server(tmp_path, "websocket", 1)
    await server.start()
    client = await connect_replay(server, "websocket")
    try:
        await negotiate(client)
        assert server._websocket is not None and server._websocket.server is not None
        (connection,) = server._websocket.server.connections
        # the library keepalive writes this same frame once a connection is open ping_interval seconds
        pong = await connection.ping(b"keepalive")
        assert "result" in await client.request(2, "status", {})
        await await_or_fail(pong, what="the replay client answers the ping")
    finally:
        await client.close()
        await server.close()
