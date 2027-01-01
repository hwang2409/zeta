"""A parallel agent fan-out must not evict fast replay subscribers.

Every test runs a real ``zeta serve`` over a unix socket and a websocket. One
model response starts many background children at once; their events reach the
owner and the observers faster than one loop turn can write them.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    ReplayClient,
    Transport,
    connect_replay,
    negotiate,
)
from tests.support.sockets import short_socket_path
from zeta.protocol.types import TextContent, ToolCall
from zeta.server import ZetaServer, session_replay
from zeta.server.server import _Client

pytest_plugins = ("tests.support.socket_fixtures",)

TRANSPORTS: tuple[Transport, ...] = ("unix", "websocket")
FEATURES = ("session_replay_seq", "child_runs", "child_run_events", "child_recovery")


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


@contextlib.asynccontextmanager
async def _held_observer_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[Any, str]]:
    """A serve whose observer has one child frame write pending; yields its connections and stream."""
    server = _server(tmp_path, "unix", 1)
    await server.start()
    clients: list[ReplayClient] = []
    held: list[_Client] = []
    parked = asyncio.Event()
    release = asyncio.Event()
    original_write = _Client._write_physical

    async def hold_one_write(owner: _Client, payload: bytes) -> bool:
        if owner.role == "observer" and not held and b"agent-" in payload:
            held.append(owner)
            parked.set()
            await await_or_fail(release.wait(), what="release the held write", timeout=60)
        return await original_write(owner, payload)

    try:
        owner = await connect_replay(server, "unix")
        clients.append(owner)
        await negotiate(owner, extra=FEATURES, protocol_version="1.2")
        created = await owner.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        assert "error" not in await owner.request(3, "session_history_and_subscribe", {"session_id": session_id})
        clients.append(await _joined(server, "unix", session_id, observer=True))
        # test-contract: seam the observer's first child frame write stays pending until released
        monkeypatch.setattr(_Client, "_write_physical", hold_one_write)
        await owner.send(4, "send", {"text": "delegate"})
        await await_or_fail(parked.wait(), what="an observer write is pending", timeout=60)
        yield server.connections, server.connections.replay._subscriptions[held[0]].stream_id
    finally:
        release.set()
        for client in clients:
            await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_a_busy_loop_is_not_a_stopped_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loop time spent busy (a fan-out turn, a loaded host) never makes a pending write a
    stopped reader; a write that then drains nothing while the loop polls still is one."""
    async with _held_observer_write(tmp_path, monkeypatch) as (connections, stream):
        stall = session_replay.output.WRITER_STALL_SECONDS
        assert connections._stream_keeps_up(stream), "a fresh pending write was judged stalled"
        time.sleep(stall * 1.5)  # noqa: ASYNC251 - one long synchronous loop step: the peer could read, the loop cannot
        assert connections._stream_keeps_up(stream), "loop time spent busy made a pending write a stopped reader"
        await asyncio.sleep(stall * 2)
        assert not connections._stream_keeps_up(stream), "a write that drains nothing was not judged stalled"


@pytest.mark.asyncio
async def test_a_draining_write_keeps_up_until_it_stops_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pending write whose transport buffer shrinks each check keeps up however long it
    stays pending; once the buffer stops shrinking it is a stopped reader."""
    buffered = itertools.count(10**6, -10)
    # test-contract: seam the transport buffer drains a little between every two checks
    monkeypatch.setattr(session_replay.output, "_write_buffer_size", lambda writer: next(buffered))
    monkeypatch.setattr(session_replay.output, "WRITER_STALL_SECONDS", 0.2)
    async with _held_observer_write(tmp_path, monkeypatch) as (connections, stream):
        await asyncio.sleep(0.2 * 3)  # the loop polls: the check ran at least twice
        assert connections._stream_keeps_up(stream), "a write that drains every interval was judged stalled"
        # test-contract: seam the transport buffer stops draining
        monkeypatch.setattr(session_replay.output, "_write_buffer_size", lambda writer: 10**7)
        await asyncio.sleep(0.2 * 3)
        assert not connections._stream_keeps_up(stream), "a write whose buffer stopped shrinking was not judged stalled"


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
