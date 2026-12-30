"""Same-connection control lane (ZETA-92).

`abort`, `approve`, `deny`, and `ping` run while an ordinary request on the
same serve socket is still in flight; ordinary requests keep wire order. Each
test drives a real serve server over a real socket. The slow ordinary request
is a gated handler; it ends on its own after 10 s so a server without the
control lane reaches the behavior assertion instead of hanging.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    Transport,
    connect_replay,
    negotiate,
    replay_server,
)
from zeta.protocol.types import ToolCall
from zeta.server.handlers import registry
from zeta.server.protocol import MethodDescriptor

TRANSPORTS = pytest.mark.parametrize("transport", ("unix", "websocket"))


class _Slow:
    """A gated ordinary handler that records when it starts and ends."""

    def __init__(self, descriptor: MethodDescriptor, monkeypatch: pytest.MonkeyPatch, order: list[str]) -> None:
        self.started, self.gate, self.finished, self.cancelled = (asyncio.Event() for _ in range(4))

        async def handler(client: object, request_id: object, params: object, controller: object) -> object:
            order.append(descriptor.wire)
            self.started.set()
            try:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.gate.wait(), 10)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            self.finished.set()
            return {"ok": True}

        monkeypatch.setitem(registry.HANDLERS, descriptor, handler)


def _record(descriptor: MethodDescriptor, monkeypatch: pytest.MonkeyPatch, order: list[str]) -> asyncio.Event:
    """Record each call, run the real handler (and its real owner), and set the
    returned event once it ended."""
    real = registry.HANDLERS[descriptor]
    ran = asyncio.Event()

    async def handler(client: object, request_id: object, params: dict[str, object], controller: object) -> object:
        order.append(f"{descriptor.wire}:{params['name']}" if "name" in params else descriptor.wire)
        try:
            return await real(client, request_id, params, controller)
        finally:
            ran.set()

    monkeypatch.setitem(registry.HANDLERS, descriptor, handler)
    return ran


async def _first(*events: asyncio.Event) -> None:
    """Return once one event is set, or after 30 s; the caller asserts which."""
    waits = [asyncio.ensure_future(asyncio.wait_for(event.wait(), 30)) for event in events]
    try:
        await asyncio.wait(waits, timeout=30, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for wait in waits:
            wait.cancel()


def _handlers_left() -> list[asyncio.Task[object]]:
    return [
        task for task in asyncio.all_tasks()
        if not task.done() and getattr(task.get_coro(), "__qualname__", "") == "_Client._handle"
    ]


@pytest.mark.asyncio
@TRANSPORTS
async def test_abort_and_ping_bypass_a_slow_request_and_mutations_keep_wire_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: Transport,
) -> None:
    server = replay_server(tmp_path, transport, lambda provider, model, home: (FakeBackend([]), model or "offline"))
    order: list[str] = []
    client = await connect_replay(server, transport)
    try:
        await negotiate(client, extra=("ping",))
        created = await client.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        slow = _Slow(MethodDescriptor.STATUS, monkeypatch, order)
        for descriptor in (MethodDescriptor.RENAME_SESSION, MethodDescriptor.ABORT, MethodDescriptor.PING):
            ran = _record(descriptor, monkeypatch, order)

        await client.send(3, "status", {})
        await await_or_fail(slow.started.wait(), what="the slow status started")
        await client.send(4, "rename_session", {"session_id": session_id, "name": "one"})
        await client.send(5, "abort", {})
        await client.send(6, "rename_session", {"session_id": session_id, "name": "two"})
        await client.send(7, "ping", {})
        await _first(ran, slow.finished)  # ran: the ping, the last control request
        assert not slow.finished.is_set(), "abort and ping ran only after the slow request ended"
        aborted, pong = await client.response(5), await client.response(7)
        assert aborted["result"] == {"aborted": False}, aborted
        assert pong["result"] == {"pong": True}, pong
        assert order == ["status", "abort", "ping"], "an ordinary request ran beside the slow one"

        slow.gate.set()
        for request_id in (3, 4, 6):
            assert "result" in await client.response(request_id)
        assert order[3:] == ["rename_session:one", "rename_session:two"]
        ordinary = [frame["id"] for frame in client.wire_received if frame.get("id") in {3, 4, 6}]
        assert ordinary == [3, 4, 6], "ordinary responses left wire order"
    finally:
        monkeypatch.undo()
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_an_ordinary_request_waits_for_an_earlier_control_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wire `status(slow), abort(gated), rename_session`: the rename starts only
    after the abort ended, also once the slow status is done. A ping sent later
    still runs on the control lane meanwhile."""
    server = replay_server(tmp_path, "unix", lambda provider, model, home: (FakeBackend([]), model or "offline"))
    order: list[str] = []
    client = await connect_replay(server, "unix")
    try:
        await negotiate(client, extra=("ping",))
        created = await client.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        slow = _Slow(MethodDescriptor.STATUS, monkeypatch, order)
        abort = _Slow(MethodDescriptor.ABORT, monkeypatch, order)
        _record(MethodDescriptor.RENAME_SESSION, monkeypatch, order)

        await client.send(3, "status", {})
        await await_or_fail(slow.started.wait(), what="the slow status started")
        await client.send(4, "abort", {})
        await client.send(5, "rename_session", {"session_id": session_id, "name": "x"})
        await await_or_fail(abort.started.wait(), what="the abort started on the control lane")
        slow.gate.set()
        assert "result" in await client.response(3)
        await client.send(6, "ping", {})
        assert (await client.response(6))["result"] == {"pong": True}
        assert order == ["status", "abort"], "an ordinary request overtook an earlier control request"

        abort.gate.set()
        assert "result" in await client.response(4)
        assert "result" in await client.response(5)
        assert order == ["status", "abort", "rename_session:x"]
    finally:
        monkeypatch.undo()
        await client.close()
        await server.close()


@pytest.mark.asyncio
@TRANSPORTS
async def test_deny_settles_an_approval_while_a_request_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: Transport,
) -> None:
    call = ToolCall("read-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn()])
    server = replay_server(tmp_path, transport, lambda provider, model, home: (backend, model or "offline"))
    client = await connect_replay(server, transport)
    try:
        await negotiate(client, extra=("ping",))
        await client.request(2, "new_session", {"provider": "codex"})
        await client.request(3, "send", {"text": "read it"})
        await client.event("approval_request")
        slow = _Slow(MethodDescriptor.STATUS, monkeypatch, [])
        ran = _record(MethodDescriptor.DENY, monkeypatch, [])

        await client.send(4, "status", {})
        await await_or_fail(slow.started.wait(), what="the slow status started")
        await client.send(5, "deny", {"request_id": "read-1"})
        await _first(ran, slow.finished)
        assert not slow.finished.is_set(), "deny ran only after the slow request ended"
        denied = await client.response(5)
        assert "result" in denied, denied
        ended = await client.event("tool_end")
        assert "denied" in ended["tool_result"]["content"], ended

        slow.gate.set()
        assert "result" in await client.response(4)
    finally:
        monkeypatch.undo()
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_disconnect_and_shutdown_leave_no_request_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EOF awaits an in-flight control request (its effect is kept) and the
    slow request; a server close cancels both. No handler task outlives either."""
    server = replay_server(tmp_path, "unix", lambda provider, model, home: (FakeBackend([]), model or "offline"))
    try:
        for close_server in (False, True):
            slow = _Slow(MethodDescriptor.STATUS, monkeypatch, [])
            control = _Slow(MethodDescriptor.PING, monkeypatch, [])
            client = await connect_replay(server, "unix")
            await negotiate(client, extra=("ping",))
            await client.send(2, "status", {})
            await await_or_fail(slow.started.wait(), what="the slow status started")
            await client.send(3, "ping", {})
            await _first(control.started, slow.finished)
            assert control.started.is_set(), "the control ping did not start while the slow request ran"
            if close_server:
                await await_or_fail(server.close(), what="server close")
                assert slow.cancelled.is_set() and control.cancelled.is_set(), "shutdown left a request running"
            else:
                holder = server.connections.legacy_controller_holder
                lost = asyncio.Event()

                def mark_lost(connection: object, real=server.connections.mark_lost, lost=lost) -> object:
                    lost.set()
                    return real(connection)

                monkeypatch.setattr(server.connections, "mark_lost", mark_lost)
                client.writer.write_eof()
                await await_or_fail(lost.wait(), what="the server read the EOF")
                assert holder.lost.is_set(), "the connection was not marked lost while its control request ran"
                slow.gate.set()
                await await_or_fail(slow.finished.wait(), what="the slow status ended")
                # loop turns, not wall clock: a loss handler that holds only the slow
                # request ends and cancels the ping within a few turns (no I/O)
                for _ in range(50):
                    await asyncio.sleep(0)
                assert not control.cancelled.is_set(), "the lost connection cancelled its control ping"
                assert not holder.released.is_set(), "the slot was released while the control ping ran"
                assert not control.finished.is_set(), "the control ping ended before its gate opened"
                control.gate.set()
                await await_or_fail(control.finished.wait(), what="the lost connection's ping ended")
                await await_or_fail(holder.released.wait(), what="the lost connection released the slot")
            await client.close()
            assert _handlers_left() == [], "a request task outlived its connection"
    finally:
        monkeypatch.undo()
        await server.close()
