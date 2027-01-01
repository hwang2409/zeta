from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    ReplayClient,
    Transport,
    connect_peer,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.test_server_in_flight_replay import HOLD, GatedBackend
from tests.test_server_replay_table import _backend_factory
from tests.test_server_session_park import _until
from zeta.core.session import SessionManager
from zeta.protocol.types import TextContent
from zeta.server import connections as connection_module
from zeta.server.handlers import lifecycle
from zeta.server.protocol import EventDescriptor
from zeta.server.server import _Client


async def _close_server(server, clients) -> None:
    for client in clients:
        await client.close()
    await server.close()


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_ordinary_server_negotiates_multi_controller(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    first = await connect_replay(server, transport)
    second = await connect_replay(server, transport)
    try:
        hello = await negotiate(first, replay=False, extra=("multi_controller",))
        assert "multi_controller" in hello["result"]["capabilities"]["features"]

        admitted = await negotiate(second, replay=False, extra=("multi_controller",))
        assert "multi_controller" in admitted["result"]["capabilities"]["features"]
    finally:
        await first.close()
        await second.close()
        await server.close()


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("mix", ("sessionless", "owners", "participants"))
@pytest.mark.asyncio
async def test_controller_capacity_counts_connections_until_release(
    tmp_path: Path, transport: Transport, mix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    clients = []
    features = ("multi_controller", "shared_session_interaction")
    capacity = {"code": -32001, "message": "another client is already connected"}
    entered, release = asyncio.Event(), asyncio.Event()

    async def connect():
        client, peer = await connect_peer(server, transport)
        clients.append(client)
        return client, peer

    try:
        sid = None
        for index in range(16):
            client, peer = await connect()
            assert "result" in await negotiate(client, extra=features)
            if (mix == "owners" and index < 2) or (mix == "participants" and index == 0):
                created = await client.request(2, "new_session", {})
                sid = created["result"]["session"]["session_id"]
            elif mix == "participants" and index < 15:
                joined = await client.request(2, "session_interaction_join", {"session_id": sid})
                assert joined["result"]["interaction"]["session_id"] == sid
        if mix == "participants":
            original = server.connections.read_replay_history

            async def hold_history(connection, *args):
                if connection is peer:
                    entered.set()
                    await await_or_fail(release.wait(), what="hold controller in pending replay")
                return await original(connection, *args)

            # test-contract: seam count the last controller while its wire join is pending.
            monkeypatch.setattr(server.connections, "read_replay_history", hold_history)
            await client.send(2, "session_interaction_join", {"session_id": sid})
            await await_or_fail(entered.wait(), what="16th controller pending replay")
        extra, _ = await connect()
        assert (await negotiate(extra, extra=features)).get("error") == capacity, "17th controller admitted"
        if mix == "participants":
            release.set()
            assert "result" in await client.response(2)
            assert "result" in await client.request(3, "session_history_and_subscribe", {"session_id": sid})
            extra, _ = await connect()
            assert (await negotiate(extra, extra=features)).get("error") == capacity
        await client.close()
        await _until(lambda: not server.controllers.is_controller(peer), "controller slot released")
        replacement, _ = await connect()
        assert "result" in await negotiate(replacement, extra=features)
    finally:
        release.set()
        await _close_server(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_multi_controller_can_read_another_controllers_session(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    owner = await connect_replay(server, transport)
    reader = await connect_replay(server, transport)
    try:
        assert "result" in await negotiate(owner, replay=False, extra=("multi_controller",))
        assert "result" in await negotiate(
            reader, replay=False, extra=("multi_controller", "session_replay_seq")
        )
        created = await owner.request(2, "new_session", {})
        assert "result" in created, created
        session_id = created["result"]["session"]["session_id"]

        joined = await reader.request(3, "session_history_and_subscribe", {"session_id": session_id})
        assert "result" in joined, joined
        assert joined["result"]["messages"] is not None

        sent = await owner.request(4, "send", {"text": "visible to second controller"})
        assert sent.get("result", {}).get("accepted") is True, sent
        await owner.event("agent_end")
        assert (await reader.event("agent_end"))["session_id"] == session_id

        for request_id, method in ((5, "send"), (6, "steer")):
            refused = await reader.request(request_id, method, {"text": "not attached"})
            assert refused["error"]["code"] == -32003, refused
    finally:
        await _close_server(server, (owner, reader))


@pytest.mark.asyncio
async def test_session_mutations_by_id_see_another_controllers_resident_session(
    tmp_path: Path,
) -> None:
    server = replay_server(tmp_path, "unix", _backend_factory)
    await server.start()
    owner = await connect_replay(server, "unix")
    other = await connect_replay(server, "unix")
    try:
        for client in (owner, other):
            assert "result" in await negotiate(client, replay=False, extra=("multi_controller",))
        session_id = (await owner.request(2, "new_session", {}))["result"]["session"]["session_id"]
        assert "result" in await other.request(2, "new_session", {})

        deleted = await other.request(3, "delete_session", {"session_id": session_id})
        assert deleted.get("error", {}).get("code") == -32005, deleted
        assert deleted["error"]["data"]["code"] == "active_session"

        renamed = await other.request(4, "rename_session", {"session_id": session_id, "name": "renamed"})
        assert renamed["result"]["session"]["name"] == "renamed", renamed
        resident = server.controllers.resident(session_id)
        assert resident is not None and resident.runtime.metadata.name == "renamed"
    finally:
        await _close_server(server, (owner, other))


@pytest.mark.asyncio
async def test_rename_of_another_controllers_session_holds_its_own_lock_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, "unix", _backend_factory)
    await server.start()
    owner = await connect_replay(server, "unix")
    other = await connect_replay(server, "unix")
    try:
        for client in (owner, other):
            assert "result" in await negotiate(client, replay=False, extra=("multi_controller",))
        session_id = (await owner.request(2, "new_session", {}))["result"]["session"]["session_id"]
        assert "result" in await other.request(2, "new_session", {})
        lock = server.controllers.resident(session_id).runtime.opened.store.execution_lease._owned
        owner_refs = lock.refs
        write_refs: list[int] = []
        touch = SessionManager._touch

        def record_refs_during_write(metadata):
            if metadata.name == "renamed":
                write_refs.append(lock.refs)
            return touch(metadata)

        # test-contract: seam observe the lock reference count inside the rename write.
        monkeypatch.setattr(SessionManager, "_touch", staticmethod(record_refs_during_write))
        renamed = await other.request(4, "rename_session", {"session_id": session_id, "name": "renamed"})
        assert renamed["result"]["session"]["name"] == "renamed", renamed
        # the write holds its own reference, so the owner closing all of its
        # references mid-write cannot release the session lock under it
        assert write_refs == [owner_refs + 1], "rename wrote on the owner's references only"
        assert lock.refs == owner_refs
    finally:
        await _close_server(server, (owner, other))


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_unattached_multi_close_releases_mode_for_legacy(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    first = await connect_replay(server, transport)
    second = await connect_replay(server, transport)
    try:
        admitted = await negotiate(first, replay=False, extra=("multi_controller",))
        assert "result" in admitted
        refused = await negotiate(second, replay=False)
        assert refused["error"]["code"] == -32001
        await first.close()
        recovered_client = await connect_replay(server, transport)
        try:
            recovered = await negotiate(recovered_client, replay=False)
            assert "result" in recovered
        finally:
            await recovered_client.close()
    finally:
        await _close_server(server, (first, second))


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_unattached_multi_close_releases_mode_for_fresh_multi(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    first = await connect_replay(server, transport)
    second = await connect_replay(server, transport)
    try:
        admitted = await negotiate(first, replay=False, extra=("multi_controller",))
        assert "result" in admitted
        await first.close()
        recovered = await negotiate(second, replay=False, extra=("multi_controller",))
        assert "result" in recovered
    finally:
        await _close_server(server, (first, second))


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_simultaneous_first_legacy_and_multi_have_one_serial_admission(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    clients = [await connect_replay(server, transport) for _ in range(2)]
    admissions: list[tuple[str, str]] = []
    events: list[str] = []
    original = server.controllers.admit_hello

    def admit(connection, *, negotiated_multi):
        mode = "multi" if negotiated_multi else "legacy"
        admissions.append((mode, str(id(connection))) )
        events.append("admit")
        return original(
            connection,
            negotiated_multi=negotiated_multi,
        )

    monkeypatch.setattr(server.controllers, "admit_hello", admit)
    original_negotiate_role = server.connections.negotiate_role

    def negotiate_role(*args, **kwargs):
        events.append("physical")
        return original_negotiate_role(*args, **kwargs)

    monkeypatch.setattr(server.connections, "negotiate_role", negotiate_role)
    try:
        results = await asyncio.wait_for(
            asyncio.gather(
                negotiate(clients[0], replay=False),
                negotiate(clients[1], replay=False, extra=("multi_controller",)),
            ),
            10,
        )
        assert events[0] == "admit", (
            "first semantic admission must be the sole mode winner before physical hello response"
        )
        assert len(admissions) == 2
        assert {mode for mode, _ in admissions} == {"legacy", "multi"}
        assert sum("result" in result for result in results) == 1
        assert sum(result.get("error", {}).get("code") == -32001 for result in results) == 1
        winner = "legacy" if "result" in results[0] else "multi"
        assert server.controllers.controller_mode == winner
    finally:
        await _close_server(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_failed_mcp_bindings_abort_hello_admission(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    failed = await connect_replay(server, transport)
    legacy = await connect_replay(server, transport)
    try:
        result = await failed.request(
            1,
            "hello",
            {
                "protocol_version": "1.1",
                "features": ["multi_controller"],
                "mcp_bindings": {"invalid": True},
            },
        )
        assert result["error"]["code"] == -32602
        assert not server.controllers._controller_members
        admitted = await negotiate(legacy, replay=False)
        assert "result" in admitted
    finally:
        await _close_server(server, (failed, legacy))


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_post_claim_hello_failure_releases_semantic_claim(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    failed = await connect_replay(server, transport)
    legacy = await connect_replay(server, transport)
    control = server.controllers.attached().control
    original = control.controller_claimed

    async def fail_after_claim(*, reconnect, require_host_binding, deadline):
        result = await original(
            reconnect=reconnect,
            require_host_binding=require_host_binding,
            deadline=deadline,
        )
        assert result
        raise RuntimeError("ready gate failed")

    monkeypatch.setattr(control, "controller_claimed", fail_after_claim)
    try:
        result = await negotiate(failed, replay=False, extra=("multi_controller",))
        assert result["error"]["code"] == -32000
        assert not control._controller_attached
        assert not server.controllers._controller_members
        monkeypatch.setattr(control, "controller_claimed", original)
        admitted = await negotiate(legacy, replay=False)
        assert "result" in admitted
    finally:
        await _close_server(server, (failed, legacy))


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_multi_reconnect_requires_matching_session_id(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    first = await connect_replay(server, transport)
    await negotiate(first, replay=False, extra=("multi_controller",))
    created = await first.request(2, "new_session", {})
    session_id = created["result"]["session"]["session_id"]
    await first.close()
    wrong = await connect_replay(server, transport)
    right = await connect_replay(server, transport)
    try:
        refused = await wrong.request(
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["multi_controller"], "session_id": "wrong"},
        )
        # a wrong id reclaims nothing; grace no longer refuses the hello for capacity
        assert refused["error"]["code"] == -32003, refused
        admitted = await right.request(
            1,
            "hello",
            {
                "protocol_version": "1.1",
                "features": ["multi_controller"],
                "session_id": session_id,
            },
        )
        assert "result" in admitted
    finally:
        await _close_server(server, (wrong, right))


_CANCEL_ROWS = (
    "reconnect_mcp_bindings_before", "reconnect_mcp_bindings_after",
    "controller_claimed_before", "controller_claimed_after",
    "reattach_mcp_bindings_before", "reattach_mcp_bindings_after",
    "controller_ready_before", "controller_ready_after",
    "commit_hello_before", "commit_hello_after",
    "response_publication", "release_in_progress",
)


async def _bound_reconnect_params(server, transport: Transport) -> tuple[dict[str, Any], Any]:
    seed = await connect_replay(server, transport)
    hello = await negotiate(
        seed,
        replay=False,
        extra=("multi_controller", "approval_reconnect", "session_mcp_bindings"),
    )
    assert "result" in hello
    created = await seed.request(2, "new_session", {})
    session_id = created["result"]["session"]["session_id"]
    record = next(
        record
        for record in server.controllers._records.values()
        if record.runtime.state is not None and record.runtime.session_id == session_id
    )
    control = record.control
    control._mcp_binding_required = True
    control._mcp_binding_servers = frozenset()
    control._active_mcp_bindings = {}
    await seed.close()
    return {
        "protocol_version": "1.1",
        "features": [
            "multi_controller",
            "approval_reconnect",
            "session_mcp_bindings",
        ],
        "mcp_bindings": [],
        "session_id": session_id,
    }, control


def _gate_async(monkeypatch, owner, name: str, entered: asyncio.Event, release: asyncio.Event, *, after: bool) -> None:
    original = getattr(owner, name)

    async def gated(*args: Any, **kwargs: Any) -> Any:
        if not after:
            entered.set()
            await await_or_fail(release.wait(), what=f"release {name} before")
        result = await original(*args, **kwargs)
        if after:
            entered.set()
            await await_or_fail(release.wait(), what=f"release {name} after")
        return result

    monkeypatch.setattr(owner, name, gated)


def _capture_real_hello_handler(
    monkeypatch: pytest.MonkeyPatch,
    entered: asyncio.Event,
    release: asyncio.Event,
    row: str,
) -> dict[str, Any]:
    original = _Client._route_hello
    captured: dict[str, Any] = {}

    async def routed(client: _Client, params: dict[str, Any]) -> tuple[bool, object]:
        if "task" not in captured:
            captured["client"] = client
            captured["task"] = asyncio.current_task()
        result = await original(client, params)
        if row == "commit_hello_after" and client is captured["client"]:
            entered.set()
            await await_or_fail(release.wait(), what="release after hello commit")
        return result

    # test-contract: seam capture the real server handler without a product hook.
    monkeypatch.setattr(_Client, "_route_hello", routed)
    return captured


async def _assert_failed_socket_closed_without_success(client) -> None:
    await await_or_fail(client.reader.read(), what="cancelled hello socket closes")
    assert client.reader.at_eof(), "cancelled hello socket stayed open"
    frames = [*client.wire_received, *client.buffered]
    assert not any(frame.get("id") == 1 and "result" in frame for frame in frames), (
        "cancelled hello published a successful response"
    )


async def _assert_public_recovery(server, transport: Transport, params: dict[str, Any]) -> None:
    session_id = params.get("session_id")
    if isinstance(session_id, str):
        recovered = await connect_replay(server, transport)
        try:
            result = await recovered.request(
                1,
                "hello",
                {
                    "protocol_version": "1.1",
                    "features": ["multi_controller"],
                    "session_id": session_id,
                },
            )
            assert "result" in result, "exact-session multi reconnect did not recover"
        finally:
            await recovered.close()
        return

    fresh_multi = await connect_replay(server, transport)
    try:
        result = await negotiate(
            fresh_multi, replay=False, extra=("multi_controller",)
        )
        assert "result" in result, "cancelled hello left a semantic reservation"
    finally:
        await fresh_multi.close()
    legacy = await connect_replay(server, transport)
    try:
        result = await negotiate(legacy, replay=False)
        assert "result" in result, "fresh multi close did not release dormant mode"
    finally:
        await legacy.close()


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("row", _CANCEL_ROWS)
@pytest.mark.asyncio
async def test_cancelled_hello_transaction_public_recovery(
    tmp_path: Path, transport: Transport, row: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """externally cancel the real server handler at each hello transaction edge."""
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    params: dict[str, Any] = {
        "protocol_version": "1.1",
        "features": ["multi_controller"],
    }
    control = server.controllers.attached().control
    if row.startswith(("reconnect_mcp_bindings", "reattach_mcp_bindings")):
        params, control = await _bound_reconnect_params(server, transport)

    failed = await connect_replay(server, transport)
    entered = asyncio.Event()
    release = asyncio.Event()
    release_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    captured = _capture_real_hello_handler(monkeypatch, entered, release, row)

    if row.startswith("reconnect_mcp_bindings"):
        from zeta.server.handlers import lifecycle

        _gate_async(
            monkeypatch,
            lifecycle,
            "reconnect_mcp_bindings",
            entered,
            release,
            after=row.endswith("after"),
        )
    elif row.startswith("controller_claimed"):
        _gate_async(
            monkeypatch,
            control,
            "controller_claimed",
            entered,
            release,
            after=row.endswith("after"),
        )
    elif row.startswith("parking_claim"):
        _gate_async(
            monkeypatch,
            server.parking,
            "claim",
            entered,
            release,
            after=row.endswith("after"),
        )
    elif row.startswith("reattach_mcp_bindings"):
        _gate_async(
            monkeypatch,
            control,
            "reattach_mcp_bindings",
            entered,
            release,
            after=row.endswith("after"),
        )
    elif row.startswith("controller_ready"):
        _gate_async(
            monkeypatch,
            control,
            "controller_ready",
            entered,
            release,
            after=row.endswith("after"),
        )
    elif row == "commit_hello_before":
        _gate_async(
            monkeypatch,
            _Client,
            "_setup_controller_hello",
            entered,
            release,
            after=True,
        )
    elif row == "response_publication":
        original_write = _Client._write

        async def gated_write(client: _Client, *args: Any, **kwargs: Any) -> Any:
            if (
                client is captured.get("client")
                and client._request is not None
                and client._request[:2] == ("hello", 1)
            ):
                entered.set()
                await await_or_fail(release.wait(), what="release hello response write")
            return await original_write(client, *args, **kwargs)

        # test-contract: seam hold the real response writer at publication.
        monkeypatch.setattr(_Client, "_write", gated_write)
    elif row == "release_in_progress":
        _gate_async(
            monkeypatch,
            _Client,
            "_setup_controller_hello",
            entered,
            release,
            after=True,
        )
        original_release = control._controller_release

        def held_release(*args: Any, **kwargs: Any):
            operation = original_release(*args, **kwargs)

            async def finish() -> None:
                release_started.set()
                await await_or_fail(
                    release_cleanup.wait(), what="release held cleanup"
                )
                await await_or_fail(operation, what="real release operation")

            return finish()

        # test-contract: seam hold the real release cleanup after its state mutation.
        monkeypatch.setattr(control, "_controller_release", held_release)

    request = asyncio.create_task(failed.request(1, "hello", params))
    try:
        await await_or_fail(entered.wait(), what=f"{row} entered")
        handler = captured["task"]
        assert handler is not request, "test captured the client task, not the server handler"
        assert handler is captured["client"]._run_task
        handler.cancel()
        if row == "release_in_progress":
            await await_or_fail(
                release_started.wait(), what="real controller release started"
            )
            handler.cancel()
            release_cleanup.set()
        else:
            release.set()
        with contextlib.suppress(BaseException):
            await await_or_fail(request, what=f"{row} client request ends")
        await _assert_failed_socket_closed_without_success(failed)
        release_task = control._controller_release_task
        if release_task is not None:
            await await_or_fail(
                asyncio.shield(release_task), what=f"{row} release cleanup completes"
            )
        monkeypatch.undo()
        assert not server.controllers._controller_members
        await _assert_public_recovery(server, transport, params)
    finally:
        release.set()
        release_cleanup.set()
        if not request.done():
            request.cancel()
            with contextlib.suppress(BaseException):
                await await_or_fail(request, what="cancelled client request cleanup")
        with contextlib.suppress(BaseException):
            await failed.close()
        await server.close()


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_cancelled_old_cleanup_does_not_remove_concurrent_newer_multi_token(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    old = await connect_replay(server, transport)
    entered = asyncio.Event()
    release = asyncio.Event()
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    captured = _capture_real_hello_handler(monkeypatch, entered, release, "overlap")
    _gate_async(
        monkeypatch,
        _Client,
        "_setup_controller_hello",
        entered,
        release,
        after=True,
    )
    old_server_client = captured
    original_close = _Client.close

    async def held_close(client: _Client, *args: Any, **kwargs: Any) -> None:
        if client is old_server_client.get("client"):
            cleanup_started.set()
            await await_or_fail(cleanup_release.wait(), what="old cleanup release")
        await original_close(client, *args, **kwargs)

    monkeypatch.setattr(_Client, "close", held_close)
    old_request = asyncio.create_task(
        old.request(
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["multi_controller"]},
        )
    )
    newer = legacy = recovered = None
    try:
        await await_or_fail(entered.wait(), what="old hello reached post-setup gate")
        old_handler = captured["task"]
        assert old_handler is captured["client"]._run_task
        old_handler.cancel()
        await await_or_fail(cleanup_started.wait(), what="old release cleanup held")
        monkeypatch.undo()

        newer = await connect_replay(server, transport)
        admitted = await negotiate(newer, replay=False, extra=("multi_controller",))
        assert "result" in admitted, "newer multi token was not admitted during old cleanup"
        cleanup_release.set()
        with contextlib.suppress(BaseException):
            await await_or_fail(old_request, what="old cancelled request ends")
        await _assert_failed_socket_closed_without_success(old)
        usable = await newer.request(2, "status", {})
        assert "result" in usable, "old cleanup displaced the newer controller"
        legacy = await connect_replay(server, transport)
        refused = await negotiate(legacy, replay=False)
        assert refused["error"]["code"] == -32001, (
            "old cleanup cleared mode while the newer token still owned it"
        )
        await newer.close()
        recovered = await connect_replay(server, transport)
        admitted_legacy = await negotiate(recovered, replay=False)
        assert "result" in admitted_legacy
    finally:
        release.set()
        cleanup_release.set()
        if not old_request.done():
            old_request.cancel()
            with contextlib.suppress(BaseException):
                await await_or_fail(old_request, what="cancel old overlap request")
        await _close_server(
            server,
            tuple(client for client in (old, newer, legacy, recovered) if client is not None),
        )

@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_sixteen_multi_controllers_keep_distinct_session_ownership(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    clients = [await connect_replay(server, transport) for _ in range(16)]
    try:
        for client in clients:
            hello = await negotiate(client, replay=False, extra=("multi_controller",))
            assert "result" in hello
        session_ids = []
        for request_id, client in enumerate(clients, 2):
            created = await client.request(request_id, "new_session", {})
            session_ids.append(created["result"]["session"]["session_id"])
        assert len(set(session_ids)) == 16
        seventeenth = await await_or_fail(connect_replay(server, transport), what="seventeenth socket")
        clients.append(seventeenth)
        refused = await negotiate(seventeenth, replay=False, extra=("multi_controller",))
        assert refused.get("error") == {"code": -32001, "message": "another client is already connected"}
        assert await seventeenth.closed(42) == []
        for request_id, (client, session_id) in enumerate(zip(clients[:16], session_ids, strict=True), 10):
            status = await client.request(request_id, "status", {})
            assert status["result"]["session"]["session_id"] == session_id
    finally:
        await _close_server(server, clients)


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_same_session_refusal_is_structured_and_keeps_socket_open(
    tmp_path: Path, transport: Transport
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    owner = await connect_replay(server, transport)
    contender = await connect_replay(server, transport)
    try:
        await negotiate(owner, replay=False, extra=("multi_controller",))
        created = await owner.request(2, "new_session", {})
        session_id = created["result"]["session"]["session_id"]
        await negotiate(contender, replay=False, extra=("multi_controller", "ping"))
        refused = await contender.request(2, "resume", {"session_id": session_id})
        assert refused["error"] == {
            "code": -32014,
            "message": "session is controlled by another client",
            "data": {"code": "session_controlled", "session_id": session_id},
        }
        ping = await contender.request(3, "ping", {})
        assert "result" in ping, "session conflict closed the controller socket"
        replacement = await contender.request(4, "new_session", {})
        assert replacement["result"]["session"]["session_id"] != session_id
    finally:
        await _close_server(server, (owner, contender))

async def _make_persisted_target(server, transport: Transport) -> str:
    creator = await connect_replay(server, transport)
    await negotiate(creator, replay=False, extra=("multi_controller",))
    created = await creator.request(2, "new_session", {})
    session_id = created["result"]["session"]["session_id"]
    await creator.close()
    record = next(
        record
        for record in server.controllers._records.values()
        if record.runtime.state is not None and record.runtime.session_id == session_id
    )
    await await_or_fail(
        asyncio.shield(server.controllers.retire(record)),
        what="persist target before acquisition",
    )
    return session_id


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_failed_target_acquisition_keeps_old_session_and_releases_target(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.server.runtime import ServerRuntime

    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    owner = await connect_replay(server, transport)
    recovery = None
    try:
        await negotiate(owner, replay=False, extra=("multi_controller",))
        old = await owner.request(2, "new_session", {})
        old_id = old["result"]["session"]["session_id"]
        target_id = await _make_persisted_target(server, transport)
        original_resume = ServerRuntime.resume_session

        async def fail_target(runtime, session_id: str, *args: Any, **kwargs: Any):
            if session_id == target_id:
                raise RuntimeError("forced target setup failure")
            return await original_resume(runtime, session_id, *args, **kwargs)

        monkeypatch.setattr(ServerRuntime, "resume_session", fail_target)
        failed = await owner.request(3, "resume", {"session_id": target_id})
        assert failed["error"]["code"] == -32000
        still_old = await owner.request(4, "status", {})
        assert still_old["result"]["session"]["session_id"] == old_id
        monkeypatch.undo()

        recovery = await connect_replay(server, transport)
        await negotiate(recovery, replay=False, extra=("multi_controller",))
        resumed = await recovery.request(2, "resume", {"session_id": target_id})
        assert resumed["result"]["session"]["session_id"] == target_id
    finally:
        monkeypatch.undo()
        await _close_server(
            server,
            tuple(client for client in (owner, recovery) if client is not None),
        )


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_target_is_reserved_before_one_awaited_open(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.server.runtime import ServerRuntime

    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    first = await connect_replay(server, transport)
    second = await connect_replay(server, transport)
    entered = asyncio.Event()
    release = asyncio.Event()
    first_request = None
    try:
        await negotiate(first, replay=False, extra=("multi_controller",))
        await first.request(2, "new_session", {})
        target_id = await _make_persisted_target(server, transport)
        await negotiate(second, replay=False, extra=("multi_controller", "ping"))
        await second.request(2, "new_session", {})
        original_resume = ServerRuntime.resume_session
        opens = 0

        async def gated_resume(runtime, session_id: str, *args: Any, **kwargs: Any):
            nonlocal opens
            if session_id == target_id:
                opens += 1
                if opens == 1:
                    entered.set()
                    await await_or_fail(release.wait(), what="release target open")
            return await original_resume(runtime, session_id, *args, **kwargs)

        monkeypatch.setattr(ServerRuntime, "resume_session", gated_resume)
        first_request = asyncio.create_task(
            first.request(3, "resume", {"session_id": target_id})
        )
        await await_or_fail(entered.wait(), what="target open entered")
        refused = await second.request(3, "resume", {"session_id": target_id})
        assert opens == 1, "a conflicting controller opened the reserved target"
        assert refused["error"] == {
            "code": -32014,
            "message": "session is controlled by another client",
            "data": {"code": "session_controlled", "session_id": target_id},
        }
        ping = await second.request(4, "ping", {})
        assert "result" in ping
        release.set()
        acquired = await await_or_fail(first_request, what="first target acquisition")
        assert acquired["result"]["session"]["session_id"] == target_id
        assert opens == 1
    finally:
        release.set()
        if first_request is not None and not first_request.done():
            first_request.cancel()
            with contextlib.suppress(BaseException):
                await await_or_fail(first_request, what="cancel target acquisition")
        monkeypatch.undo()
        await _close_server(server, (first, second))


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("parked_count", (1, 3), ids=("isolation", "global_three"))
@pytest.mark.asyncio
async def test_multi_parking_is_connection_local(
    tmp_path: Path, transport: Transport, parked_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = TextContent("held")
    backend = GatedBackend([([text, HOLD], [text])] * (parked_count + 2))
    server = replay_server(tmp_path, transport, lambda *_: (backend, "offline"))
    await await_or_fail(server.start(), what="start parking server")
    clients = []
    peers = []
    closing, release = asyncio.Event(), asyncio.Event()
    try:
        for _ in range(3):
            client, peer = await await_or_fail(connect_peer(server, transport), what="parking connection")
            clients.append(client)
            peers.append(peer)
        a, b, observer = clients
        features = ("multi_controller", "session_park", "resume_attach", "approval_reconnect", "turn_reconnect")
        for client in (a, b):
            assert "result" in await negotiate(client, replay=False, extra=features)
            assert "result" in await client.request(2, "new_session", {})
        assert "result" in await negotiate(observer, observer=True, extra=features)
        parked = []
        for index, client in enumerate([a] * parked_count + [b]):
            offset = 10 + 4 * index
            status = await client.request(offset, "status", {})
            sid = status["result"]["session"]["session_id"]
            assert "result" in await client.request(offset + 1, "send", {"text": "hold"})
            await await_or_fail(backend.held[index].wait(), what="start parked turn")
            swapped = await client.request(offset + 2, "new_session", {})
            assert "result" in swapped, swapped
            event = await client.event("parked_session_changed", {"session_id": sid})
            assert event["data"]["session_id"] == sid
            parked.append(sid)

        statuses = [await client.request(40, "status", {}) for client in clients]
        for client, expected in zip(clients, (parked[:-1], parked[-1:], []), strict=True):
            events = [frame["params"]["session_id"] for frame in client.wire_received
                      if frame.get("params", {}).get("event") == "parked_session_changed"]
            assert events == expected
        for status, expected in zip(statuses[:2], (parked[:-1], parked[-1:]), strict=True):
            assert [row["session_id"] for row in status["result"]["parked_sessions"]] == expected
        if parked_count == 3:
            expected_error = {
                "code": -32004,
                "message": "too many parked sessions are running",
                "data": {"reason": "parked_limit", "parked": parked[:-1]},
            }
            # only a swap that parks counts: keep A's current session busy
            assert "result" in await a.request(39, "send", {"text": "hold"})
            await await_or_fail(backend.held[parked_count + 1].wait(), what="busy current turn")
            denied = await a.request(41, "new_session", {})
            assert denied.get("error") == expected_error, denied
            closing_record = server.parking.get(parked[0])
            assert closing_record is not None
            _gate_async(monkeypatch, closing_record.runtime, "close", closing, release, after=False)
            backend.gates[0].set()
            await await_or_fail(closing.wait(), what="parked turn enters close")
            status = await a.request(42, "status", {})
            assert [row["session_id"] for row in status["result"]["parked_sessions"]] == parked[1:-1]
            denied = await a.request(43, "new_session", {})
            assert denied.get("error") == expected_error, denied
            release.set()
            assert closing_record.close_task is not None
            await await_or_fail(closing_record.close_task, what="settle parked close")
            assert "result" in await a.request(44, "new_session", {})
            owner = peers[0]
            disconnected = asyncio.Event()
            unregister = server.connections.unregister

            def record_disconnect(connection):
                unregister(connection)
                if connection is owner:
                    disconnected.set()

            # test-contract: seam waits for A's physical loss before checking its parked charge.
            monkeypatch.setattr(server.connections, "unregister", record_disconnect)
            await await_or_fail(a.close(), what="disconnect parked owner")
            await await_or_fail(disconnected.wait(), what="retire parked owner's transport")
            for session_id in parked[1:-1]:
                record = server.parking.get(session_id)
                assert record is not None and record.parked_by is owner
            status = await b.request(45, "status", {})
            assert [row["session_id"] for row in status["result"]["parked_sessions"]] == parked[-1:]
    finally:
        release.set()
        backend.open_all()
        await await_or_fail(_close_server(server, clients), what="close parking server")


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize(
    "row",
    (
        "live_owner_refusal",
        "disconnected_exact_attach_reclaim",
        "disconnected_plain_resume",
        "parked_resume",
        "resident_setup_failure",
        "resident_setup_cancel",
        "unrelated_parked_hello",
    ),
)
@pytest.mark.asyncio
async def test_public_multi_controller_owner_state_table(
    tmp_path: Path,
    transport: Transport,
    row: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def backend_factory(_provider: str, model: str | None, _home: Path) -> tuple[FakeBackend, str]:
        return FakeBackend([ScriptedTurn([TextContent("ok")])]), model or "offline"

    server = replay_server(tmp_path, transport, backend_factory)
    await server.start()
    owner, _ = await connect_peer(server, transport)
    survivor, survivor_peer = await connect_peer(server, transport)
    newcomer = None
    features = ("multi_controller", "session_park", "resume_attach")
    try:
        assert "result" in await negotiate(owner, replay=False, extra=features)
        assert "result" in await negotiate(survivor, replay=False, extra=features)
        target = await owner.request(2, "new_session", {})
        target_id = target["result"]["session"]["session_id"]
        old = await survivor.request(2, "new_session", {})
        old_id = old["result"]["session"]["session_id"]
        if row == "live_owner_refusal":
            refused = await survivor.request(3, "resume", {"session_id": target_id})
            owner_status = await owner.request(3, "status", {})
            survivor_status = await survivor.request(4, "status", {})
            assert refused["error"] == {
                "code": -32014,
                "message": "session is controlled by another client",
                "data": {"code": "session_controlled", "session_id": target_id},
            }
            assert owner_status["result"]["session"]["session_id"] == target_id
            assert survivor_status["result"]["session"]["session_id"] == old_id
            return
        await owner.close()

        if row == "disconnected_plain_resume":
            # only the exact id with resume_attach (or an exact hello) reclaims a grace session
            newcomer = await connect_replay(server, transport)
            assert "result" in await negotiate(newcomer, replay=False, extra=("multi_controller",))
            plain = await newcomer.request(2, "resume", {"session_id": target_id})
            prefix = await survivor.request(3, "resume", {"session_id": target_id[:8]})
            for refused in (plain, prefix):
                assert refused.get("error", {}).get("code") == -32014, refused
            assert "result" in await survivor.request(4, "send", {"text": "still mine"})
            end = await await_or_fail(survivor.event("turn_end", {"session_id": old_id}), what="turn end")
            assert end["session_id"] == old_id
        elif row == "disconnected_exact_attach_reclaim":
            resumed = await survivor.request(3, "resume", {"session_id": target_id})
            status = await survivor.request(4, "status", {})
            assert "result" in resumed, resumed
            assert resumed["result"]["session"]["session_id"] == target_id
            assert status["result"]["session"]["session_id"] == target_id
            assert target_id != old_id
        else:
            record = next(
                record
                for record in server.controllers.records()
                if record.runtime.opened is not None
                and record.runtime.session_id == target_id
            )
            server.controllers.park(record)
            if row == "resident_setup_failure":
                async def fail_publish() -> None:
                    raise RuntimeError("injected grant publication failure")

                monkeypatch.setattr(
                    record.control, "publish_session_grant_reset", fail_publish
                )
                failed = await survivor.request(3, "resume", {"session_id": target_id})
                status = await survivor.request(4, "status", {})
                assert failed["error"]["code"] == -32000
                assert status["result"]["session"]["session_id"] == old_id
                monkeypatch.undo()
                retried = await survivor.request(5, "resume", {"session_id": target_id})
                assert retried["result"]["session"]["session_id"] == target_id
                return
            if row == "resident_setup_cancel":
                entered = asyncio.Event()
                release = asyncio.Event()
                original_publish = record.control.publish_session_grant_reset

                async def hold_publish() -> None:
                    entered.set()
                    await await_or_fail(release.wait(), what="release grant publication")
                    await original_publish()

                monkeypatch.setattr(
                    record.control, "publish_session_grant_reset", hold_publish
                )
                await survivor.send(3, "resume", {"session_id": target_id})
                await await_or_fail(entered.wait(), what="grant publication entered")
                handler = survivor_peer._run_task
                assert handler is not None
                settled = asyncio.Event()
                handler.add_done_callback(lambda _task: settled.set())
                handler.cancel()
                release.set()
                await await_or_fail(settled.wait(), what="cancelled resume handler")
                await survivor.close()
                newcomer = await connect_replay(server, transport)
                recovered = await newcomer.request(
                    1,
                    "hello",
                    {
                        "protocol_version": "1.1",
                        "features": list(features),
                        "session_id": old_id,
                    },
                )
                assert "result" in recovered, recovered
                status = await newcomer.request(2, "status", {})
                assert status["result"]["session"]["session_id"] == old_id
                monkeypatch.undo()
                retried = await newcomer.request(
                    3, "resume", {"session_id": target_id}
                )
                assert retried["result"]["session"]["session_id"] == target_id
                return
            if row == "parked_resume":
                resumed = await survivor.request(3, "resume", {"session_id": target_id})
                status = await survivor.request(4, "status", {})
                assert resumed["result"]["session"]["session_id"] == target_id
                assert status["result"]["session"]["session_id"] == target_id
                assert target_id != old_id
                return
            newcomer = await connect_replay(server, transport)
            hello = await negotiate(newcomer, replay=False, extra=("multi_controller",))
            assert "result" in hello
            status = await survivor.request(3, "status", {})
            assert status["result"]["parked_sessions"] == []
            assert not record.closing
    finally:
        await _close_server(
            server,
            tuple(client for client in (owner, survivor, newcomer) if client is not None),
        )


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_multi_resident_limit_includes_setup_and_closing(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("zeta.server.session_controllers.MAX_RESIDENT_RECORDS", 8)
    text = TextContent("held")
    backend = GatedBackend([([text, HOLD], [text])] * 3)
    server = replay_server(tmp_path, transport, lambda *_: (backend, "offline"))
    await await_or_fail(server.start(), what="start resident server")
    clients: list[ReplayClient] = []
    setup_started, setup_gate, closing, close_gate = (asyncio.Event() for _ in range(4))
    try:
        peers = []
        for _ in range(3):
            client, peer = await await_or_fail(connect_peer(server, transport), what="resident socket")
            clients.append(client)
            peers.append(peer)
        a, b, c = clients
        features = ("multi_controller", "session_park", "resume_attach", "approval_reconnect", "turn_reconnect")
        for client in clients:
            assert "result" in await negotiate(client, replay=False, extra=features)
            assert "result" in await client.request(2, "new_session", {})
        for index, held in enumerate(backend.held):
            assert "result" in await a.request(3 + index * 2, "send", {"text": "hold"})
            await await_or_fail(held.wait(), what="start resident turn")
            assert "result" in await a.request(4 + index * 2, "new_session", {})
        # Count the initial placeholder, three attached records and three parked ones.
        b_record = server.controllers.controller_for(peers[1])
        assert b_record is not None
        _gate_async(monkeypatch, b_record.runtime, "close", closing, close_gate, after=False)
        sibling = b_record.runtime.sibling

        def held_sibling():
            incoming = sibling()
            _gate_async(monkeypatch, incoming, "create_session", setup_started, setup_gate, after=False)
            return incoming

        monkeypatch.setattr(b_record.runtime, "sibling", held_sibling)
        await b.send(10, "new_session", {})
        await await_or_fail(setup_started.wait(), what="eighth record in setup")
        expected = {"code": -32004, "message": "too many resident sessions", "data": {"reason": "resident_limit"}}
        refused = await c.request(10, "new_session", {})
        assert refused.get("error") == expected, refused
        setup_gate.set()
        assert "result" in await b.response(10)
        await await_or_fail(closing.wait(), what="eighth record closing")
        refused = await c.request(11, "new_session", {})
        assert refused.get("error") == expected, refused
        close_gate.set()
        assert b_record.close_task is not None
        await await_or_fail(b_record.close_task, what="settle eighth record")
        assert "result" in await c.request(12, "new_session", {})
    finally:
        setup_gate.set()
        close_gate.set()
        backend.open_all()
        await await_or_fail(_close_server(server, clients), what="close resident server")


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_multi_observer_limit_counts_pending_join_in_its_session(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await await_or_fail(server.start(), what="start observer server")
    clients: list[ReplayClient] = []
    entered, release = asyncio.Event(), asyncio.Event()
    try:
        peers = []
        for _ in range(12):
            client, peer = await await_or_fail(connect_peer(server, transport), what="observer socket")
            clients.append(client)
            peers.append(peer)
        ids = []
        for client in clients[:2]:
            assert "result" in await negotiate(client, extra=("multi_controller",))
            created = await client.request(2, "new_session", {})
            ids.append(created["result"]["session"]["session_id"])
        a, b = ({"session_id": session_id} for session_id in ids)
        method = "session_history_and_subscribe"
        assert "result" in await clients[0].request(3, method, a)
        observers = clients[2:]
        for observer in observers:
            assert "result" in await negotiate(observer, observer=True)
        for observer in observers[:7]:
            assert "result" in await observer.request(2, method, a)
        pending, refused, other = observers[7:]
        pending_server = peers[clients.index(pending)]
        baseline = lifecycle.live_status_baseline

        async def hold_pending(client, controller):
            if client is pending_server:
                entered.set()
                await await_or_fail(release.wait(), what="release pending observer join")
            return await baseline(client, controller)

        # test-contract: seam holds the eighth join after reservation, before history or status returns.
        monkeypatch.setattr(lifecycle, "live_status_baseline", hold_pending)
        await pending.send(2, method, a)
        await await_or_fail(entered.wait(), what="eighth observer pending")
        denied = await refused.request(2, method, a)
        assert denied.get("error") == {"code": -32001, "message": "observer limit reached"}, denied
        assert "result" in await other.request(2, method, b)
        release.set()
        assert "result" in await pending.response(2)
        assert "result" in await clients[1].request(4, method, a), "ordinary controller replay was charged to observers"
        participant, _ = await connect_peer(server, transport)
        clients.append(participant)
        assert "result" in await negotiate(participant, extra=("multi_controller", "shared_session_interaction"))
        assert "result" in await participant.request(2, "session_interaction_join", a)
        denied = await refused.request(3, method, a)
        assert denied.get("error") == {"code": -32001, "message": "observer limit reached"}, denied
        assert "result" in await pending.request(3, method, b)
        assert "result" in await refused.request(4, method, a)
        assert (await pending.request(4, method, a)).get("error") == {
            "code": -32001, "message": "observer limit reached",
        }
    finally:
        release.set()
        await await_or_fail(_close_server(server, clients), what="close observer server")


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_physical_limit_includes_unclaimed_sockets(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await await_or_fail(server.start(), what="start physical capacity server")
    clients: list[ReplayClient] = []
    admitted = asyncio.Event()
    register = server.connections.register

    def signal_registration(connection):
        register(connection)
        admitted.set()

    # test-contract: seam waits for registration without sending a hello.
    monkeypatch.setattr(server.connections, "register", signal_registration)
    try:
        for _ in range(32):
            admitted.clear()
            clients.append(await await_or_fail(connect_replay(server, transport), what="unclaimed socket"))
            await await_or_fail(admitted.wait(), what="register unclaimed socket")
        extra = await await_or_fail(connect_replay(server, transport), what="33rd socket")
        clients.append(extra)
        with contextlib.suppress(ConnectionError):
            await extra.send(1, "hello", {"protocol_version": "1.1"})
        assert await extra._read_or_eof(what="33rd socket gets a typed refusal") == {
            "jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "connection limit reached"},
        }
        assert await extra._read_or_eof(what="33rd socket closes after its refusal") is None
        assert "result" in await negotiate(clients[0], replay=False)
    finally:
        await await_or_fail(_close_server(server, clients), what="close physical capacity server")


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.asyncio
async def test_multi_overflow_settles_only_its_connection(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = replay_server(tmp_path, transport, _backend_factory)
    await await_or_fail(server.start(), what="start overflow server")
    clients: list[ReplayClient] = []
    entered, settling, settle, released = (asyncio.Event() for _ in range(4))
    try:
        peers = []
        for _ in range(4):
            client, peer = await await_or_fail(connect_peer(server, transport), what="overflow socket")
            clients.append(client)
            peers.append(peer)
        for client in clients:
            assert "result" in await negotiate(client, replay=False, extra=("multi_controller",))
        a, b = clients[:2]
        a_id = (await a.request(2, "new_session", {}))["result"]["session"]["session_id"]
        b_id = (await b.request(2, "new_session", {}))["result"]["session"]["session_id"]
        owner = peers[0]
        dispatch = owner._dispatch
        release = server.controllers.release_connection

        async def held_dispatch(*args, **kwargs):
            try:
                entered.set()
                await await_or_fail(settle.wait(), what="overflow request body")
            finally:
                settling.set()
                await await_or_fail(settle.wait(), what="settle overflow request")
            return await dispatch(*args, **kwargs)

        def record_release(connection, *args):
            release(connection, *args)
            if connection is owner:
                released.set()

        # test-contract: seam holds the request finalizer after overflow stops its transport.
        monkeypatch.setattr(owner, "_dispatch", held_dispatch)
        monkeypatch.setattr(server.controllers, "release_connection", record_release)
        await a.send(3, "status", {})
        await await_or_fail(entered.wait(), what="overflow request started")
        # one loop turn past even the burst bound of a writer that keeps up
        for _ in range(connection_module.OUTPUT_BURST_FRAMES + 1):
            server.connections.publish_session(owner, EventDescriptor.ASSISTANT_DELTA, a_id, delta="queued")
        overflow = await a._read_wire(what="controller overflow error")
        assert overflow.get("error", {}).get("code") == -32011, overflow
        # Close the peer after reading the overflow frame, including the WebSocket close handshake.
        await await_or_fail(a.close(), what="acknowledge overflow close")
        await await_or_fail(settling.wait(), what="overflow request finalizer")
        extra = await await_or_fail(connect_replay(server, transport), what="overflow contender")
        clients.append(extra)
        assert "result" in await negotiate(extra, replay=False, extra=("multi_controller",))
        assert (await b.request(3, "status", {}))["result"]["session"]["session_id"] == b_id
        settle.set()
        await await_or_fail(released.wait(), what="release settled overflow controller")
        next_client = await await_or_fail(connect_replay(server, transport), what="replacement controller")
        clients.append(next_client)
        assert "result" in await negotiate(next_client, replay=False, extra=("multi_controller",))
    finally:
        settle.set()
        await await_or_fail(_close_server(server, clients), what="close overflow server")


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("row", ("two-turns", "idle-and-turn", "eof-without-reconnect"))
@pytest.mark.asyncio
async def test_multi_reconnect_grace_is_independent(
    tmp_path: Path, transport: Transport, row: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_has_turn = row != "idle-and-turn"
    eof_only = row == "eof-without-reconnect"
    text = TextContent("held")
    backend = GatedBackend([([text, HOLD], [text])] * (1 + a_has_turn))
    server = replay_server(tmp_path, transport, lambda *_: (backend, "offline"))
    await await_or_fail(server.start(), what="start reconnect server")
    clients: list[ReplayClient] = []
    features = ("multi_controller", "approval_reconnect", "turn_reconnect")
    expire_b = asyncio.Event()

    peers: list[Any] = []

    async def connect() -> ReplayClient:
        client, peer = await await_or_fail(connect_peer(server, transport), what="grace socket")
        clients.append(client)
        peers.append(peer)
        return client

    async def reclaim(session_id: str) -> tuple[ReplayClient, dict[str, Any]]:
        client = await connect()
        result = await client.request(1, "hello", {
            "protocol_version": "1.1", "features": list(features), "session_id": session_id,
        })
        assert "result" in result, f"exact reconnect for {session_id} was refused: {result}"
        status = await client.request(2, "status", {})
        assert status["result"]["session"]["session_id"] == session_id
        return client, status["result"]

    try:
        a, b = await connect(), await connect()
        session_ids = []
        for client in (a, b):
            extra = ("multi_controller",) if eof_only and client is a else features
            assert "result" in await negotiate(client, replay=False, extra=extra)
            created = await client.request(2, "new_session", {})
            session_ids.append(created["result"]["session"]["session_id"])
        a_id, b_id = session_ids
        a_peer, b_peer = peers
        disconnected = {peer: asyncio.Event() for peer in (a_peer, b_peer)}
        unregister = server.connections.unregister

        def record_disconnect(connection):
            unregister(connection)
            if connection in disconnected:
                disconnected[connection].set()

        b_record = server.controllers.resident(b_id)
        assert b_record is not None

        async def b_deadline() -> None:
            await await_or_fail(expire_b.wait(), what="B grace deadline")

        # test-contract: seam observe completed disconnects and trigger the real B expiry on demand.
        monkeypatch.setattr(server.connections, "unregister", record_disconnect)
        # test-contract: seam use an event in place of the wall-clock deadline.
        monkeypatch.setattr(b_record.control, "_grace_deadline", b_deadline)
        for client, held in zip((a, b) if a_has_turn else (b,), backend.held, strict=True):
            assert "result" in await client.request(3, "send", {"text": "hold"})
            await await_or_fail(held.wait(), what="start turn before disconnect")
        await await_or_fail(a.close(), what="disconnect A by peer EOF")
        await await_or_fail(disconnected[a_peer].wait(), what="settle A disconnect")
        if eof_only:
            _, status = await reclaim(a_id)
            assert status["state"] == "idle", "peer EOF left A's non-reconnect turn running"
            return
        # Use the server-initiated transport loss path for B; it starts release
        # with the binding still present even on the slice base.
        b_peer.stop_transport()
        await await_or_fail(disconnected[b_peer].wait(), what="settle B disconnect")
        if not a_has_turn:
            # B expires while no member is connected. A has only its idle admission grace.
            grace = b_record.control._grace_task
            assert grace is not None
            expire_b.set()
            await await_or_fail(asyncio.shield(grace), what="settle B's grace")
            unrelated = await connect()
            assert "result" in await negotiate(unrelated, replay=False, extra=features)
            refused = await unrelated.request(2, "resume", {"session_id": a_id})
            assert refused.get("error", {}).get("code") == -32014, "B's expiry lost A's idle grace"
        a, status = await reclaim(a_id)
        assert status["state"] == ("running" if a_has_turn else "idle")
        a_peer = peers[clients.index(a)]
        disconnected[a_peer] = asyncio.Event()
        await await_or_fail(a.close(), what="disconnect reclaimed A")
        await await_or_fail(disconnected[a_peer].wait(), what="settle reclaimed A disconnect")
        if a_has_turn:
            # With no live members, B must still have its own admission grace.
            _, status = await reclaim(b_id)
            assert status["state"] == "running"
        else:
            expired = await connect()
            refused = await expired.request(1, "hello", {
                "protocol_version": "1.1", "features": list(features), "session_id": b_id,
            })
            assert refused.get("error", {}).get("code") == -32003, refused
    finally:
        expire_b.set()
        backend.open_all()
        await await_or_fail(_close_server(server, clients), what="close reconnect server")
