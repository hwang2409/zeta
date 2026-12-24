"""Physical serve routes share one exact resident session."""

import asyncio
import base64
from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_peer, negotiate, replay_server
from tests.test_server_approval_reservation import (
    _start_event,
    _StoreGate,
    _wait_thread_gate,
)
from tests.test_server_delivery_session_guard import PNG
from tests.test_server_in_flight_replay import HOLD, GatedBackend
from zeta.accounts.session import SessionAccountContext
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.server.protocol import ErrorDescriptor, EventDescriptor, ProtocolError
from zeta.server.session_replay import ReplayScopeId
from zeta.server.session_replay.rows import OldRow
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, advance

pytest_plugins = ("tests.support.socket_fixtures",)

FEATURE = "shared_session_interaction"
FEATURES = ("multi_controller", FEATURE, "abort_scope", "served_turn_end", "content_read")
JOIN = "session_interaction_join"


@asynccontextmanager
async def shared(home, *, transport="unix", backend=None, owner_extra=("approval_reconnect",), session_params=None):
    server = replay_server(home, transport, lambda *args: (backend or FakeBackend([]), "offline"))
    clients = []

    async def connect(**kwargs):
        client, peer = await connect_peer(server, transport)
        clients.append(client)
        reply = await negotiate(client, **kwargs)
        return client, peer, reply["result"]

    try:
        await server.start()
        owner, owner_peer, _ = await connect(extra=(*FEATURES, *owner_extra))
        created = await owner.request(2, "new_session", session_params or {})
        sid = created["result"]["session"]["session_id"]
        participant, peer, _ = await connect(extra=FEATURES)
        yield server, owner, owner_peer, participant, peer, sid, connect
    finally:
        for client in reversed(clients):
            await client.close()
        await server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
async def test_participant_changes_only_approval_mode_and_explicit_deny_wins(tmp_path, transport):
    (tmp_path / "settings.toml").write_text('[approval]\ndeny = ["write"]\n')
    destination = tmp_path / "denied.txt"
    call = ToolCall("denied-write", "write", {"path": str(destination), "content": "no"})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])])
    async with shared(tmp_path, transport=transport, backend=backend) as (_, owner, _, client, _, sid, connect):
        target = {"session_id": sid}
        initial = (await owner.request(3, "session_settings", target))["result"]
        allow = {**target, "approval_mode": "allow"}
        assert (await client.request(2, "set_settings", allow))["error"]["code"] == -32003
        assert "result" in await client.request(3, JOIN, target)
        other, _, _ = await connect(extra=FEATURES)
        assert "result" in await other.request(2, JOIN, target)

        changed = await client.request(4, "set_settings", allow)
        expected = {"model": initial["model"], "approval_mode": "allow"}
        assert changed.get("result") == expected, "joined participant must be able to set allow"
        for receiver in (owner, client, other):
            assert (await receiver.event("session_settings_changed", target))["data"] == expected

        for extra in ({"model": initial["model"]}, {"plan_mode": True}):
            assert (await client.request(5, "set_settings", {**allow, **extra}))["error"]["code"] == -32602
        for invalid in (None, "", True, "invalid"):
            from_owner = (await owner.request(4, "set_settings", {
                **target, "model": initial["model"], "approval_mode": invalid,
            }))["error"]
            assert (await client.request(5, "set_settings", {**target, "approval_mode": invalid}))["error"] == from_owner
        assert (await client.request(5, "set_settings", {**target, "approval_mode": "deny"}))["error"]["code"] == -32602
        assert (await client.request(5, "set_settings", {**allow, "session_id": "another"}))["error"]["code"] == -32003

        assert (await client.request(6, "send", {**target, "text": "try writing"}))["result"]["accepted"]
        tool_end = await client.event("tool_end", {"tool_call.id": call.id})
        assert tool_end["tool_result"]["is_error"] is True
        assert "tool execution denied" in tool_end["tool_result"]["content"]
        assert not destination.exists()
        await client.event("agent_end")

        ask = {"model": initial["model"], "approval_mode": "ask"}
        assert (await client.request(7, "set_settings", {**target, "approval_mode": "ask"}))["result"] == ask
        for receiver in (owner, client, other):
            assert (await receiver.event("session_settings_changed", target))["data"] == ask
        deny = {"model": initial["model"], "approval_mode": "deny"}
        assert (await owner.request(5, "set_settings", {**target, **deny}))["result"] == deny
        for receiver in (owner, client, other):
            assert (await receiver.event("session_settings_changed", target))["data"] == deny

        assert "result" in await client.request(8, "session_history_and_subscribe", target)
        assert (await client.request(9, "set_settings", allow))["error"]["code"] == -32003


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
@pytest.mark.parametrize("method", ["session_settings", "status"])
async def test_participant_reads_only_its_joined_session(tmp_path, transport, method):
    async with shared(tmp_path, transport=transport, owner_extra=()) as (server, owner, _, client, _, sid, connect):
        target = {"session_id": sid}
        other, _, _ = await connect(extra=FEATURES)
        other_id = (await other.request(2, "new_session", {}))["result"]["session"]["session_id"]
        assert "result" in await client.request(2, JOIN, target)

        expected = (await owner.request(3, method, target))["result"]
        reply = await client.request(3, method, target)
        assert reply.get("result") == expected, "participant read must match the owner's"
        for params, code in (({"session_id": other_id}, -32003), ({}, -32602)):
            assert (await client.request(4, method, params))["error"]["code"] == code

        server.connections.invalidate_replay_scope(ReplayScopeId.top(sid), "evicted")
        assert (await client.request(5, method, target))["error"]["code"] == -32003
        assert (await owner.request(4, method, target))["result"] == expected


@pytest.mark.asyncio
async def test_participant_status_refuses_in_flight_read_after_eviction(tmp_path, monkeypatch):
    async with shared(tmp_path) as (server, _, _, client, _, sid, _):
        target = {"session_id": sid}
        assert "result" in await client.request(2, JOIN, target)
        read_status = server.connections.read_status
        entered, release = asyncio.Event(), asyncio.Event()

        async def held_read_status(*args):
            entered.set()
            await await_or_fail(release.wait(), what="release participant status read")
            return await read_status(*args)

        # test-contract: seam pause status after it captures the snapshot but before it returns it.
        monkeypatch.setattr(server.connections, "read_status", held_read_status)
        pending = asyncio.create_task(client.request(3, "status", target))
        try:
            await await_or_fail(entered.wait(), what="participant status captures its snapshot")
            server.connections.invalidate_replay_scope(ReplayScopeId.top(sid), "evicted")
        finally:
            release.set()
            reply = await await_or_fail(pending, what="participant status reply")
        assert reply.get("error", {}).get("code") == -32003, "revoked status must not return a snapshot"


@pytest.mark.asyncio
async def test_shared_settings_refuses_commit_without_authority(tmp_path, monkeypatch):
    switch_model = SessionAccountContext.switch_model
    refused = Mock(return_value=False)

    async def switch_with_refused_authority(context, loop, *, authorize_commit, **kwargs):
        if authorize_commit is not None:
            assert authorize_commit()
            authorize_commit = refused
        return await switch_model(context, loop, authorize_commit=authorize_commit, **kwargs)

    # test-contract: seam inject a refused commit decision without changing serve admission
    monkeypatch.setattr(SessionAccountContext, "switch_model", switch_with_refused_authority)
    async with shared(tmp_path) as (server, owner, owner_peer, client, _, sid, _):
        target = {"session_id": sid}
        assert "result" in await client.request(2, JOIN, target)
        runtime = server.controllers.session_of(owner_peer).runtime
        initial = await asyncio.to_thread(runtime.manager.read_metadata, sid)
        policy = runtime.policy.default

        reply = await client.request(3, "set_settings", {**target, "approval_mode": "allow"})
        assert reply["error"]["code"] == -32003
        # test-contract: seam distinguish commit refusal from an admission error.
        refused.assert_called_once_with()
        persisted = await asyncio.to_thread(runtime.manager.read_metadata, sid)
        assert persisted.to_storage_dict() == initial.to_storage_dict()
        assert runtime.policy.default == policy
        # The owner's next response drains any change event already sent to it.
        assert "result" in await owner.request(3, "session_settings", target)
        for receiver in (owner, client):
            assert not any(
                frame.get("params", {}).get("event") == "session_settings_changed"
                for frame in receiver.wire_received
            )

        # A rejected write must not poison the shared transaction for the owner.
        expected = {"model": initial.model, "approval_mode": "allow"}
        assert (await owner.request(4, "set_settings", {**target, **expected}))["result"] == expected
        assert (await client.event("session_settings_changed", target))["data"] == expected


@pytest.mark.asyncio
async def test_participant_settings_ended_mid_request_do_not_commit(tmp_path, monkeypatch):
    switch_model = SessionAccountContext.switch_model
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_switch(context, loop, *args, **kwargs):
        entered.set()
        await await_or_fail(release.wait(), what="test releases the held settings request")
        return await switch_model(context, loop, *args, **kwargs)

    # test-contract: seam hold an admitted settings request so its interaction can end before commit.
    monkeypatch.setattr(SessionAccountContext, "switch_model", held_switch)
    async with shared(tmp_path) as (server, owner, owner_peer, client, _, sid, _):
        target = {"session_id": sid}
        assert "result" in await client.request(2, JOIN, target)
        runtime = server.controllers.session_of(owner_peer).runtime
        initial = await asyncio.to_thread(runtime.manager.read_metadata, sid)
        policy = runtime.policy.default
        assert initial.approval_mode != "allow"

        pending = asyncio.create_task(client.request(3, "set_settings", {**target, "approval_mode": "allow"}))
        await await_or_fail(entered.wait(), what="participant settings request enters the transaction")
        server.connections.invalidate_replay_scope(ReplayScopeId.top(sid), "evicted")
        release.set()
        reply = await await_or_fail(pending, what="participant settings reply")

        persisted = await asyncio.to_thread(runtime.manager.read_metadata, sid)
        assert persisted.to_storage_dict() == initial.to_storage_dict()
        assert runtime.policy.default == policy
        assert "error" in reply, reply
        # The owner's next response drains any change event already sent to it.
        assert "result" in await owner.request(3, "session_settings", target)
        assert not any(
            frame.get("params", {}).get("event") == "session_settings_changed"
            for frame in owner.wire_received
        )


@pytest.mark.asyncio
async def test_participant_cannot_set_allow_under_enforcement(tmp_path):
    (tmp_path / "settings.toml").write_text("enforce_approvals = true\n")
    async with shared(tmp_path) as (_, owner, _, client, _, sid, _):
        target = {"session_id": sid}
        initial = (await owner.request(3, "session_settings", target))["result"]
        assert "result" in await client.request(2, JOIN, target)
        reply = await client.request(3, "set_settings", {**target, "approval_mode": "allow"})
        assert reply.get("error", {}).get("data", {}).get("code") == "approval_mode_enforced"
        assert reply["error"]["code"] == -32602
        assert (await client.request(4, "set_settings", {**target, "approval_mode": "ask"}))["result"] == {
            "model": initial["model"], "approval_mode": "ask",
        }
        assert (await owner.request(4, "session_settings", target))["result"] == initial


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
async def test_exact_join_and_read_only_negotiation(tmp_path, transport):
    async with shared(tmp_path, transport=transport) as (server, owner, _, client, peer, sid, connect):
        minimum = ("session_replay_seq", FEATURE, "multi_controller")
        for replay, requested, expected in (
            (True, (FEATURE,), {"session_replay_seq", "serve_observers"}),
            (False, (FEATURE, "multi_controller"), {"multi_controller", "serve_observers"}),
            (True, (FEATURE, "multi_controller"), {*minimum, "serve_observers"}),
        ):
            observer, _, hello = await connect(observer=True, replay=replay, extra=requested)
            assert hello["protocol_version"] == "1.1"
            assert set(hello["capabilities"]["features"]) == expected
            assert JOIN not in hello["capabilities"]["requests"]
            error = (await observer.request(2, JOIN, {"session_id": sid}))["error"]
            assert error == {
                "code": -32008, "message": "method is unavailable to read-only observers",
                "data": {"method": JOIN, "code": "observer_read_only", "reason": "observer_read_only"},
            }
            await observer.close()
        unnegotiated, _, _ = await connect(extra=("multi_controller",))
        assert (await unnegotiated.request(2, JOIN, {"session_id": sid}))["error"] == {
            "code": -32601, "message": f"{JOIN} requires the negotiated {FEATURE} feature",
        }
        probe, _, hello = await connect(extra=(FEATURE, "multi_controller"), protocol_version="1.2")
        assert hello["protocol_version"] == "1.2"
        assert hello["capabilities"]["features"] == list(minimum)
        assert JOIN in hello["capabilities"]["requests"]
        await probe.close()
        assert (await owner.request(3, JOIN, {"session_id": sid}))["error"] == {
            "code": -32004, "message": "interaction join requires a sessionless controller",
        }
        for params, response in (
            ({"session_id": sid[:8]}, {"message": "unknown exact resident session id"}),
            ({"session_id": "unknown"}, {"message": "unknown exact resident session id"}),
            ({"session_id": None}, {"message": f"{JOIN} requires an exact session_id"}),
            ({"session_id": sid, "before": 0}, {"message": "invalid params", "data": {"code": "invalid_params"}}),
            ({}, {"message": "invalid params", "data": {"code": "invalid_params"}}),
        ):
            assert (await client.request(3, JOIN, params))["error"] == {"code": -32602, **response}
        ordinary = (await client.request(4, "session_history_and_subscribe", {"session_id": sid}))["result"]
        assert "interaction" not in ordinary
        assert server.controllers.interaction_use(peer) is None
        joined = (await client.request(5, JOIN, {"session_id": sid}))["result"]
        assert joined.pop("interaction") == {"session_id": sid, "role": "participant"}
        assert set(joined["replay"]) == {"stream_id", "history_seq"}
        assert joined["replay"]["history_seq"] == 0
        assert joined["replay"]["stream_id"] != ordinary["replay"]["stream_id"]
        assert joined.keys() == ordinary.keys()
        assert joined["messages"] == ordinary["messages"]
        busy = {"code": -32004, "message": "session interaction is active",
                "data": {"reason": "session_interaction_active"}}
        assert (await owner.request(4, "new_session", {}))["error"] == busy
        for method, params in [("new_session", {}), ("resume", {"session_id": sid})]:
            assert (await client.request(6, method, params))["error"] == busy
        settings = {"session_id": sid, "model": "offline", "approval_mode": "deny"}
        refused = await client.request(7, "set_settings", settings)
        assert refused["error"]["code"] == -32602, "a participant cannot configure the resident model"
        branch = await client.request(10, "switch_branch", {"session_id": sid, "head_id": "bogus"})
        assert branch.get("error", {}).get("code") == -32003, branch
        replacement = (await client.request(8, "session_history_and_subscribe", {"session_id": sid}))["result"]
        assert "interaction" not in replacement
        assert server.controllers.interaction_use(peer) is None
        assert (await client.request(9, "send", {"text": "no authority"}))["error"]["code"] == -32003


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", ["eviction", "scope", "join_overflow", "write", "drain", "clear", "release", "live_admission", "pending_scope", "pending_close"])
async def test_terminal_replay_exit_revokes_authority_and_releases_last_presence(tmp_path, monkeypatch, exit_kind):
    async with shared(tmp_path) as (server, _, owner_peer, client, peer, sid, _connect):
        connections = server.connections
        controllers = server.controllers
        scope = ReplayScopeId.top(sid)
        record = controllers.session_of(owner_peer)
        release = Mock(wraps=record.control.begin_controller_release)
        monkeypatch.setattr(record.control, "begin_controller_release", release)
        pending = exit_kind in {"join_overflow", "pending_scope", "pending_close"}
        if pending:
            use, selection = controllers.begin_interaction_join(peer, sid)
            use.release()
        else:
            assert (await client.request(2, JOIN, {"session_id": sid}))["result"]["interaction"]["role"] == "participant"
        await owner_peer.close()
        if not pending:
            newcomer, _, _ = await _connect(extra=FEATURES)
            assert (await newcomer.request(2, JOIN, {"session_id": sid}))["error"] == {
                "code": -32003, "message": "session is not live with a resident owner",
                "data": {"code": "session_mismatch"},

            }
        # test-contract: seam owner loss does not release a record that still has a participant.
        release.assert_not_called()
        with controllers.interaction_use(peer) as use:
            assert use.record is record
        state = connections._connections[peer]
        if exit_kind == "eviction":
            connections._publish_replay(state, EventDescriptor.AGENT_END, sid, {}, OldRow(1), scope=scope)
        elif exit_kind in {"scope", "pending_scope"}:
            connections.invalidate_replay_scope(scope, "evicted")
        elif exit_kind == "join_overflow":
            connections.finish_replay_join(selection, {"session_id": sid}, 0, None)
            # test-contract: seam force bounded join response overflow.
            monkeypatch.setattr(connections, "_fits", lambda *args: False)
            assert not await connections.admit_join_response(peer, 2, {})
        elif exit_kind == "drain":
            await connections.drain_record_events(record)
        elif exit_kind == "clear":
            connections.clear_replay_scopes()
        elif exit_kind == "release":
            await peer.close()
        elif exit_kind == "pending_close":
            await peer.close()
            assert not connections.replay.is_pending(peer), "connection close left a pending interaction join"
            assert not controllers.is_controller(peer)
        elif exit_kind == "live_admission":
            # test-contract: seam inject live output admission failure.
            monkeypatch.setattr(connections, "_admit", lambda *args: False)
            connections._publish_replay(state, EventDescriptor.AGENT_END, sid, {}, None, scope=scope)
        else:
            failed = asyncio.Event()
            original = peer._write_physical

            async def fail(payload):
                if b'"seq":1' in payload:
                    failed.set()
                    return False
                return await original(payload)

            # test-contract: seam inject a physical write failure after joining.
            monkeypatch.setattr(peer, "_write_physical", fail)
            connections._publish_replay(state, EventDescriptor.AGENT_END, sid, {}, None, scope=scope)
            await await_or_fail(failed.wait(), what="participant replay frame fails its physical write")
        assert connections.replay.scope_for(peer) is None
        stale_use = controllers.interaction_use(peer)
        if stale_use is not None:
            stale_use.release()
        assert stale_use is None, "a terminal replay exit left interaction authority active"
        # test-contract: seam prove the final participant applies the disconnected owner policy once.
        release.assert_called_once_with(reconnect=True, keep_turn=False, preserve_grace=True)


@pytest.mark.asyncio
async def test_immediate_steer_after_send_ack_matches_owner_order(tmp_path, monkeypatch):
    backend = FakeBackend([ScriptedTurn([TextContent("ok")])])
    release = asyncio.Event()
    async with shared(tmp_path, backend=backend) as (server, owner, _, participant, _, sid, _):
        assert "result" in await participant.request(2, JOIN, {"session_id": sid})
        loop = server.controllers.resident(sid).runtime.loop
        append = loop._append_turn_message

        async def hold_user_row(message, *args, **kwargs):
            if message.role is MessageRole.USER:
                await await_or_fail(release.wait(), what="release shared send row")
            return await append(message, *args, **kwargs)

        # test-contract: seam delay the durable user row, not the send acknowledgement.
        monkeypatch.setattr(loop, "_append_turn_message", hold_user_row)
        try:
            assert (await participant.request(3, "send", {"text": "first"}))["result"]["accepted"]
            assert (await participant.request(4, "steer", {"text": "second"}))["result"]["accepted"]
            assert (await participant.request(5, "clear_steering", {}))["result"]["cleared"] == 1
        finally:
            release.set()

        async def echoes(client):
            return [
                {k: v for k, v in (await client.event("user_message")).items() if k not in {"seq", "stream_id"}}
                for _ in range(2)
            ]

        owner_echoes = await echoes(owner)
        assert [p["mode"] for p in owner_echoes] == ["send", "steer"]
        assert await echoes(participant) == owner_echoes, "participant must see the owner's user-message order"


@pytest.mark.asyncio
async def test_shared_delivery_and_abort_run_on_one_turn(tmp_path, monkeypatch):
    backend = GatedBackend([([HOLD], []), ([HOLD], [])])
    async with shared(tmp_path, backend=backend) as (server, owner, owner_peer, client, _, sid, _):
        connection = (await client.request(2, JOIN, {"session_id": sid}))["result"]
        stream = connection["replay"]["stream_id"]
        record = server.controllers.session_of(owner_peer)
        control = record.control
        echo_held, echo_released, steer_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
        claim_entered, admission_released = asyncio.Event(), asyncio.Event()
        flow = record.runtime.loop.step_delivery
        claim_request = flow.claim_request
        publish_echo, steer = control.user_message, control.deliveries.steer

        async def hold_send_echo(text, *args, **kwargs):
            if text == "participant":
                echo_held.set()
                await await_or_fail(echo_released.wait(), what="admit the shared send echo")
            return await publish_echo(text, *args, **kwargs)

        async def observe_steer(*args, **kwargs):
            steer_entered.set()
            return await steer(*args, **kwargs)

        async def hold_request_claim(*args, **kwargs):
            claim_entered.set()
            await await_or_fail(admission_released.wait(), what="owner steer is durably queued")
            return await claim_request(*args, **kwargs)

        monkeypatch.setattr(control, "user_message", hold_send_echo)
        monkeypatch.setattr(control.deliveries, "steer", observe_steer)
        # test-contract: seam hold the exact claim before it takes the steering snapshot.
        monkeypatch.setattr(flow, "claim_request", hold_request_claim)
        try:
            await client.send(3, "send", {"text": "participant", "session_id": sid})
            await await_or_fail(echo_held.wait(), what="send holds the shared turn guard")
            await owner.send(2, "steer", {"text": "owner steer while send is pending"})
            await await_or_fail(steer_entered.wait(), what="owner steer enters the RPC handler")
            echo_released.set()
            assert (await client.response(3))["result"] == {"accepted": True, "session_id": sid}
            assert (await owner.response(2))["result"] == {"accepted": True}
            await await_or_fail(claim_entered.wait(), what="turn reaches the held exact claim")
        finally:
            echo_released.set()
            admission_released.set()
        await await_or_fail(backend.held[0].wait(), what="shared user turn enters backend")
        assert (await owner.request(3, "send", {"text": "competing owner send"}))["error"]["code"] == -32004
        steered = await client.request(4, "steer", {"text": "participant steer"})
        assert steered.get("result") == {"accepted": True}, steered
        assert (await client.request(5, "clear_steering", {}))["result"] == {"cleared": 1}

        original = control._terminate_pending_approvals
        entered, release, follower = asyncio.Event(), asyncio.Event(), asyncio.Event()
        terminations = []

        async def terminate(**kwargs):
            terminations.append(kwargs)
            entered.set()
            await await_or_fail(release.wait(), what="let the resident abort settle")
            await original(**kwargs)

        original_abort = control.abort

        async def observe_abort(scope, **kwargs):
            if scope == "session":
                follower.set()
            return await original_abort(scope, **kwargs)

        # test-contract: seam hold abort settlement until the other physical caller enters.
        monkeypatch.setattr(control, "_terminate_pending_approvals", terminate)
        monkeypatch.setattr(control, "abort", observe_abort)
        try:
            await owner.send(5, "abort", {"scope": "foreground"})
            await await_or_fail(entered.wait(), what="owner reserves shared abort")
            await client.send(6, "abort", {"scope": "session"})
            await await_or_fail(follower.wait(), what="participant reaches same abort claim")
            release.set()
            for rpc, request_id in [(owner, 5), (client, 6)]:
                assert (await rpc.response(request_id))["result"] == {"aborted": True}
            await client.event("turn_aborted", {"stream_id": stream})
            assert len(terminations) == 1
            assert len([frame for frame in client.wire_received if frame.get("params", {}).get("event") == "turn_aborted"]) == 1
            image = {"name": "shot.png", "mime_type": "image/png", "data": base64.b64encode(PNG).decode()}
            reply = await client.request(7, "send_images", {"session_id": sid, "text": "image", "images": [image]})
            assert reply.get("result") == {"accepted": True, "session_id": sid}, reply
            await await_or_fail(backend.held[1].wait(), what="image starts a different turn generation")
            assert (await client.request(8, "abort", {}))["result"] == {"aborted": True}
            assert len(terminations) == 2
        finally:
            release.set()
            for gate in backend.gates:
                gate.set()


@pytest.mark.asyncio
async def test_matching_conditional_abort_shares_a_settling_abort(tmp_path, monkeypatch):
    backend = GatedBackend([([HOLD], [])])
    extra = ("approval_reconnect", "delivery_id", "abort_expected_delivery")
    async with shared(tmp_path, backend=backend, owner_extra=extra) as (server, owner, owner_peer, client, _, sid, _):
        assert "result" in await client.request(2, JOIN, {"session_id": sid})
        control = server.controllers.session_of(owner_peer).control
        sent = await owner.request(3, "send", {"session_id": sid, "text": "a", "delivery_id": "A"})
        assert sent["result"]["accepted"]
        await await_or_fail(backend.held[0].wait(), what="turn A reaches the provider")

        notify, original_abort = control._notify, control.abort
        settling, release, conditional = asyncio.Event(), asyncio.Event(), asyncio.Event()
        aborted_events = []

        async def hold_turn_aborted(event, *args, **kwargs):
            if event == "turn_aborted":
                aborted_events.append(event)
                settling.set()
                await await_or_fail(release.wait(), what="release the settling abort")
            return await notify(event, *args, **kwargs)

        async def observe_abort(scope, **kwargs):
            if kwargs.get("expected_delivery_id") is not None:
                conditional.set()
            return await original_abort(scope, **kwargs)

        # test-contract: seam hold the first abort after its turn task is done, before it resolves.
        monkeypatch.setattr(control, "_notify", hold_turn_aborted)
        monkeypatch.setattr(control, "abort", observe_abort)
        try:
            await client.send(4, "abort", {"scope": "foreground"})
            await await_or_fail(settling.wait(), what="unconditional abort settles its turn")
            assert control._turn_task is None or control._turn_task.done()
            await owner.send(4, "abort", {"scope": "foreground", "expected_delivery_id": "A"})
            await await_or_fail(conditional.wait(), what="conditional abort reaches the shared claim")
            release.set()
            for rpc in (client, owner):
                assert (await rpc.response(4))["result"] == {"aborted": True}
            await owner.event("turn_aborted")
            assert aborted_events == ["turn_aborted"]
            assert len([frame for frame in owner.wire_received if frame.get("params", {}).get("event") == "turn_aborted"]) == 1
        finally:
            release.set()
            for gate in backend.gates:
                gate.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("winner", ["approve", "deny", "abort"])
async def test_shared_approval_has_one_winner_and_transfers_the_request_hold(tmp_path, monkeypatch, winner):
    backend = GatedBackend([([HOLD], [])])
    async with shared(tmp_path, backend=backend) as (server, owner, owner_peer, client, peer, sid, _):
        joined = (await client.request(2, JOIN, {"session_id": sid}))["result"]
        stream = joined["replay"]["stream_id"]
        assert (await owner.request(3, "send", {"text": "hold the turn"}))["result"]["accepted"]
        await await_or_fail(backend.held[0].wait(), what="live turn for the pending approval")
        record = server.controllers.session_of(owner_peer)
        store = record.runtime.opened.store
        call = ToolCall("shared-approval", "read", {"path": "/tmp/input"})
        store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)],
        )
        await await_or_fail(record.control._event(_start_event(call)), what="publish the resident approval")
        await client.event("approval_request", {"stream_id": stream})
        gate = _StoreGate(store, "resolve_approval")
        gate.install(monkeypatch)
        params = {"request_id": call.id}
        try:
            await client.send(4, winner, {} if winner == "abort" else params)
            await _wait_thread_gate(gate)
            assert len(record.uses) == 1, "the participant operation must hold the resident record"
            loser = "deny" if winner == "approve" else "approve"
            if winner != "abort":
                error = (await owner.request(4, loser, params))["error"]
                assert error["code"] == -32006, "settlement must reserve the approval before awaiting storage"
            server.connections.invalidate_replay_connection(peer)
            assert server.controllers.interaction_use(peer) is None
            assert len(record.uses) == 1, "revocation must not discard the in-flight request hold"
            gate.release.set()
            if winner == "abort":
                backend.gates[0].set()
            result = (await client.response(4))["result"]
            assert result == {"aborted": True} if winner == "abort" else result["decision"] == winner
            await owner.event("approval_end")
            if winner == "abort":
                assert (await owner.request(4, loser, params))["error"]["code"] == -32006
        finally:
            gate.release.set()
            backend.gates[0].set()


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("canceled", [False, True])
async def test_join_failure_only_completes_its_own_generation(tmp_path, monkeypatch, replacement, canceled):
    async with shared(tmp_path) as (server, _, owner_peer, client, peer, sid, _):
        controllers = server.controllers
        record = controllers.session_of(owner_peer)
        disconnected = Mock(wraps=record.control.begin_controller_release)
        monkeypatch.setattr(record.control, "begin_controller_release", disconnected)
        connections = server.connections
        entered, release = asyncio.Event(), asyncio.Event()
        original = connections.read_replay_history
        old_generation = None

        async def read(*args):
            nonlocal old_generation
            if old_generation is None:
                old_generation = controllers._interactions[peer].generation
                entered.set()
                await await_or_fail(release.wait(), what="let old history fail after replacement")
                raise RuntimeError("controlled history failure")
            return await original(*args)

        monkeypatch.setattr(connections, "read_replay_history", read)
        old = asyncio.create_task(peer._dispatch(2, JOIN, {"session_id": sid}))
        try:
            await await_or_fail(entered.wait(), what="join A installs pending replay before history I/O")
            if replacement:
                with controllers.interaction_use(peer) as old_use:
                    assert old_use.interaction_is_current()
                    newer = (await client.request(3, JOIN, {"session_id": sid}))["result"]
                    controllers.complete_interaction_generation(peer, old_generation)
                    assert not old_use.interaction_is_current()
                    stream = newer["replay"]["stream_id"]
            else:
                await owner_peer.close()
                # test-contract: seam a pending replay still keeps the control attached.
                disconnected.assert_not_called()
            if canceled:
                old.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError if canceled else ProtocolError):
                await await_or_fail(asyncio.shield(old), what="join A settles")
            if replacement:
                assert connections.replay.stream_id(peer) == stream
                with controllers.interaction_use(peer) as use:
                    assert use.interaction_is_current()
                    assert use.runtime.session_id == sid
            else:
                assert connections.replay.scope_for(peer) is None
                assert controllers.interaction_use(peer) is None
                # test-contract: seam one failed pending generation starts the retained release.
                disconnected.assert_called_once_with(reconnect=True, keep_turn=False, preserve_grace=True)
        finally:
            release.set()
            old.cancel()
            await await_or_fail(asyncio.gather(old, return_exceptions=True), what="join task cleanup")


@pytest.mark.asyncio
@pytest.mark.parametrize("mesh", [False, True], ids=["legacy", "mesh"])
async def test_participant_join_preserves_durable_turn_start(tmp_path, monkeypatch, mesh):
    mesh_epoch = FEATURE_EPOCHS[StorageFeature.MESH_STATUS]
    advance(tmp_path, expected_epoch=0, target_epoch=mesh_epoch if mesh else mesh_epoch - 1)
    backend = FakeBackend([ScriptedTurn([TextContent("acknowledged")])])
    async with shared(tmp_path, backend=backend) as (server, _, owner_peer, client, _, sid, connect):
        joined = (await client.request(2, JOIN, {"session_id": sid}))["result"]
        stream = joined["replay"]["stream_id"]
        catching_up, peer, _ = await connect(extra=FEATURES)
        history_entered, read_history = asyncio.Event(), asyncio.Event()
        original_read = server.connections.read_replay_history

        async def delayed_history(connection, *args):
            if connection is peer:
                history_entered.set()
                await await_or_fail(read_history.wait(), what="read snapshot after the durable wake")
            return await original_read(connection, *args)

        monkeypatch.setattr(server.connections, "read_replay_history", delayed_history)
        try:
            await catching_up.send(2, JOIN, {"session_id": sid})
            await await_or_fail(history_entered.wait(), what="install pending replay before wake")
            runtime = server.controllers.session_of(owner_peer).runtime
            assert (runtime.loop.mesh_status_owner is not None) == mesh
            seed_completion(runtime.opened.store,
                "child", child_session_path="/tmp/child", description="child", status="completed", text="child done",
            )
            runtime._background_wake_sink(sid)
            start = await client.event("turn_start", {"stream_id": stream})
            await client.event("agent_end", {"stream_id": stream})
        finally:
            read_history.set()
        assert start["data"]["cause"], "the durable wake has a real cause, not a foreground null"
        replayed = (await catching_up.response(2))["result"]
        [row] = [row for row in replayed["messages"] if row.get("event") == "turn_start"]
        assert row["data"] == start["data"], "replayed wake start must retain the live turn id and cause"
        await catching_up.request(3, "ping", {})
        assert not any(
            frame.get("params", {}).get("event") == "turn_start" for frame in catching_up.wire_received
        ), "a wake in the history frontier must not also be sent as a live-only turn start"


@pytest.mark.asyncio
async def test_owner_release_policy_waits_for_second_holder(tmp_path, monkeypatch):
    async with shared(tmp_path, owner_extra=("approval_reconnect", "turn_reconnect")) as (
        server, _, owner_peer, participant, peer, sid, _,
    ):
        controllers = server.controllers
        record = controllers.session_of(owner_peer)
        release = Mock(wraps=record.control.begin_controller_release)
        monkeypatch.setattr(record.control, "begin_controller_release", release)
        assert "result" in await participant.request(2, JOIN, {"session_id": sid})
        await owner_peer.close()
        # test-contract: seam observe that no semantic release started.
        release.assert_not_called()
        await peer.close()
        # test-contract: seam observe the flags at the actual semantic release.
        release.assert_called_once_with(reconnect=True, keep_turn=True, preserve_grace=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["claim", "attach"])
@pytest.mark.parametrize("outcome", ["cancel", "failure", "commit"])
async def test_exact_reclaim_settles_after_last_participant(tmp_path, monkeypatch, step, outcome):
    from zeta.server.handlers import lifecycle

    async with shared(tmp_path, owner_extra=("approval_reconnect", "turn_reconnect")) as (
        server, _, owner_peer, participant, peer, sid, connect,
    ):
        record = server.controllers.session_of(owner_peer)
        control = record.control
        release = Mock(wraps=control.begin_controller_release)
        monkeypatch.setattr(control, "begin_controller_release", release)
        assert "result" in await participant.request(2, JOIN, {"session_id": sid})
        await owner_peer.close()
        # test-contract: seam observe that no semantic release started.
        release.assert_not_called()
        returning, returning_peer, _ = await connect(extra=(*FEATURES, "resume_attach"))
        entered, proceed, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        seam, name = ((control, "controller_claimed") if step == "claim"
                      else (lifecycle, "_attach_live_turn"))
        original = getattr(seam, name)
        unregister = server.connections.unregister

        async def hold(*args, **kwargs):
            entered.set()
            await await_or_fail(proceed.wait(), what="continue exact reclaim setup")
            if outcome == "failure":
                raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "injected reclaim failure")
            return await original(*args, **kwargs)

        def observe_close(connection):
            unregister(connection)
            if connection is returning_peer:
                settled.set()

        # test-contract: seam pause actual reconnect setup with a live reservation.
        monkeypatch.setattr(seam, name, hold)
        monkeypatch.setattr(server.connections, "unregister", observe_close)
        try:
            await returning.send(2, "resume", {"session_id": sid})
            await await_or_fail(entered.wait(), what="exact reclaim reaches setup")
            for change in (server.controllers.park, server.controllers.retire):
                # test-contract: seam lifecycle transitions must refuse the provisional holder.
                with pytest.raises(ProtocolError, match="session interaction is active"):
                    change(record)
            await peer.close()
            # test-contract: seam observe that no semantic release started.
            release.assert_not_called()
            if outcome == "cancel":
                returning_peer._run_task.cancel()
                await await_or_fail(settled.wait(), what="canceled reclaim rolls back")
            else:
                proceed.set()
                response = await returning.response(2)
                if outcome == "commit":
                    assert response["result"]["session"]["session_id"] == sid
                    assert server.controllers.session_of(returning_peer) is record
                    # test-contract: seam observe that no semantic release started.
                    release.assert_not_called()
                    await returning_peer.close()
                else:
                    assert response["error"]["message"] == "injected reclaim failure"
            retains = outcome != "commit"
            # test-contract: seam observe the flags at the actual semantic release.
            release.assert_called_once_with(reconnect=retains, keep_turn=retains, preserve_grace=True)
            assert server.controllers.session_of(returning_peer) is None
            # test-contract: seam verify the control no longer holds the attachment.
            assert not control._controller_attached
        finally:
            proceed.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["owner", "participant"])
@pytest.mark.parametrize("work", ["turn", "approval"])
async def test_last_presence_uses_owner_policy_during_work(tmp_path, monkeypatch, first, work):
    tool = ToolUseContent(ToolCall("write-1", "write", {"path": str(tmp_path / "out"), "content": "x"}))
    turn = [HOLD] if work == "turn" else [tool]
    backend = GatedBackend([(turn, turn)])
    approval = work == "approval"
    async with shared(tmp_path, backend=backend, owner_extra=("approval_reconnect",)) as (
        server, owner, owner_peer, _, _, sid, connect,
    ):
        record = server.controllers.session_of(owner_peer)
        control = record.control
        release = Mock(wraps=control.begin_controller_release)
        monkeypatch.setattr(control, "begin_controller_release", release)
        participant, peer, _ = await connect(extra=(*FEATURES, "approval_reconnect", "turn_reconnect"))
        assert "result" in await participant.request(2, JOIN, {"session_id": sid})
        assert "result" in await owner.request(3, "send", {"text": "work"})
        if approval:
            await participant.event("approval_request")
        else:
            await await_or_fail(backend.held[0].wait(), what="hold the live turn")
        loop = record.runtime.loop
        # test-contract: seam observe the relay bridge lifetime without a relay service.
        relay_close = Mock(wraps=loop._close_relay)
        # test-contract: seam spy on relay cleanup through owner and participant loss.
        monkeypatch.setattr(loop, "_close_relay", relay_close)
        try:
            leavers = (owner_peer, peer) if first == "owner" else (peer, owner_peer)
            await leavers[0].close()
            # test-contract: seam observe that no semantic release started.
            release.assert_not_called()
            # test-contract: seam observe that relay never closed on intermediate loss.
            relay_close.assert_not_called()
            assert server.controllers.resident(sid) is record and record.runtime.loop is loop
            # test-contract: seam verify presence keeps the existing attachment.
            assert control._controller_attached
            await leavers[1].close()
            # test-contract: seam observe the flags at the actual semantic release.
            release.assert_called_once_with(reconnect=True, keep_turn=False, preserve_grace=True)
            if approval:
                # test-contract: seam verify the pending approval survived the start of grace.
                assert control._approvals.has_pending_approvals()
            await leavers[1].close()
            # test-contract: seam verify duplicate close did not repeat release.
            assert release.call_count == 1
        finally:
            backend.open_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_connected", [True, False])
async def test_shutdown_consumes_participant_before_final_release(tmp_path, monkeypatch, owner_connected):
    async with shared(tmp_path) as (server, _, owner_peer, client, peer, sid, _):
        record = server.controllers.session_of(owner_peer)
        release = Mock(wraps=record.control.begin_controller_release)
        monkeypatch.setattr(record.control, "begin_controller_release", release)
        assert "result" in await client.request(2, JOIN, {"session_id": sid})
        if not owner_connected:
            await owner_peer.close()
        await await_or_fail(server.close(), what="shutdown releases the shared record")
        # test-contract: seam observe the flags at the actual semantic release.
        release.assert_called_once_with(reconnect=False, keep_turn=False, preserve_grace=True)
        assert server.controllers.interaction_use(peer) is None


@pytest.mark.asyncio
async def test_ownerless_exact_resume_keeps_the_resident_pair(tmp_path):
    async with shared(tmp_path) as (server, _, owner_peer, _, _, sid, connect):
        record = server.controllers.session_of(owner_peer)
        client, _, _ = await connect(extra=(*FEATURES, "resume_attach"))
        assert "result" in await client.request(2, JOIN, {"session_id": sid})
        await owner_peer.close()
        returning, peer, _ = await connect(extra=(*FEATURES, "resume_attach"))
        # An existing participant cannot turn its lease into ownership
        # even after the owner has gone.
        blocked = await client.request(3, "resume", {"session_id": sid})
        assert blocked["error"]["data"]["reason"] == "session_interaction_active"
        reply = await returning.request(2, "resume", {"session_id": sid})
        assert "result" in reply, f"exact resume must reclaim the ownerless resident: {reply}"
        assert server.controllers.session_of(peer) is record


@pytest.mark.asyncio
async def test_slow_participant_does_not_interrupt_owner_or_healthy_participant(tmp_path, monkeypatch):
    backend = FakeBackend([ScriptedTurn([TextContent("done")]) for _ in range(2)])
    async with shared(tmp_path, backend=backend) as (server, owner, _, slow, peer, sid, connect):
        params = {"session_id": sid}
        healthy, _, _ = await connect(extra=FEATURES)
        stream = (await healthy.request(2, JOIN, params))["result"]["replay"]["stream_id"]
        assert "result" in await slow.request(2, JOIN, params)
        connections = server.connections
        # test-contract: seam identify the stalled writer without restricting the healthy routes.

        output = connections._connections[peer].output
        original_write, fits = peer._write_physical, connections._fits
        blocked, release = asyncio.Event(), asyncio.Event()

        async def write(frame):
            blocked.set()
            await await_or_fail(release.wait(), what="unblock slow participant wire")
            return await original_write(frame)

        # test-contract: seam hold one physical writer and reduce only its retained-frame budget.
        monkeypatch.setattr(peer, "_write_physical", write)
        def fits_slow(out, size, frames=1):
            return (out is not output or out.retained_frames + frames <= 2) and fits(out, size, frames)

        # test-contract: seam retain real admission with a smaller budget for this peer.
        monkeypatch.setattr(connections, "_fits", fits_slow)
        try:
            assert (await owner.request(3, "send", {"text": "owner sends"}))["result"]["accepted"]
            await await_or_fail(blocked.wait(), what="slow subscriber's writer stalls")
            await healthy.event("turn_end", {"stream_id": stream})
            assert server.controllers.interaction_use(peer) is None
            assert (await healthy.request(3, "send", {"text": "healthy subscriber still sends"}))["result"]["accepted"]
            await healthy.event("turn_end", {"stream_id": stream})
            await owner.event("turn_end")
            assert len(backend.calls) == 2
        finally:
            release.set()


@pytest.mark.asyncio
async def test_slash_model_publishes_session_settings_changed(tmp_path):
    async with shared(tmp_path) as (_, owner, _, client, _, sid, _):
        target = {"session_id": sid}
        assert "result" in await client.request(3, JOIN, target)
        initial = (await owner.request(3, "session_settings", target))["result"]
        changed = await owner.request(4, "slash_run", {**target, "text": "/model claude-opus-4-8"})
        assert changed["result"] == {"kind": "output", "text": "model: claude-opus-4-8"}, changed
        expected = {"model": "claude-opus-4-8", "approval_mode": initial["approval_mode"]}
        for receiver in (owner, client):
            assert (await receiver.event("session_settings_changed", target))["data"] == expected


@pytest.mark.asyncio
async def test_multi_resident_close_ends_observer_stream_with_session_replaced(tmp_path):
    async with shared(tmp_path) as (server, _, owner_peer, _, _, sid, connect):
        record = server.controllers.session_of(owner_peer)
        observer, _, _ = await connect(observer=True, extra=FEATURES)
        joined = await observer.request(2, "session_history_and_subscribe", {"session_id": sid})
        stream = joined["result"]["replay"]["stream_id"]
        # test-contract: seam no reconnect grace, so the ownerless idle resident closes at once.
        server.approval_reconnect_grace = 0
        await owner_peer.close()
        assert record.close_task is not None, "an idle ownerless multi resident closes"
        await await_or_fail(asyncio.shield(record.close_task), what="resident record closes")
        await observer.request(3, "ping", {})
        ended = [frame["params"] for frame in observer.wire_received
                 if frame.get("params", {}).get("event") == "replay_stream_ended"]
        assert ended == [{
            "event": "replay_stream_ended", "session_id": sid, "stream_id": stream, "reason": "session_replaced",
        }], (
            "a closed multi resident must end its observer's replay stream once"
        )
