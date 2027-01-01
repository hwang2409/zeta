from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    Transport,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.test_server_replay_table import _backend_factory
from zeta.core.abort import AbortSignal
from zeta.mcp.forms import FormConnection, FormOperation
from zeta.protocol.types import StreamEvent, StreamEventType, TextContent, ToolCall
from zeta.server.event_contract import NOTIFICATION_WIRE_EVENTS
from zeta.server.protocol import Access, EventDescriptor
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, advance


@pytest.mark.parametrize(("transport", "case"), [
    ("unix", "source"), ("websocket", "source"),
    ("unix", "pause"), ("websocket", "pause"),
    ("unix", "owner-and-subscriber"), ("unix", "global"),
    ("unix", "settings"), ("websocket", "settings"),
    ("unix", "parked"), ("unix", "replay-terminal"), ("unix", "legacy-precommit"),
    ("unix", "notification-context"), ("websocket", "notification-context"),
    ("unix", "budget-config"), ("websocket", "budget-config"),
    ("unix", "watch-result"), ("websocket", "watch-result"),
    ("unix", "attention-forms"), ("websocket", "attention-forms"),
])
@pytest.mark.asyncio
async def test_event_routing_table(tmp_path: Path, transport: Transport, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(EventDescriptor) == 62  # main adds model_successor, fleet_message, account_failover; the feature adds watch_result
    assert Counter(event.destination for event in EventDescriptor) == {
        "session": 58, "connection": 2, "global": 2,
    }
    # fleet_message: a session notification for owner, subscribers and read observers, replayed from the transcript.
    fleet = EventDescriptor.FLEET_MESSAGE
    assert (fleet.destination, fleet.access, fleet.features, fleet.legacy_observers) == ("session", Access.READ, set(), False)
    assert NOTIFICATION_WIRE_EVENTS["fleet_message"] is fleet
    assert EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED.features == {"session_tree_budget_windows_v1"}
    assert EventDescriptor.MODEL_SUCCESSOR.features == {"model_successor_v1"}
    assert EventDescriptor.ACCOUNT_FAILOVER.features == {"account_failover_v1"}
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.destination == "session"
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.features == {"attention_form_v1"}
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.access is Access.CONTROLLER_READ
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.legacy_observers is False
    if case == "notification-context":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=17)
    elif case == "budget-config":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=23)
    elif case == "watch-result":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=FEATURE_EPOCHS[StorageFeature.CHILD_PARK])
    server = replay_server(tmp_path, transport, _backend_factory)
    await server.start()
    clients = [await connect_replay(server, transport) for _ in range(2)]
    try:
        first, second = clients
        if case == "legacy-precommit":
            control = server.controllers.attached().control
            ready = control.controller_ready

            async def emit_before_commit():
                assert await control._notify(EventDescriptor.ASSISTANT_DELTA, delta="precommit")
                await ready()

            monkeypatch.setattr(control, "controller_ready", emit_before_commit)
            assert "result" in await negotiate(first, replay=False, protocol_version="1.0")
            await first.request(4, "status", {})
            assert first.wire_received[0]["id"] == 1
            assert first.wire_received[1] == {
                "jsonrpc": "2.0", "method": "event",
                "params": {"event": "assistant_delta", "delta": "precommit"},
            }
            return
        if case == "notification-context":
            v1 = ("notification_context_v1",)
            extension = (*v1, "notification_context_terminal_association_v1")
            assert "result" in await negotiate(first, extra=v1, protocol_version="1.2")
            assert "result" in await negotiate(second, observer=True, extra=extension, protocol_version="1.2")
            created = await first.request(2, "new_session", {})
            session_id = created["result"]["session"]["session_id"]
            joined = await second.request(2, "session_history_and_subscribe", {"session_id": session_id})
            assert "result" in joined, joined
            claim = {"correlation_key": "request", "work": {"kind": "child_run", "id": "root:1"}}
            item = {**claim, "source": {"notification_id": "completion"}}
            control = server.controllers.attached().control
            await control._event(
                StreamEvent(StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED, data={"items": [item]}),
                session_id=session_id,
            )
            claimed = EventDescriptor.NOTIFICATION_CONTEXT_CLAIMED.value
            associated = EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED.value
            for client, name, expected_item in ((first, claimed, claim), (second, associated, item)):
                await client.request(99, "status", {})
                received = [
                    (params["event"], params["session_id"], params["data"])
                    for frame in client.wire_received
                    if (params := frame.get("params", {})).get("event") in {claimed, associated}
                ]
                assert received == [(name, session_id, {"items": [expected_item]})]
            return
        if case == "watch-result":
            legacy = await connect_replay(server, transport)
            clients.append(legacy)
            descriptor = EventDescriptor.WATCH_RESULT
            assert descriptor.destination == "session"
            assert descriptor.features == {"watch_v1"}
            for client, extra in ((first, ("child_runs", "watch_v1")), (second, ("child_runs", "watch_v1")), (legacy, ("child_runs",))):
                hello = await negotiate(client, observer=client is not first, extra=extra, protocol_version="1.2")
                assert ("watch_v1" in hello["result"]["capabilities"]["features"]) == (client is not legacy)
            created = await first.request(2, "new_session", {})
            session_id = created["result"]["session"]["session_id"]
            for client in (second, legacy):
                joined = await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
                assert "result" in joined, joined
            control = server.controllers.attached().control
            [entry] = control.runtime.opened.store.append_many([("notification", notification_payloads()["watch_result"])])
            await control._event(
                StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={**entry.data, "notification_id": entry.id}),
                session_id=session_id,
            )
            receipt = {"kind": "watch_result", "origin": "notification", "result_id": entry.data["result_id"],
                       "status": "accepted", "notification_id": entry.id}
            for client, expected in ((first, [receipt]), (second, [receipt]), (legacy, [])):
                await client.request(99, "status", {})
                received = [
                    params["data"] for frame in client.wire_received
                    if (params := frame.get("params", {})).get("event") == descriptor.value
                    and params["session_id"] == session_id
                ]
                # The receipt carries status only; owner, scope, and result evidence stay protected.
                assert received == expected
            return
        if case == "attention-forms":
            other_controller = await connect_replay(server, transport)
            legacy_observer = await connect_replay(server, transport)
            clients.extend((other_controller, legacy_observer))
            feature = "attention_form_v1"
            descriptor = EventDescriptor.ATTENTION_FORMS_CHANGED
            for client, observer, replay, extra in (
                (first, False, True, ("multi_controller", feature)),
                (second, True, True, (feature,)),
                (other_controller, False, True, ("multi_controller", feature)),
                (legacy_observer, True, False, (feature,)),
            ):
                hello = await negotiate(client, replay=replay, observer=observer, extra=extra, protocol_version="1.2")
                assert "result" in hello, hello
                assert feature in hello["result"]["capabilities"]["features"]
                assert ("attention_form" in hello["result"]["capabilities"]["requests"]) == (not observer)
            created = await first.request(2, "new_session", {})
            session_id = created["result"]["session"]["session_id"]
            assert "result" in await other_controller.request(2, "new_session", {})
            for client in (first, second):
                joined = await client.request(3, "session_history_and_subscribe", {"session_id": session_id})
                assert "result" in joined, joined
            first_record = server.controllers.resident(session_id)
            assert first_record is not None and first_record.runtime.loop is not None
            forms = first_record.runtime.loop.tool_registry.mcp_forms
            canary = "form-routing-prompt-canary"
            operation = FormOperation(
                forms, "fixture", "ask", "call-1", lambda: True, AbortSignal(),
                deadline=asyncio.get_running_loop().time() + 30,
            )
            peer = FormConnection(True)
            replies: asyncio.Queue[dict[str, object]] = asyncio.Queue()
            try:
                peer.sent(1, operation)
                assert peer.dispatch(
                    {
                        "jsonrpc": "2.0", "id": "peer-1", "method": "elicitation/create",
                        "params": {
                            "message": canary,
                            "requestedSchema": {"type": "object", "properties": {"label": {"type": "string"}}},
                        },
                    },
                    replies.put,
                    parent=1,
                )
                [row] = forms.list()  # A rejected peer form cannot emit an event.
                published = await first.event(descriptor.value)
                assert published["session_id"] == session_id
                assert published["data"] == {"count": 1}
                assert canary not in str(published)
                observer_denied = await second.request(
                    4, "attention_form", {"session_id": session_id, "id": row["id"], "operation": "detail"},
                )
                assert observer_denied["error"]["data"]["code"] == "observer_read_only"
                assert canary not in str(observer_denied)
                other_denied = await other_controller.request(
                    4, "attention_form", {"session_id": session_id, "id": row["id"], "operation": "detail"},
                )
                assert "error" in other_denied and canary not in str(other_denied)
                rejoined = await second.request(
                    5, "session_history_and_subscribe", {"session_id": session_id},
                )
                assert "result" in rejoined, rejoined
                assert canary not in str(rejoined)
                assert not any(
                    entry.get("event") == descriptor.value
                    for entry in rejoined["result"].get("history", ())
                )
            finally:
                peer.close()
            cleared = await first.event(descriptor.value)
            assert cleared["session_id"] == session_id
            assert cleared["data"] == {"count": 0}
            assert canary not in str(cleared)
            for index, client in enumerate(clients):
                await client.request(98, "status", {})
                assert canary not in str(client.wire_received)
                assert not any(
                    frame.get("params", {}).get("event") == "replay_stream_ended"
                    for frame in client.wire_received
                    if not (index == 1 and frame.get("params", {}).get("reason") == "rejoined")
                ), f"attention_forms_changed evicted replay stream on client {index}"
            name = descriptor.value
            expected = [[session_id, session_id], [], [], []]
        elif case == "budget-config":
            legacy = await connect_replay(server, transport)
            clients.append(legacy)
            budget = ("session_tree_budget_v1",)
            feature = "session_tree_budget_set_v1"
            descriptor = EventDescriptor.SESSION_TREE_BUDGET_CONFIG_CHANGED
            assert descriptor.destination == "session"
            assert descriptor.features == {feature}
            for client, extra in ((first, (*budget, feature)), (second, (*budget, feature)), (legacy, budget)):
                hello = await negotiate(client, observer=client is not first, extra=extra, protocol_version="1.2")
                assert (feature in hello["result"]["capabilities"]["features"]) == (client is not legacy)
            created = await first.request(2, "new_session", {
                "session_tree_budget": {"request_limit": 10, "token_limit": 1000, "provider_turn_limit": 10},
            })
            session_id = created["result"]["session"]["session_id"]
            for client in (second, legacy):
                joined = await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
                assert "result" in joined, joined
            changed = await first.request(3, "session_tree_budget_set", {
                "session_id": session_id, "operation_id": "clear-budget", "budget": None,
            })
            assert changed["result"]["state"] == "cleared"
            name = descriptor.value
            for client in (first, second):
                published = await client.event(name)
                assert published["data"]["state"] == "cleared"
                assert published["data"]["change_id"] == changed["result"]["change_id"]
            expected = [[session_id], [session_id], []]
        elif case in {"parked", "replay-terminal"}:
            for client in clients:
                assert "result" in await negotiate(client, extra=("multi_controller", "session_park", "resume_attach"))
            created = await second.request(2, "new_session", {})
            session_id = created["result"]["session"]["session_id"]
            if case == "parked":
                connection = server.connections.clients()[1]
                record = server.controllers.controller_for(connection)
                monkeypatch.setattr(record.control, "holds_work", lambda: True)
                await second.request(3, "new_session", {})
                name = "parked_session_changed"
            else:
                for request_id in (2, 3):
                    joined = await second.request(request_id + 1, "session_history_and_subscribe", {"session_id": session_id})
                    assert "result" in joined, joined
                name = "replay_stream_ended"
            expected = [[], [session_id]]
        elif case == "global":
            observer, ineligible = [await connect_replay(server, transport) for _ in range(2)]
            clients.extend((observer, ineligible))
            for client in (first, second):
                assert "result" in await negotiate(client, extra=("multi_controller", "zeta_updated"))
                assert "result" in await client.request(2, "new_session", {})
            assert "result" in await negotiate(observer, observer=True, extra=("zeta_updated",))
            assert "result" in await negotiate(ineligible, observer=True)
            await server.publish_update("old", "new")
            name = "zeta_updated"
            expected = [[None], [None], [None], []]
        else:
            for client in clients:
                assert "result" in await negotiate(client, extra=("multi_controller", "live_config_changed"))
                assert "result" in await client.request(2, "new_session", {})
            pairs = [(conn, server.controllers.controller_for(conn))
                     for conn in server.connections.clients()]
            (_, first_record), (_, second_record) = pairs
            if case == "pause":
                server.connections.release(pairs[0][0])
            owner_subscribed = case in {"owner-and-subscriber", "settings"}
            target, record = (first, first_record) if owner_subscribed else (second, second_record)
            session_id = record.runtime.session_id
            if owner_subscribed:
                joined = await target.request(3, "session_history_and_subscribe", {"session_id": session_id})
                assert "result" in joined, joined
            if case == "settings":
                server.publish_session_event(
                    record.control.event_source(session_id),
                    EventDescriptor.SESSION_SETTINGS_CHANGED,
                    data={"model": record.runtime.metadata.model, "approval_mode": "allow"},
                )
                name = "session_settings_changed"
            else:
                await record.control._event(StreamEvent(StreamEventType.CONFIG_CHANGED, data={}), session_id=session_id)
                name = "config_changed"
            expected = [[session_id], []] if target is first else [[], [session_id]]
        # A response drains prior output on that connection. No timeout proves absence.
        for index, client in enumerate(clients):
            if case == "pause" and index == 0:
                continue
            await client.request(99, "status", {})
            received = [params["session_id"] for frame in client.wire_received
                        if (params := frame.get("params", {})).get("event") == name]
            assert received == expected[index], f"{case}: physical client {index} must get exactly its selected copies"
    finally:
        for client in clients:
            await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_operator_notification_is_live_only_and_keeps_old_subscribers_joined(tmp_path: Path) -> None:
    """Joined capable and old subscribers: a real approval wait and turn end are filtered, never a replay miss."""
    call = ToolCall("read-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])])
    server = replay_server(tmp_path, "unix", lambda _p, model, _h: (backend, model or "offline"))
    await server.start()
    feature = "operator_notification_v1"
    owner, capable, old = clients = [await connect_replay(server, "unix") for _ in range(3)]
    late = None
    try:
        for client, extra in ((owner, (feature,)), (capable, (feature,)), (old, ())):
            hello = await negotiate(client, observer=client is not owner, extra=extra, protocol_version="1.2")
            assert (feature in hello["result"]["capabilities"]["features"]) == (client is not old)
        created = await owner.request(2, "new_session", {})
        session_id = created["result"]["session"]["session_id"]
        for client in (capable, old):
            joined = await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
            assert "result" in joined, joined
        await owner.request(3, "send", {"text": "read it"})
        await owner.event("operator_notification", match={"data": {"kind": "approval"}})
        await owner.request(4, "deny", {"request_id": "read-1"})
        await owner.event("operator_notification", match={"data": {"kind": "completion"}})
        await capable.event("operator_notification", match={"data": {"kind": "completion"}})
        # an ordinary live event after them still reaches every joined peer
        await server.controllers.attached().control._event(
            StreamEvent(StreamEventType.ACCOUNT_STATE_UNKNOWN), session_id=session_id,
        )
        for client in clients:
            # A response drains prior output on that connection.
            await client.request(99, "status", {})
            events = [(params.get("event"), params.get("data"))
                      for frame in client.wire_received if (params := frame.get("params", {})).get("event")]
            notices = [data for name, data in events if name == "operator_notification"]
            assert notices == ([] if client is old else [{"kind": "approval"}, {"kind": "completion"}])
            assert "account_state_unknown" in {name for name, _ in events}
            assert "replay_stream_ended" not in {name for name, _ in events}, "the join was dropped"
        # a later join and history read never recreate a past notice
        late = await connect_replay(server, "unix")
        await negotiate(late, observer=True, extra=(feature,), protocol_version="1.2")
        joined = await late.request(2, "session_history_and_subscribe", {"session_id": session_id})
        assert "result" in joined, joined
        assert all(row.get("event") != "operator_notification" for row in joined["result"]["messages"])
        await late.request(3, "status", {})
        assert all(frame.get("params", {}).get("event") != "operator_notification" for frame in late.wire_received)
    finally:
        for client in (*clients, late):
            if client is not None:
                await client.close()
        await server.close()


# One matrix for the notice sideband. Each case has a capable owner, a capable joined
# observer, and a legacy joined observer:
#   normal         every capable peer gets one unsequenced notice; legacy gets none
#   deferred       a publish-first replay row is still deferred for the root
#   last_capacity  the joined writer is stalled with room for exactly one more frame,
#                  and a required frame follows the notice at once
@pytest.mark.parametrize("case", ["normal", "deferred", "last_capacity"])
@pytest.mark.asyncio
async def test_operator_notice_sideband_never_touches_the_event_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    from zeta.server import connections as connections_module
    from zeta.server.session_replay import DeferredFrame, ReplayScopeId

    server = replay_server(tmp_path, "unix", _backend_factory)
    await server.start()
    feature = "operator_notification_v1"
    owner, capable, old = clients = [await connect_replay(server, "unix") for _ in range(3)]
    gate = asyncio.Event()
    try:
        for client, extra in ((owner, (feature,)), (capable, (feature,)), (old, ())):
            assert "result" in await negotiate(client, observer=client is not owner, extra=extra, protocol_version="1.2")
        session_id = (await owner.request(2, "new_session", {}))["result"]["session"]["session_id"]
        for client in (capable, old):
            assert "result" in await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
        registry = server.connections
        source = server.controllers.attached().control.event_source(session_id)
        scope = ReplayScopeId.top(session_id)
        required = EventDescriptor.ACCOUNT_STATE_UNKNOWN
        server.publish_session_event(source, required, data={})
        if case == "deferred":
            registry._defer_replay(scope, DeferredFrame(required, session_id, {}, None, None, 16))
        held = registry.replay.deferred(scope)
        joined = registry._connections[registry.clients()[1]]
        if case == "last_capacity":
            original = joined.connection._write_physical

            async def stalled(payload: bytes) -> bool:
                await await_or_fail(gate.wait(), what="stalled joined writer")
                return await original(payload)

            # test-contract: seam the joined peer's socket stops draining
            monkeypatch.setattr(joined.connection, "_write_physical", stalled)
            server.publish_session_event(source, required, data={})
            await asyncio.sleep(0)  # the writer takes the frame and stalls on it
            # room for exactly one more frame beside the overflow reserve
            monkeypatch.setattr(connections_module, "OUTPUT_MAX_FRAMES", joined.output.retained_frames + 2)

        def untouched(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("the notice reached replay admission")

        with monkeypatch.context() as patch:
            for name in ("_replay_covers", "release_deferred_replay", "_reserve_replay", "_publish_replay"):
                # test-contract: seam the sideband never calls the replay admission path
                patch.setattr(registry, name, untouched)
            server.publish_operator_notice({"kind": "completion"}, source)
        assert registry.replay.deferred(scope) == held, f"{case}: the notice drained deferred replay"
        admitted = server.publish_session_event(source, required, data={})
        assert admitted.kind == "admitted", f"{case}: the notice cost a required frame its place"
        gate.set()
        for client, role in zip(clients, ("owner", "joined", "old"), strict=True):
            # the notice goes only after every queued frame, so a reply can overtake it
            if role != "old":
                await client.event("operator_notification")
            await client.request(99, "status", {})
            events = [params for frame in client.wire_received if (params := frame.get("params", {})).get("event")]
            names = [params["event"] for params in events]
            notices = [params for params in events if params["event"] == "operator_notification"]
            assert notices == ([] if role == "old" else [{"event": "operator_notification", "session_id": session_id,
                                                          "data": {"kind": "completion"}}]), (case, role)
            if role != "old":
                # never queued ahead of a required frame
                assert names.index("operator_notification") > max(
                    index for index, name in enumerate(names) if name == "account_state_unknown"
                ), (case, role, names)
            seqs = [params["seq"] for params in events if "seq" in params]
            assert seqs == list(range(seqs[0], seqs[0] + len(seqs))) if seqs else True, (case, role, seqs)
            # the later required publication (not the notice) may release the deferred copy
            sent = names.count("account_state_unknown") - (case == "deferred" and role != "owner" and len(held) > 0)
            assert sent == (3 if case == "last_capacity" else 2), (case, role, names)
            assert "replay_stream_ended" not in names, f"{case}: a join ended"
            assert not any("error" in frame and frame.get("id") is None for frame in client.wire_received), (
                f"{case}: the peer was sent an overflow"
            )
    finally:
        gate.set()
        for client in clients:
            await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_finalization_cannot_overtake_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = replay_server(tmp_path, "unix", _backend_factory)
    client = await connect_replay(server, "unix")
    release = asyncio.Event()
    task = None
    try:
        await negotiate(client, extra=("live_config_changed", "served_turn_end"))
        assert "result" in await client.request(2, "new_session", {})
        control = server.controllers.attached().control
        paused = asyncio.Event()
        order = []
        notify, finalize = control._notify, control.deliveries.finalize_or_fail

        async def stream(*args, **kwargs):
            yield StreamEvent(StreamEventType.CONFIG_CHANGED, data={})
            yield StreamEvent(StreamEventType.TURN_END, data={})
            yield StreamEvent(StreamEventType.AGENT_END, data={})

        async def hold(event, *args, **kwargs):
            if event == "config_changed":
                paused.set()
                await await_or_fail(release.wait(), what="release config publication")
            return await notify(event, *args, **kwargs)

        async def watch_finalize(*args, **kwargs):
            order.append("finalization")
            return await finalize(*args, **kwargs)

        monkeypatch.setattr(control.runtime.loop, "run_turn", stream)
        # test-contract: seam holds the ordinary event before output admission
        monkeypatch.setattr(control, "_notify", hold)
        monkeypatch.setattr(control.deliveries, "finalize_or_fail", watch_finalize)
        task = asyncio.create_task(control._run_turn("test", turn_id="0" * 32))
        await await_or_fail(paused.wait(), what="last ordinary event enters route")
        await client.request(3, "status", {})
        assert order == [], "turn finalization overtook the paused ordinary event"
        release.set()
        await await_or_fail(task, what="turn finishes after config publication")
        await client.request(4, "status", {})
        assert order == ["finalization"]
        assert [params["event"] for frame in client.wire_received
                if (params := frame.get("params", {})).get("event")] == [
            "config_changed", "turn_end", "agent_end",
        ]
    finally:
        release.set()
        if task is not None:
            await await_or_fail(task, what="turn settled during teardown")
        await client.close()
        await server.close()
