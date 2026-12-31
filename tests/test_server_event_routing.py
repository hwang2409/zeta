from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path

import pytest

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
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.server.event_contract import NOTIFICATION_WIRE_EVENTS
from zeta.server.protocol import Access, EventDescriptor
from zeta.storage_format import advance


@pytest.mark.parametrize(("transport", "case"), [
    ("unix", "source"), ("websocket", "source"),
    ("unix", "pause"), ("websocket", "pause"),
    ("unix", "owner-and-subscriber"), ("unix", "global"),
    ("unix", "settings"), ("websocket", "settings"),
    ("unix", "parked"), ("unix", "replay-terminal"), ("unix", "legacy-precommit"),
    ("unix", "notification-context"), ("websocket", "notification-context"),
    ("unix", "budget-config"), ("websocket", "budget-config"),
    ("unix", "attention-forms"), ("websocket", "attention-forms"),
])
@pytest.mark.asyncio
async def test_event_routing_table(tmp_path: Path, transport: Transport, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(EventDescriptor) == 57
    assert Counter(event.destination for event in EventDescriptor) == {
        "session": 53, "connection": 2, "global": 2,
    }
    # fleet_message: a session notification for owner, subscribers and read observers, replayed from the transcript.
    fleet = EventDescriptor.FLEET_MESSAGE
    assert (fleet.destination, fleet.access, fleet.features, fleet.legacy_observers) == ("session", Access.READ, set(), False)
    assert NOTIFICATION_WIRE_EVENTS["fleet_message"] is fleet
    assert EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED.features == {"session_tree_budget_windows_v1"}
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.destination == "session"
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.features == {"attention_form_v1"}
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.access is Access.CONTROLLER_READ
    assert EventDescriptor.ATTENTION_FORMS_CHANGED.legacy_observers is False
    if case == "notification-context":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=17)
    elif case == "budget-config":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=23)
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
