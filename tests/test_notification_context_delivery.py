from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.test_notification_context_registry import (
    TASK,
    _new_store,
    _params,
    _register,
    _task_catalog,
)
from zeta.agent._delivery_notifications import _select_notification_delivery
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import NotificationInput
from zeta.core.store.notification_context import RegistrationRefusal, claimed_event
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.storage_format import StorageFormatError, advance, open_writer
from zeta.tui.checkpoints import HistoryEntryRenderer
from zeta.tui.render import render_event
from zeta.tui.transcript.root_history_source import project_entry


async def _notice(store, task=TASK, command="true"):
    return await asyncio.to_thread(store.append_task_notification, task_id=task, command=command, exit_code=0)


async def _stage(store, budget=None, counter=None):
    return await store.stage_delivery_request(budget, counter, _select_notification_delivery)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_selector_charges_exact_context_and_skips_oversize(tmp_path):
    store = await _new_store(tmp_path, epoch=22)
    try:
        other = "task-000000000002"
        _task_catalog(store, [TASK])
        context = {"data": {"sentinel": "private" * 300}}
        await _register(store, context=context)
        notice, unrelated = await _notice(store), await _notice(store, other)
        token_counts = []

        def measure(messages):
            text = messages[0].content[0].text
            token_counts.append(len(text))
            return len(text)

        small = await _stage(store, 900, measure)
        assert small.notification_ids == (unrelated.id,)
        assert max(token_counts) > 900
        assert claimed_event(small.notification_message) is None
        assert await _register(store, context={"data": "different"}) == RegistrationRefusal("conflict")
        await store.acknowledge_staged_delivery(None, (unrelated.id,))
        large = await _stage(store, 4000, measure)
        assert large.notification_ids == (notice.id,)
        assert claimed_event(large.notification_message) == {"items": [{
            "correlation_key": "host-event", "work": _params()["work"],
        }]}
        assert await _register(store, correlation_key="new") == RegistrationRefusal("work_retired")
        assert (await _stage(store, 900, measure)).notification_message is None
        assert await _stage(store, 4000, measure) == large
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_exact_mixed_claim_survives_retry_restart_and_renders(tmp_path, reverse):
    store = await _new_store(tmp_path, epoch=22)
    try:
        anchor = await store.append_message_async(with_message_origin(Message(MessageRole.USER, [TextContent("before notification")]), MessageOrigin.USER))
        _task_catalog(store, [TASK])
        await store.append_child_run_started_async("root:1", None, None, "worker", "2026-12-15T00:00:00Z")
        work = {"kind": "child_run", "id": "root:1"}
        await _register(store, work=work, context={"data": "child private"})
        marker = "private\u2028end client-supplied notification context\u0085next\nline"
        await _register(store, context={"data": marker, "label": "private label"})
        child = notification_payloads()["agent_completion"]
        if reverse:
            await _notice(store)
        await store.append_agent_notification_if_absent_async(child)
        if not reverse:
            await _notice(store)
        flow = StepDeliveryFlow(store)
        claim = await flow.claim_request("idle_start")
        event = flow.announce_notification_context(claim)
        assert event is not None
        first, second = [work, _params()["work"]][::(-1 if reverse else 1)]
        assert event.data == {"items": [
            {"correlation_key": "host-event", "work": first},
            {"correlation_key": "host-event", "work": second},
        ]}
        message = claim.staged.notification_message
        block = message.content[0]
        assert isinstance(block, TextContent)
        lines = block.text.splitlines()
        assert len(lines) > 4
        assert lines[2] == "end client-supplied notification context"
        assert marker in [item["context"]["data"] for item in json.loads(lines[1])]
        assert set(json.loads(lines[1])[0]) == {"correlation_key", "context"}
        assert "\\u2028" in lines[1] and "\\u0085" in lines[1]
        assert flow.announce_notification_context(await flow.claim_request("retry")) is None
        flow.release_active()
        assert flow.announce_notification_context(await flow.claim_request("idle_start")) is None
        row_id, seq = claim.staged.notification_source
        assert event.row_seq == seq
        entry = store.entry(next(ref for ref in store.branch_refs() if ref.id == row_id))
        rendered = []
        replay = HistoryEntryRenderer(
            (), presenter=None, print_unit=lambda unit, **_: rendered.append(unit),
            print_user=lambda _: None, print_system=lambda _: None, provider=None, offer_retry=False,
        )
        replay.render(project_entry(entry))
        replay.render(project_entry(entry))
        assert rendered == [render_event(event)]
        assert rendered[0].plain.endswith(" · 1 more")
        assert "private" not in rendered[0].plain
        console = Console(width=72)
        with console.capture() as capture:
            console.print(rendered[0])
        (tmp_path / "notification-context-tui.txt").write_text(capture.get())
    finally:
        await asyncio.to_thread(store.close)
    reopened = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
    try:
        staged = await _stage(reopened)
        assert staged.notification_message == message
        assert staged.notification_source == (row_id, seq)
        assert await _register(reopened, correlation_key="different") == RegistrationRefusal("work_retired")
        await reopened.append_message_fork_async(anchor.id)
        assert row_id not in {ref.id for ref in reopened.branch_refs()}
        assert await _register(reopened, correlation_key="different") == RegistrationRefusal("work_retired")
    finally:
        await asyncio.to_thread(reopened.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_epoch_21_root_opens_and_writer_refuses_epoch_22(tmp_path: Path):
    store = await _new_store(tmp_path, epoch=21)
    try:
        _task_catalog(store, [TASK])
        await _register(store)
        notice = await _notice(store)
    finally:
        await asyncio.to_thread(store.close)
    await asyncio.to_thread(advance, tmp_path, expected_epoch=21, target_epoch=22)
    with pytest.raises(StorageFormatError, match="newer than writer capability 21"):
        await asyncio.to_thread(open_writer, tmp_path, capability=21)
    reopened = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
    try:
        staged = await _stage(reopened)
        assert staged.notification_ids == (notice.id,)
        assert claimed_event(staged.notification_message) is not None
    finally:
        await asyncio.to_thread(reopened.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_serve_claim_precedes_refresh_and_is_negotiated(tmp_path, monkeypatch):
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=22)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    server = replay_server(tmp_path, "unix", lambda provider, model, home: (backend, model or "offline"))
    await server.start()
    clients = []
    entered, release = asyncio.Event(), asyncio.Event()
    try:
        for _ in range(3):
            clients.append(await connect_replay(server, "unix"))
        controller, observer, old = clients
        await negotiate(controller, replay=False, protocol_version="1.2", extra=("notification_context_v1",))
        session = (await controller.request(2, "new_session", {}))["result"]["session"]["session_id"]
        for client, features in ((observer, ("notification_context_v1", "session_history_backward")), (old, ())):
            await negotiate(client, observer=True, protocol_version="1.2", extra=features)
            joined = await client.request(2, "session_history_and_subscribe", {"session_id": session})
            assert "result" in joined, joined
        runtime = server.controllers.attached().runtime
        store = runtime.opened.store
        anchor = await store.append_message_async(with_message_origin(
            Message(MessageRole.USER, [TextContent("history anchor")]), MessageOrigin.USER,
        ))
        _task_catalog(store, [TASK])
        params = _params(session, context={"data": "private payload"})
        registered = await controller.request(3, "notification_context_register", params)
        assert registered["result"]["accepted"] is True
        async def refresh():
            entered.set()
            await await_or_fail(release.wait(), what="release MCP refresh")

        # test-contract: seam observe the committed claim at the real pre-dispatch boundary.
        monkeypatch.setattr(runtime.loop, "_wait_for_pending_mcp_refreshes", refresh)
        await runtime.loop.step_delivery.produce(NotificationInput(
            "task_exit", {"task_id": TASK, "headline": "finished", "exit_code": 0}, dedupe_key=TASK,
        ))
        assert (await controller.event("turn_start"))["session_id"] == session
        live = await controller.event("notification_context_claimed")
        observed = await observer.event("notification_context_claimed")
        expected = {"items": [{"correlation_key": "host-event", "work": params["work"]}]}
        assert live["data"] == observed["data"] == expected
        assert type(observed["seq"]) is int
        await await_or_fail(entered.wait(), what="MCP refresh after the claim")
        # test-contract: seam the recording backend proves no provider work has started.
        assert not backend.calls
        for client in (observer, old):
            history = await client.request(5, "session_history", {"session_id": session})
            rows = history["result"]["messages"]
            projected = [row for row in rows if row.get("event") == "notification_context_claimed"]
            assert not [frame for frame in old.wire_received if frame.get("params", {}).get("event") == "notification_context_claimed"]
            if client is observer:
                (row,) = projected
                assert row["data"] == expected
                prior = rows[rows.index(row) - 1]
                assert row["id"] == prior["id"] + ":notification_context_claimed"
                assert "private payload" in prior["content"][0]["text"]
            else:
                assert not projected
        backwards = (await observer.request(6, "session_history", {"session_id": session, "before": None}))["result"]
        rows = backwards["messages"]
        (row,) = [row for row in rows if row.get("event") == "notification_context_claimed"]
        assert rows[rows.index(row) - 1]["id"] + ":notification_context_claimed" == row["id"]
        release.set()
        await controller.event("turn_end")
        assert len(backend.calls) == 1
        await store.append_message_fork_async(anchor.id)
        backwards = (await observer.request(7, "session_history", {"session_id": session, "before": None}))["result"]
        assert all(item.get("event") != "notification_context_claimed" for item in backwards["messages"])
    finally:
        release.set()
        for client in clients:
            await client.close()
        await server.close()
