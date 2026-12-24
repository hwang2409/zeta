from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

import pytest
from rich.console import Console

import zeta.providers.completion as completion_module
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_contract import check_schema, validate_reply
from tests.test_notification_context_registry import (
    TASK,
    _new_store,
    _params,
    _register,
    _task_catalog,
)
from zeta.agent._delivery_notifications import _select_notification_delivery
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.context import ContextAssembler
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.core.session_tree_budget.ledger import BudgetLimits, BudgetSource
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import NotificationInput
from zeta.core.store.notification_context import (
    RegistrationRefusal,
    association_event,
    claimed_event,
)
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    with_message_origin,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import StorageFormatError, advance, open_writer
from zeta.tui.checkpoints import HistoryEntryRenderer
from zeta.tui.render import render_event
from zeta.tui.transcript.root_history_source import RootTUIHistorySource, project_entry


async def _notice(store, task=TASK, command="true"):
    return await asyncio.to_thread(store.append_task_notification, task_id=task, command=command, exit_code=0)


async def _stage(store, budget=None, counter=None):
    return await store.stage_delivery_request(budget, counter, _select_notification_delivery)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_selector_charges_exact_context_and_skips_oversize(tmp_path):
    store = await _new_store(tmp_path, epoch=16)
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
    store = await _new_store(tmp_path, epoch=17)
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
            task_notice = await _notice(store)
        unrelated = await _notice(store, "task-000000000002")
        child_notice, _ = await store.append_agent_notification_if_absent_async(child)
        if not reverse:
            task_notice = await _notice(store)
        flow = StepDeliveryFlow(store)
        claim = await flow.claim_request("idle_start")
        event = flow.announce_notification_context(claim)
        assert event is not None
        assert claim.staged.notification_ids == ((task_notice.id, unrelated.id, child_notice.id) if reverse else
                                                  (unrelated.id, child_notice.id, task_notice.id))
        first, second = [work, _params()["work"]][::(-1 if reverse else 1)]
        sources = [task_notice.id, child_notice.id] if reverse else [child_notice.id, task_notice.id]
        assert event.data == {"items": [
            {"correlation_key": "host-event", "work": work, "source": {"notification_id": source}}
            for work, source in zip((first, second), sources, strict=True)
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
        page = await RootTUIHistorySource(store).page()
        (unit,) = [unit for unit in page.units if unit.entry_id == f"{entry.id}:notification_context_associated"]
        replay.render(unit.value)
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
async def test_registration_and_pending_notice_survive_epoch_17_advance(tmp_path: Path):
    store = await _new_store(tmp_path, epoch=16)
    try:
        _task_catalog(store, [TASK])
        await _register(store)
        notice = await _notice(store)
    finally:
        await asyncio.to_thread(store.close)
    await asyncio.to_thread(advance, tmp_path, expected_epoch=16, target_epoch=17)
    reopened = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
    try:
        staged = await _stage(reopened)
        assert staged.notification_ids == (notice.id,)
        assert claimed_event(staged.notification_message) is not None
    finally:
        await asyncio.to_thread(reopened.close)
    with pytest.raises(StorageFormatError, match="newer than writer capability 16"):
        await asyncio.to_thread(open_writer, tmp_path, capability=16)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_serve_claim_precedes_refresh_and_is_negotiated(tmp_path, monkeypatch):
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=16)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    server = replay_server(tmp_path, "unix", lambda provider, model, home: (backend, model or "offline"))
    await server.start()
    clients = []
    entered, release = asyncio.Event(), asyncio.Event()
    try:
        for _ in range(3):
            clients.append(await connect_replay(server, "unix"))
        controller, observer, old = clients
        await negotiate(controller, replay=False, protocol_version="1.2", extra=("notification_context_v1", "resume_attach"))
        session = (await controller.request(2, "new_session", {}))["result"]["session"]["session_id"]
        for client, features in ((observer, ("notification_context_v1", "session_history_backward")), (old, ())):
            await negotiate(client, observer=True, protocol_version="1.2", extra=features)
            joined = await client.request(2, "session_history_and_subscribe", {"session_id": session})
            assert "result" in joined, joined
        runtime = server.controllers.attached().runtime
        store = runtime.opened.store
        _task_catalog(store, [TASK])
        params = _params(session, context={"data": "private payload"})
        registered = await controller.request(3, "notification_context_register", params)
        assert registered["result"]["accepted"] is True
        validate_reply("notification_context_register", params, registered)
        async def refresh():
            entered.set()
            await await_or_fail(release.wait(), what="release MCP refresh")

        # test-contract: seam observe the committed claim at the real pre-dispatch boundary.
        monkeypatch.setattr(runtime.loop, "_wait_for_pending_mcp_refreshes", refresh)
        await store.commit_delivery_input(NotificationInput(
            "task_exit", {"task_id": TASK, "headline": "finished", "exit_code": 0}, dedupe_key=TASK,
        ))
        anchor = await store.append_message_async(with_message_origin(
            Message(MessageRole.USER, [TextContent("history anchor")]), MessageOrigin.USER,
        ))
        runtime.loop.notify_background_persisted()
        assert (await controller.event("turn_start"))["session_id"] == session
        live = await controller.event("notification_context_claimed")
        observed = await observer.event("notification_context_claimed")
        expected = {"items": [{"correlation_key": "host-event", "work": params["work"]}]}
        assert live["data"] == observed["data"] == expected
        assert type(observed["seq"]) is int
        check_schema(observed, "/events/notification_context_claimed/params")
        await await_or_fail(entered.wait(), what="MCP refresh after the claim")
        # test-contract: seam the recording backend proves no provider work has started.
        assert not backend.calls
        attached = await controller.request(5, "resume", {"session_id": session})
        assert attached["result"]["attached"] == "live_turn"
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
        assert [frame["params"] for frame in controller.wire_received
                if frame.get("params", {}).get("event") == "notification_context_claimed"] == [live]
        for index in range(3):
            await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent(f"tail {index}")]))
        assembler = ContextAssembler(store, token_budget=1000, retained_tail=1, token_counter=lambda _: 5)
        compacted = await await_or_fail(assembler.assemble_context(force=True, bypass_eviction_hysteresis=True),
                                          what="compact provider context")
        assert compacted.compacted
        assert not any(claimed_event(message) for message in compacted.messages)
        compacted_history = (await observer.request(8, "session_history", {"session_id": session}))["result"]["messages"]
        assert [item for item in compacted_history if item.get("event") == "notification_context_claimed"] == [row]
        refused = await controller.request(8, "notification_context_register", {**params, "correlation_key": "other"})
        assert refused["error"]["data"] == {"code": "notification_context_work_retired"}
        await store.append_message_fork_async(anchor.id)
        backwards = (await observer.request(7, "session_history", {"session_id": session, "before": None}))["result"]
        assert all(item.get("event") != "notification_context_claimed" for item in backwards["messages"])
        forked = await _stage(store)
        assert forked.notification_message is not None and claimed_event(forked.notification_message) is None
    finally:
        release.set()
        for client in clients:
            await client.close()
        await server.close()


async def _collect_notification_wake(loop, events):
    async for event in loop.run_notification_turn():
        events.append(event)


def _claim_events(events):
    return [event for event in events if event.type is StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED]


def _claim_rows(store):
    return [
        ref for ref in store.branch_refs()
        if (message := project_entry(store.entry(ref)).message) is not None and claimed_event(message)
    ]


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["before-stage", "after-stage", "after-event", "after-ack"])
async def test_notification_wake_restart_matrix(tmp_path, monkeypatch, cut):
    store = await _new_store(tmp_path, epoch=16)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("first wake")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    entered, release = asyncio.Event(), asyncio.Event()
    events = []
    task = None
    try:
        _task_catalog(store, [TASK])
        first = await _register(store)
        notice = await _notice(store)
        stage = ConversationStore.stage_delivery_request

        async def gate():
            entered.set()
            await await_or_fail(release.wait(), what=f"release {cut}")

        async def held_stage(self, *args, **kwargs):
            if cut == "before-stage":
                await gate()
            result = await stage(self, *args, **kwargs)
            if cut == "after-stage":
                await gate()
            return result

        if cut == "after-ack":
            await await_or_fail(_collect_notification_wake(loop, events), what="consume and acknowledge notification")
        else:
            with monkeypatch.context() as patches:
                if cut == "after-event":
                    # test-contract: seam stop after publication, before MCP or provider work.
                    patches.setattr(loop, "_ensure_mcp_servers", gate)
                else:
                    # test-contract: seam stop before submission or after the durable result.
                    patches.setattr(ConversationStore, "stage_delivery_request", held_stage)
                task = asyncio.create_task(_collect_notification_wake(loop, events))
                await await_or_fail(entered.wait(), what=f"reach {cut}")
                assert backend.calls == []
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(task, what="settle canceled wake")
        committed = [(ref.id, ref.seq) for ref in _claim_rows(store)]
        assert len(committed) == int(cut != "before-stage")
        assert len(_claim_events(events)) == int(cut in {"after-event", "after-ack"})
        await await_or_fail(loop.close(), what="close first loop")
        await asyncio.to_thread(store.close)
        store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")

        class RetryBackend(FakeBackend):
            @owned_completion
            async def complete(self, messages, tool_schemas):
                if not self.calls:
                    self.calls.append((list(messages), list(tool_schemas)))
                    yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent("partial"))
                    return
                self.calls.append((list(messages), list(tool_schemas)))
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("recovered")]),
                )

        monkeypatch.setattr(completion_module, "retry_wait_seconds", lambda *_: 0.0)
        reopened_backend = RetryBackend([ScriptedTurn(), ScriptedTurn(content=[TextContent("recovered")])])
        loop = AgentLoop(reopened_backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        assert await _register(store) == {**first, "duplicate": True}
        assert await _register(store, correlation_key="different") == RegistrationRefusal(
            "conflict" if cut == "before-stage" else "work_retired",
        )
        pending = store.agent_notifications()
        assert [entry.id for entry in pending] == ([] if cut == "after-ack" else [notice.id])
        assert (await _notice(store)).id == notice.id  # duplicate producer commit
        assert [(ref.id, ref.seq) for ref in _claim_rows(store)] == committed
        recovered = []
        if cut == "after-ack":
            assert not loop.schedule_notification_turn()
        else:
            await await_or_fail(_collect_notification_wake(loop, recovered), what="wake after reopening")
        (source,) = _claim_rows(store)
        if committed:
            assert [(source.id, source.seq)] == committed
        if cut == "after-ack":
            assert not _claim_events(recovered) and not reopened_backend.calls
        else:
            (event,) = _claim_events(recovered)
            message = project_entry(store.entry(source)).message
            assert (event.row_seq, event.data) == (source.seq, association_event(message))
            assert [item for messages, _ in reopened_backend.calls for item in messages if claimed_event(item)] == [message, message]
            assert sum(event.type is StreamEventType.RETRY for event in recovered) == 1
        assert not store.agent_notifications()
        assert await _register(store, correlation_key="different") == RegistrationRefusal("work_retired")
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await await_or_fail(task, what="finish canceled wake")
        await await_or_fail(loop.close(), what="close notification loop")
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_full_request_schema_deferral_keeps_frozen_claim(tmp_path, monkeypatch):
    store = await _new_store(tmp_path, epoch=16)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("recovered")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True, token_budget=2000)
    try:
        _task_catalog(store, [TASK])
        await _register(store)
        notice = await _notice(store)
        schema = {"name": "tool", "description": "description " * 2500, "input_schema": {"type": "object"}}
        refused = []
        with monkeypatch.context() as patch:
            # test-contract: seam supply the dispatch schema without replacing admission.
            patch.setattr(loop, "_active_tool_schemas", lambda: [schema])
            await await_or_fail(_collect_notification_wake(loop, refused), what="wake with oversized schema")
        assert not backend.calls
        (event,) = _claim_events(refused)
        staged = await _stage(store)
        assert staged.notification_ids == (notice.id,)
        assert (event.row_seq, event.data) == (staged.notification_source[1], association_event(staged.notification_message))
        assert await _register(store, correlation_key="different") == RegistrationRefusal("work_retired")
        with monkeypatch.context() as patch:
            # test-contract: seam change only the schema to test reuse of the same stage.
            patch.setattr(loop, "_active_tool_schemas", list)
            await await_or_fail(_collect_notification_wake(loop, refused), what="recover with fitting schema")
        assert len(backend.calls) == 1
        assert [message for message in backend.calls[0][0] if claimed_event(message)] == [staged.notification_message]
        assert _claim_events(refused) == [event]
        assert not store.agent_notifications()
    finally:
        await await_or_fail(loop.close(), what="close admission test loop")
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_zeta_510_refusal_keeps_frozen_claim(tmp_path):
    store = await _new_store(tmp_path, epoch=16)
    backend = FakeBackend([])
    budget = SessionTreeBudget(tmp_path, store.session_id, "a" * 32)
    loop = AgentLoop(
        backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True,
        session_tree_budget=budget,
    )
    try:
        await budget.create(BudgetLimits(5, 50000, 1))
        await budget.admit_turn(BudgetSource(store.session_id, "foreground"))
        _task_catalog(store, [TASK])
        await _register(store)
        notice = await _notice(store)
        events = []
        await await_or_fail(_collect_notification_wake(loop, events), what="first exhausted wake")
        staged = await _stage(store)
        (event,) = _claim_events(events)
        assert staged.notification_ids == (notice.id,)
        assert event.row_seq == staged.notification_source[1]
        assert event.data == association_event(staged.notification_message)
        await await_or_fail(_collect_notification_wake(loop, events), what="second exhausted wake")
        assert [e.error.code for e in events if e.type is StreamEventType.ERROR].count("session_tree_budget_exhausted") == 2
        assert _claim_events(events) == [event]
        assert await _stage(store) == staged
        assert await _register(store, correlation_key="different") == RegistrationRefusal("work_retired")
        # test-contract: seam the recording backend proves the real exhausted ledger blocked dispatch.
        assert not backend.calls
    finally:
        await loop.close()
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_notification_during_mcp_is_claimed_by_next_wake(tmp_path, monkeypatch):
    store = await _new_store(tmp_path, epoch=16)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("first")]), ScriptedTurn(content=[TextContent("second")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    late = "task-000000000002"
    late_work = {"kind": "background_task", "id": late}
    try:
        _task_catalog(store, [TASK, late])
        await _register(store, correlation_key="first")
        await _register(store, work=late_work, correlation_key="second")
        await _notice(store)
        async def setup():
            await _notice(store, late)

        events = []
        with monkeypatch.context() as patches:
            # test-contract: seam commit a new notification at the actual MCP setup boundary.
            patches.setattr(loop, "_ensure_mcp_servers", setup)
            await await_or_fail(_collect_notification_wake(loop, events), what="first wake with MCP setup")
        assert [e.data["items"][0]["correlation_key"] for e in _claim_events(events)] == ["first"]
        (pending,) = store.agent_notifications()
        assert pending.data["task_id"] == late
        late_id = pending.id
        await await_or_fail(_collect_notification_wake(loop, events), what="wake for the durable MCP-time notification")
        first, second = _claim_events(events)
        assert first.row_seq < second.row_seq
        assert second.data == {"items": [{"correlation_key": "second", "work": late_work,
                                           "source": {"notification_id": late_id}}]}
        assert store.agent_notifications() == []
    finally:
        await loop.close()
        await asyncio.to_thread(store.close)
