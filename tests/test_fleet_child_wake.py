"""Root child notices share the same admission rules live and after a reopen."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from tests.support.notification_fixtures import notification_payloads
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.conversation_channel import recover_completion_mirrors
from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.core.store import ConversationStore
from zeta.storage_format import advance, open_writer


@asynccontextmanager
async def _store(home, session_id="root"):
    # Own the fixture lease explicitly so the epoch test can drain and advance
    # without the repository fixture holding a separate lease until teardown.
    lease = await asyncio.to_thread(open_writer, home)
    try:
        store = await asyncio.to_thread(
            ConversationStore, home / "sessions", session_id=session_id, _storage_lease=lease,
        )
        try:
            yield store
        finally:
            await asyncio.to_thread(store.close)
    finally:
        await asyncio.to_thread(lease.close)


def _channel(store, wakes):
    tree = BackgroundAgentOwner(store)
    flow = StepDeliveryFlow(store, wake_sink=wakes.append)
    tree.conversation_channel.register_delivery_flow(None, flow)
    return tree.conversation_channel, flow


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "category", "urgent"), [
    ("child_idle", None, True),
    ("child_idle", "idle", False),
    ("child_idle", "note", False),
    ("child_idle", "decision", True),
    ("child_idle", "blocker", True),
    ("child_idle", "scheduler_stall", True),
    ("child_idle", "repository_stall", True),
    ("child_hold", "recovering_hold", False),
    ("child_hold", "unrecovering_hold", True),
    ("child_question", None, True),
    ("child_stall", None, True),
    ("fleet_message", None, True),
])
async def test_admission_persists_when_busy_and_retries_only_urgent_after_abort(tmp_path, kind, category, urgent):
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    payload = notification_payloads()[kind]
    if category is not None:
        payload["child_category"] = category
    if kind == "child_idle":
        payload["text"] = "identical prose for all idle categories"
    key = payload.get("event_id") or payload.get("question_id")
    wakes = []
    async with _store(tmp_path) as store:
        channel, flow = _channel(store, wakes)
        busy = await flow.claim_request("after_tools")
        assert not busy.staged.notification_ids
        result = await channel.produce_to(None, NotificationInput(kind, payload, dedupe_key=key))
        entry, = result.entries
        assert wakes == (["notification"] if urgent else [])
        if wakes:
            flow.owe_wake()
        flow.release_active()
        staged = await flow.claim_request("after_tools", include_update_digest=True)
        assert staged.staged.notification_ids == ((entry.id,) if urgent else ())
        assert (staged.staged.notification_message is not None) == urgent
        flow.release_active()  # abort after staging, before provider evidence
        assert flow.settle_owed_wake() == urgent

    async with _store(tmp_path) as store:
        _, flow = _channel(store, [])
        flow.initialize_resident_edges()
        assert flow.has_pending_edge == urgent
        rows = store.agent_notifications(pending_only=False)
        assert [row.id for row in rows] == [entry.id]
        assert rows[0].data.get("child_category") == category
        assert rows[0].data.get("child_disposition") == (None if urgent else "board_only")
        replay = await flow.claim_request("after_tools")
        assert replay.staged.notification_ids == staged.staged.notification_ids
        if urgent:
            assert replay.staged.notification_message == staged.staged.notification_message
            assert store.delivery_fold.staged_notification_batches.newest_first[0].source == staged.staged.notification_source
        await flow.acknowledge_active()
        assert not store.agent_notifications()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "category", "urgent"), [
    ("completed", "completed", False), ("canceled", "canceled", False),
    ("completed", "blocked", True), ("error", "failed", True), ("canceled", "lost", True),
])
async def test_completion_mirror_and_receipt_survive_recovery_without_duplicate_wake(tmp_path, status, category, urgent):
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    data = {**notification_payloads()["agent_completion"], "status": status, "child_category": category}
    if category == "blocked":
        data.update(report_status="blocked", summary="need input")
    child = data["child_instance_id"]
    wakes = []
    async with _store(tmp_path) as store, _store(tmp_path, "lead") as parent:
        channel, flow = _channel(store, wakes)
        mirror = await channel.produce_to(None, NotificationInput(
            "child_completion", {**data, "display_only": True}, dedupe_key=child,
        ))
        assert not wakes
        receipt = await asyncio.to_thread(recover_completion_mirrors, store, parent, child)
        assert receipt is not None
        assert receipt.id == mirror.entries[0].id
        assert parent.agent_notifications()[0].data["child_category"] == category
        assert "child_disposition" not in parent.agent_notifications()[0].data

    async with _store(tmp_path) as store:
        recovered = await asyncio.to_thread(recover_completion_mirrors, store, store, child)
        assert recovered is not None
        # Recovery upgrades the mirror to the recipient's row; a board-only one stays board-only.
        assert recovered.id != mirror.entries[0].id
        assert (recovered.data.get("child_disposition") == "board_only") != urgent
        channel, flow = _channel(store, wakes)
        flow.initialize_resident_edges()
        assert flow.has_pending_edge == urgent
        assert [row.id for row in flow.undelivered_notifications(lambda row: row.id == recovered.id)] == [recovered.id]
        claim = await flow.claim_request("after_tools")
        assert claim.staged.notification_ids == ((recovered.id,) if urgent else ())
        await flow.acknowledge_active()
        live_retry = await channel.produce_to(None, NotificationInput("child_completion", data, dedupe_key=child))
        assert live_retry.entries[0].id == recovered.id
        assert live_retry.affected == 0
        assert not wakes
        assert not flow.has_pending_edge


@pytest.mark.asyncio
async def test_prepared_legacy_batch_survives_storage_advance(tmp_path):
    from zeta.storage_format import FEATURE_EPOCHS, StorageFeature

    prior = FEATURE_EPOCHS[StorageFeature.FLEET_DELIVERY]
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=prior)
    async with _store(tmp_path) as store:
        channel, flow = _channel(store, [])
        # Even a typed producer must write the legacy format on the prior home epoch.
        result = await channel.produce_to(None, NotificationInput("child_idle", {
            **notification_payloads()["child_idle"], "child_category": "note",
        }))
        row, = result.entries
        assert "child_category" not in row.data
        batch = await flow.claim_request("after_tools")
        assert batch.staged.notification_ids == (row.id,)

    await asyncio.to_thread(advance, tmp_path, expected_epoch=prior)
    async with _store(tmp_path) as store:
        _, flow = _channel(store, [])
        flow.initialize_resident_edges()
        assert flow.has_pending_edge
        staged = await flow.claim_request("after_tools")
        assert staged.staged.notification_ids == (row.id,)
        assert staged.staged.notification_message == batch.staged.notification_message
        assert store.delivery_fold.staged_notification_batches.newest_first[0].source == batch.staged.notification_source
        await flow.acknowledge_active()
        assert not store.agent_notifications()



@pytest.mark.asyncio
async def test_recovery_retries_lost_child_when_receipt_write_is_interrupted(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from zeta.agent.background_lifecycle import recover_agent_children
    from zeta.protocol.types import ToolCall
    from zeta.storage_format import WRITER_EPOCH

    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    child_id = "root:1"
    async with _store(tmp_path) as root:
        call = ToolCall("call", "agent", {"prompt": "work", "description": "worker", "background": True})
        child_path = root.session_dir / "agents" / "1"
        with ConversationStore(child_path.parent, session_id=child_path.name, _storage_lease=root._storage_lease) as child:
            child.mark_agent_parent(call.id, agent_type="worker")
            child.start_agent_lifecycle(
                model="offline", handle=child_id, started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="worker",
            )
        root.register_agent_child(
            call, child_session_path=str(child_path), description="worker", background=True,
            child_instance_id=child_id,
        )
        loop = SimpleNamespace(store=root, _background_owner=BackgroundAgentOwner(root))
        append = ConversationStore._append_row_unlocked

        def interrupt_receipt(store, row_type, data, *args, **kwargs):
            if store is root and row_type == "notification":
                raise OSError("interrupted completion write")
            return append(store, row_type, data, *args, **kwargs)

        with monkeypatch.context() as patch:
            # test-contract: seam interrupt the root receipt before its durable append.
            patch.setattr(ConversationStore, "_append_row_unlocked", interrupt_receipt)
            with pytest.raises(OSError, match="interrupted completion write"):
                await asyncio.to_thread(recover_agent_children, loop, WRITER_EPOCH)
        assert root.sync_agent_completion_notification(child_id) is None
        assert root.agent_children()

    async with _store(tmp_path) as root:
        loop = SimpleNamespace(store=root, _background_owner=BackgroundAgentOwner(root))
        await asyncio.to_thread(recover_agent_children, loop, WRITER_EPOCH)
        receipt = root.sync_agent_completion_notification(child_id)
        assert receipt is not None
        assert receipt.data["child_category"] == "lost"
        _, flow = _channel(root, [])
        flow.initialize_resident_edges()
        assert flow.has_pending_edge
        claim = await flow.claim_request("after_tools")
        assert claim.staged.notification_ids == (receipt.id,)
        await flow.acknowledge_active()
        await asyncio.to_thread(recover_agent_children, loop, WRITER_EPOCH)
        assert not root.agent_notifications()


def _root_tree(store, child_store, *, lead_store=None):
    """A live root (and optional lead) with one registered child, recording frames and wakes."""
    from tests.support.notification_fixtures import bind_notice_owner

    tree = BackgroundAgentOwner(store)
    frames, wakes = [], []
    tree.event_sink = frames.append
    channel = tree.conversation_channel
    channel.register_delivery_flow(None, StepDeliveryFlow(store, wake_sink=wakes.append))
    done = asyncio.get_running_loop().create_future()
    done.set_result(None)
    if lead_store is not None:
        channel.register_delivery_flow("lead", StepDeliveryFlow(lead_store))
        channel.register_loop("lead")
        tree.register("lead", lambda: None, done, parent_store=store)
    tree.register(
        "root:1", lambda: None, done, parent_store=lead_store or store,
        parent_instance_id="lead" if lead_store is not None else None,
    )
    bind_notice_owner(tree, child_store, "root:1")
    return channel, frames, wakes


_ARGS = {"child_instance_id": "root:1", "child_session_path": "/sessions/root/agents/1", "description": "worker"}


async def _complete(channel, status, text="done"):
    return await channel.publish_completion(
        **_ARGS, marker_key="call", status=status, text=text, stats=None,
        killed_task_ids=None, killed_task_count=None, killed_task_ids_truncated=False,
    )


async def _produce(case, channel, store, lead_store):
    """Produce the row twice where the producer dedupes; return the client-visible root row id."""
    if case in {"completed", "canceled", "turn_limit", "failed"}:
        from zeta.agent.receipt import build_agent_receipt
        from zeta.agent.turn_limit import build_turn_limit_result

        status = {"failed": "error", "turn_limit": "completed"}.get(case, case)
        text = "done"
        if case == "turn_limit":
            receipt = build_agent_receipt("completed", text, {"turns_used": 1, "elapsed": 0.1, "tool_calls": 0})
            text = build_turn_limit_result(receipt["content"][0]["text"], _ARGS["child_session_path"])
        first = await _complete(channel, status, text)
        assert (await _complete(channel, status, "duplicate")).id == first.id
        return first.id
    if case == "restart":
        return (await _complete(channel, "completed")).id
    if case in {"idle", "note", "blocker"}:
        if case == "idle":
            entry = await channel.publish_idle(**_ARGS, text="idle", category="idle", priority=False)
        else:
            entry = await channel.publish_note(
                child_instance_id="root:1", child_session_path=_ARGS["child_session_path"],
                note="still working", note_kind=case,
            )
            entry, = [row for row in store.agent_notifications(pending_only=False) if row.data["kind"] == "child_idle"]
        return entry.id
    if case == "recovering_hold":
        await channel.publish_hold(**_ARGS, hold={"provider": "codex", "until": 1800000000, "retry_after": 30}, account=None)
        hold, = store.agent_notifications(pending_only=False)
        return hold.id
    if case == "question":
        await channel.publish_question(child_instance_id="root:1", question_id="q1", question="continue?", options=None)
        question, = store.agent_notifications(pending_only=False)
        return question.id
    if case == "recovered_mirror":
        data = {**notification_payloads()["agent_completion"], "child_category": "completed"}
        shown = channel.publish_client_frame
        first = await asyncio.to_thread(recover_completion_mirrors, store, store, "root:1", data, show=shown)
        again = await asyncio.to_thread(recover_completion_mirrors, store, store, "root:1", data, show=shown)
        assert first is not None and again is not None and again.id == first.id
        return first.id
    assert case == "rerouted"
    mirror = await _complete(channel, "completed")
    assert mirror.data["display_only"] is True, "the lead got the receipt; root has its mirror"
    channel._owner.adopt("root:1", store, None)
    assert await channel.drain_terminal(lead_store) == 1
    assert await channel.drain_terminal(lead_store) == 0
    receipt = store.sync_agent_completion_notification("root:1")
    assert receipt is not None and receipt.id != mirror.id
    return receipt.id


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "urgent"), [
    ("completed", False), ("canceled", False), ("turn_limit", False), ("restart", False),
    ("idle", False), ("note", False), ("recovering_hold", False),
    ("recovered_mirror", False), ("rerouted", False),
    ("failed", True), ("blocker", True), ("question", True),
])
async def test_board_only_root_rows_show_one_client_frame_and_never_wake(tmp_path, case, urgent):
    """Board-only suppresses only the root model wake; the client frame appears once, live and on replay."""
    from zeta.agent.turn_limit import project_notification_data
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.tui.render import render_event

    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    async with _store(tmp_path) as store, _store(tmp_path, "child") as child_store, _store(tmp_path, "lead") as lead:
        channel, frames, wakes = _root_tree(store, child_store, lead_store=lead if case == "rerouted" else None)
        row_id = await _produce(case, channel, store, lead)
        row, = [entry for entry in store.agent_notifications(pending_only=False) if entry.id == row_id]
        shown = [event for event in frames if event.type is StreamEventType.AGENT_NOTIFICATION]
        if urgent:
            assert "child_disposition" not in row.data
            assert wakes == ["notification"], "an urgent row wakes the root once"
            # Its frame comes from the turn that stages it, not the channel.
            assert shown == []
            staged = await channel._delivery_targets[None].flow.claim_request("after_tools")
            assert staged.staged.notification_ids == (row_id,)
            return
        assert row.data["child_disposition"] == "board_only"
        assert wakes == [], "a board-only row must not wake the root model"
        assert [(event.data["notification_id"], event.row_seq) for event in shown] == [(row_id, row.seq)]
        projected = project_notification_data(row.data)
        assert {key: shown[0].data[key] for key in projected} == projected
        staged = await channel._delivery_targets[None].flow.claim_request("after_tools", include_update_digest=True)
        assert staged.staged.notification_ids == () and staged.staged.notification_message is None
        channel._delivery_targets[None].flow.release_active()

    async with _store(tmp_path) as store, _store(tmp_path, "child") as child_store:
        channel, frames, wakes = _root_tree(store, child_store)
        if case == "restart":
            # The same completion produced again after a restart is not a second row or frame.
            assert (await _complete(channel, "completed", "after restart")).id == row_id
        flow = channel._delivery_targets[None].flow
        flow.initialize_resident_edges()
        assert not flow.has_pending_edge and not wakes and not frames
        stored = store.agent_notifications(pending_only=False)
        visible = [
            entry for entry in stored
            if render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
                "notification_id": entry.id, **project_notification_data(entry.data),
            })) is not None
        ]
        assert [entry.id for entry in visible] == [row_id], "replay shows the row's card exactly once"


@pytest.mark.asyncio
@pytest.mark.parametrize(("durable", "delivered"), [(True, False), (True, True), (False, False)],
                         ids=["durable-pending", "durable-delivered", "legacy-pending"])
@pytest.mark.parametrize("withdraw_first", [True, False], ids=["withdraw_first", "complete_first"])
async def test_question_withdrawn_by_board_only_success_shows_one_frame_and_drains(
    tmp_path, withdraw_first, durable, delivered,
):
    """A child that asks, then succeeds: the question wakes once; its withdrawal is board-only, never stranded."""
    from zeta.agent.child_run_owner import ChildRunTransitionOwner
    from zeta.agent.turn_limit import project_notification_data
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.tui.render import render_event

    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    async with _store(tmp_path) as store, _store(tmp_path, "child") as child_store:
        channel, frames, wakes = _root_tree(store, child_store)
        if durable:
            owner = ChildRunTransitionOwner(child_store, "fixture", background=True)
            owner.run_id, owner._tree = "root:1", channel._owner
            channel._owner._runs["root:1"] = owner
            assert owner.durable_questions

            async def withdraw():
                await owner.withdraw_questions()
        else:
            async def withdraw():
                await channel.close_questions("root:1", reason="finished")
        flow = channel._delivery_targets[None].flow
        await channel.publish_question(child_instance_id="root:1", question_id="q1", question="continue?", options=None)
        question, = store.agent_notifications(pending_only=False)
        assert wakes == ["notification"], "the question wakes the root once"
        if delivered:
            claim = await flow.claim_request("after_tools")
            assert claim.staged.notification_ids == (question.id,)
            await flow.acknowledge_active()
        if withdraw_first:
            await withdraw()
            completion = await _complete(channel, "completed")
        else:
            completion = await _complete(channel, "completed")
            await withdraw()
        shown = [event for event in frames if event.type is StreamEventType.AGENT_NOTIFICATION]
        withdrawals = [event for event in shown if event.data["kind"] == "child_question_withdrawn"]
        assert len(withdrawals) == 1, "the withdrawal shows exactly one client frame"
        assert render_event(withdrawals[0]) is None, "the TUI keeps a withdrawal out of scrollback"
        assert wakes == ["notification"], "neither the withdrawal nor the success wakes the root again"
        assert store.agent_notifications() == [], "nothing stays pending"
        withdrawn, = [row for row in store.agent_notifications(pending_only=False) if row.data["kind"] == "child_question_withdrawn"]
        assert withdrawn.data["child_disposition"] == "board_only"
        assert withdrawals[0].data["notification_id"] == withdrawn.id and withdrawals[0].row_seq == withdrawn.seq
        staged = await flow.claim_request("after_tools", include_update_digest=True)
        assert staged.staged.notification_ids == () and staged.staged.notification_message is None
        flow.release_active()

    async with _store(tmp_path) as store, _store(tmp_path, "child") as child_store:
        channel, frames, wakes = _root_tree(store, child_store)
        flow = channel._delivery_targets[None].flow
        flow.initialize_resident_edges()
        assert not flow.has_pending_edge and not wakes and not frames
        assert store.agent_notifications() == [], "a reopen finds nothing pending"
        stored = store.agent_notifications(pending_only=False)
        assert [row.data["kind"] for row in stored].count("child_question_withdrawn") == 1
        visible = [
            entry for entry in stored
            if render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
                "notification_id": entry.id, **project_notification_data(entry.data),
            })) is not None
        ]
        assert [entry.id for entry in visible] == [question.id, completion.id], "replay shows each card once"


@pytest.mark.asyncio
async def test_restart_withdraws_orphaned_question_board_only_with_one_frame(tmp_path):
    """Recovery withdraws a question whose child did not survive through the same admission."""
    from types import SimpleNamespace

    from zeta.agent.conversation_channel import recover_orphaned_questions
    from zeta.protocol.types import StreamEventType

    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    async with _store(tmp_path) as store, _store(tmp_path, "child") as child_store:
        channel, _frames, _wakes = _root_tree(store, child_store)
        await channel.publish_question(child_instance_id="root:1", question_id="q1", question="continue?", options=None)

    async with _store(tmp_path) as store, _store(tmp_path, "child") as child_store:
        channel, frames, wakes = _root_tree(store, child_store)
        await asyncio.to_thread(recover_orphaned_questions, SimpleNamespace(store=store, _background_owner=channel._owner))
        withdrawn, = [row for row in store.agent_notifications(pending_only=False) if row.data["kind"] == "child_question_withdrawn"]
        shown = [event.data["notification_id"] for event in frames if event.type is StreamEventType.AGENT_NOTIFICATION]
        assert shown == [withdrawn.id], "recovery shows the withdrawal once"
        assert withdrawn.data["child_disposition"] == "board_only"
        assert store.agent_notifications() == [] and wakes == [], "the withdrawal neither stays pending nor wakes"
