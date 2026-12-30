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
from zeta.storage_format import advance


@asynccontextmanager
async def _store(home, session_id="root"):
    store = await asyncio.to_thread(ConversationStore, home / "sessions", session_id=session_id)
    try:
        yield store
    finally:
        await asyncio.to_thread(store.close)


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
            assert replay.staged.notification_source == staged.staged.notification_source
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
        assert (recovered.id != mirror.entries[0].id) == urgent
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
        assert staged.staged.notification_source == batch.staged.notification_source
        await flow.acknowledge_active()
        assert not store.agent_notifications()
