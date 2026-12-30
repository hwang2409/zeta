"""A watch result is one committed input, not one per hint or owner activation."""

import asyncio
from pathlib import Path

import pytest

from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.core.session import SessionManager
from zeta.session_incarnation import current_owner


@pytest.mark.asyncio
async def test_watch_result_is_fenced_and_deduped_after_delivery_and_reopen(tmp_path: Path):
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    owner = current_owner(home, sid)
    assert owner is not None
    wakes = []
    result_id = "a" * 32
    data = {
        "result_id": result_id,
        "owner": {"session_id": sid, "incarnation_id": owner.source_incarnation_id, "run_id": None},
        "scope": {"principal": "owner"},
        "result": {"selector": "child", "handle": f"{sid}:1", "state": "completed"},
    }
    item = NotificationInput("watch_result", data, dedupe_key=result_id)
    try:
        flow = StepDeliveryFlow(opened.store, wake_sink=wakes.append)
        bad = {**data, "owner": {**data["owner"], "incarnation_id": "f" * 32}}
        with pytest.raises(ValueError, match="owner generation changed"):
            await flow.produce(NotificationInput("watch_result", bad, dedupe_key=result_id))
        assert wakes == []
        committed = await flow.produce(item)
        assert committed.changed and wakes == ["notification"]
        row = committed.entries[0]
        duplicate = await flow.produce(item)
        assert not duplicate.changed and duplicate.entries[0].id == row.id
        assert wakes == ["notification"]
        prepared = await flow.prepare_request("idle_start", [])
        assert prepared.notification_ids == (row.id,)
        await flow.acknowledge_active()
    finally:
        opened.store.close()
    reopened = await asyncio.to_thread(manager.open, sid)
    try:
        flow = StepDeliveryFlow(reopened.store, wake_sink=wakes.append)
        duplicate = await flow.produce(item)
        assert not duplicate.changed and duplicate.entries[0].id == row.id
        assert not flow.has_pending_edge and wakes == ["notification"]
        assert len(reopened.store.agent_notifications(pending_only=False)) == 1
    finally:
        reopened.store.close()
