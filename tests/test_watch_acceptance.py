"""A watch result is one committed input, not one per hint or owner activation."""

import asyncio
import multiprocessing
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.session_incarnation import current_owner
from zeta.storage_format import open_writer
from zeta.watch.dispatch import WatchDispatch
from zeta.watch.ledger import new_operation_id
from zeta.watch.references import WatchOwner
from zeta.watch.service import WatchAccess, WatchService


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


def _settle_without_hint(home, owner, record, synced, park):
    with open_writer(home) as lease, owner.open(lease) as ledger:
        assert ledger.settle(record, {"selector": "child", "handle": record.spec["handle"], "state": "completed"})
        synced.set()
        park.wait(hang_guard())


@pytest.mark.platform
@pytest.mark.asyncio
async def test_hintless_cross_process_result_reconciles_on_existing_owner_and_restart(tmp_path: Path):
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    lease = await asyncio.to_thread(open_writer, home)
    wakes = []
    try:
        root = current_owner(home, sid)
        assert root is not None
        owner = WatchOwner(root)
        handle = f"{sid}:1"

        def register():
            with ConversationStore(opened.store.session_dir / "agents", session_id="1") as child:
                child.start_agent_lifecycle(model="offline", handle=handle, started_at="2026-01-01T00:00:00+00:00",
                                            depth=1, agent_type="worker", description="work")
            service = WatchService(lease, owner, WatchAccess("local", False, lambda source: source == handle))
            result, = service.register(new_operation_id(), {"selector": "child", "handles": [handle]})
            return result, service

        record, service = await asyncio.to_thread(register)
        flow = StepDeliveryFlow(opened.store, wake_sink=wakes.append)
        dispatch = WatchDispatch(owner, lease, flow, service.access.permits)
        assert await dispatch.reconcile()
        assert flow.store.agent_notifications(pending_only=False) == []
        ctx = multiprocessing.get_context("spawn")
        synced, park = ctx.Event(), ctx.Event()
        proc = ctx.Process(target=_settle_without_hint, args=(home, owner, record, synced, park))
        proc.start()
        try:
            assert await asyncio.to_thread(synced.wait, hang_guard())
            proc.kill()
            await asyncio.to_thread(proc.join, hang_guard())
            assert proc.exitcode is not None and proc.exitcode < 0
        finally:
            if proc.is_alive():
                proc.kill()
            await asyncio.to_thread(proc.join, hang_guard())
            proc.close()
        assert wakes == []
        assert not await dispatch.reconcile()
        [accepted] = flow.store.agent_notifications(pending_only=False)
        assert accepted.data["result_id"] == record.watch_id
        assert wakes == ["notification"]
        await dispatch.reconcile()
        assert wakes == ["notification"]
    finally:
        opened.store.close()
        lease.close()
    reopened = await asyncio.to_thread(manager.open, sid)
    try:
        flow = StepDeliveryFlow(reopened.store, wake_sink=wakes.append)
        lease = await asyncio.to_thread(open_writer, home)
        try:
            assert not await WatchDispatch(owner, lease, flow, service.access.permits).reconcile()
        finally:
            lease.close()
        assert [row.id for row in reopened.store.agent_notifications(pending_only=False)] == [accepted.id]
    finally:
        reopened.store.close()
