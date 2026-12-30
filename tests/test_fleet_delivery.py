"""Exercise the receiver from the durable spool, without a fleet.send endpoint."""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import read_pty_until, reap_process
from tests.support.serve_contract import ServeContract
from tests.test_fleet_presence import _PROMPT, _start_tui_pty, _wait_for_fleet_list
from zeta.core.session import SessionManager
from zeta.fleet import list_active_fleet_roots
from zeta.fleet.provenance import FleetAttributionClaim, FleetIngress, FleetSendRequest
from zeta.fleet.spool import FleetSpoolError, accept_fleet_send, pending_fleet_sends
from zeta.protocol.harness_data import is_harness_notification
from zeta.protocol.types import MessageRole, TextContent
from zeta.runtime.loop import AgentLoop, fleet_delivery
from zeta.session_incarnation import current_owner
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH, advance

pytestmark = pytest.mark.platform


def _request(address):
    return FleetSendRequest.from_wire({
        "target": address, "operation_id": "op-external", "text": "status from remote spool",
        "on_behalf_of": FleetAttributionClaim("operator claim").to_wire(),
    })


@pytest.mark.asyncio
async def test_receiver_recovers_pending_then_committed_without_second_admission(tmp_path, monkeypatch):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    # test-contract: seam shorten the poll clock, keeping the real spool and writer.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 0.01)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path, auto_project=False)
    sid = opened.metadata.session_id
    owner = await asyncio.to_thread(current_owner, home, sid)
    assert owner is not None
    live = []

    async def activate(session, backend):
        loop = AgentLoop(backend, session.store, skill_catalog=SkillCatalog.empty(), budget_home=home)
        loop.session_metadata = session.metadata
        live.append(loop)
        await loop.activate()
        return loop

    def reopen_active():
        session = manager.open(sid)
        try:
            # The frontend normally promotes this lease after prompt composition.
            with session.store.prompt_resume_lease() as should_compose:
                assert should_compose
        except BaseException:
            session.store.close()
            raise
        return session

    async def close_latest():
        loop = live.pop()
        try:
            await loop.close()
        finally:
            await asyncio.to_thread(loop.store.close)

    try:
        first = await activate(opened, FakeBackend([]))
        assert first.fleet_presence is not None
        assert first.fleet_presence.project_id is None
        assert "inbox" not in first.tool_registry.registered_names
        wake = asyncio.Event()
        first.set_background_wake_callback(wake.set)
        first.store.append_checkpoint("before-fleet")
        # Account holds prevent dispatch, not admission to the transcript.
        until = datetime.now(UTC) + timedelta(hours=1)
        with monkeypatch.context() as mp:
            # test-contract: seam inject a held account without a provider or credentials.
            mp.setattr(type(first._notification_hold), "_held_until", staticmethod(lambda _: until))
            request = _request(first.fleet_presence.address.to_wire())
            receipt = await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
            await await_or_fail(wake.wait(), what="fleet poll on held root")
            assert not first.schedule_notification_turn()
        row, = first.store.agent_notifications()
        assert row.data["event_id"] == receipt.event_id
        with pytest.raises(ValueError, match="last fleet delivery change"):
            await first.store.append_fork_async("before-fleet")
        assert (await asyncio.to_thread(pending_fleet_sends, home, owner)).items[0].receipt == receipt
        await close_latest()

        # Load the same pending ID at startup (new activation, same incarnation).
        second_opened = await asyncio.to_thread(reopen_active)
        backend = FakeBackend([ScriptedTurn(content=[TextContent("noted")])])
        spool_ack_attempted = asyncio.Event()
        owner_loop = asyncio.get_running_loop()

        def fail_spool_ack(*_args, **_kwargs):
            owner_loop.call_soon_threadsafe(spool_ack_attempted.set)
            raise FleetSpoolError("simulated death before spool settlement")

        with monkeypatch.context() as mp:
            mp.setattr(fleet_delivery, "acknowledge_fleet_send", fail_spool_ack)
            second = await activate(second_opened, backend)
            assert second.fleet_presence.address != request.target
            assert [entry.id for entry in second.store.agent_notifications()] == [row.id]
            async with asyncio.timeout(hang_guard(30)):
                events = [event async for event in second.run_notification_turn()]
            shown = [event.data for event in events if event.data.get("event_id") == receipt.event_id]
            assert len(shown) == 1
            assert shown[0]["fleet"]["on_behalf_of"] == {"label": "operator claim"}
            messages, _ = backend.calls[0]
            assert not any(message.role is MessageRole.USER for message in messages)
            notice, = [message for message in messages if message.metadata.get("zeta_event") == "agent_notifications"]
            assert is_harness_notification(notice)
            body, = notice.metadata["notifications"]
            assert body["fleet"]["authority"] == "information"
            assert body["fleet"]["author"] == "external"
            assert body["event_id"] == receipt.event_id
            await await_or_fail(spool_ack_attempted.wait(), what="ack after commit")
            assert not second.store.agent_notifications()
            assert (await asyncio.to_thread(pending_fleet_sends, home, owner)).items
            await close_latest()

        third = await activate(await asyncio.to_thread(reopen_active), FakeBackend([]))
        assert not (await asyncio.to_thread(pending_fleet_sends, home, owner)).items
        assert [entry.id for entry in third.store.agent_notifications(pending_only=False)] == [row.id]
        assert not third.schedule_notification_turn()
        with pytest.raises(ValueError, match="last fleet delivery change"):
            await third.store.append_fork_async("before-fleet")
        third.store.append_checkpoint("after-fleet")
        await third.store.append_fork_async("after-fleet")
        assert await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER) == receipt
    finally:
        while live:
            await close_latest()
        await asyncio.to_thread(manager._storage_lease.close)
        if manager.project_registry is not None:
            await asyncio.to_thread(manager.project_registry._storage_lease.close)


@pytest.mark.asyncio
async def test_serve_socket_fleet_delivery_live_and_history(tmp_path: Path):
    root = tmp_path / "serve"
    root.mkdir()
    home = root / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    contract = await ServeContract.start(root, "unix")
    ctrl = None
    try:
        ctrl = await contract.connect()
        await ctrl.request("hello", "hello", {"protocol_version": "1.2", "features": ["fleet_read_v1", "session_replay_seq"]})
        result = await ctrl.request("new", "new_session", {})
        sid = result["result"]["session"]["session_id"]
        listed = await _wait_for_fleet_list(ctrl, lambda page: any(item["session_id"] == sid for item in page["items"]), what="serve receiver")
        address = next(item["address"] for item in listed["items"] if item["session_id"] == sid)
        request = _request(address)
        receipt = await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
        assert await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER) == receipt
        frames = (await await_or_fail(ctrl.event("agent_end", collect=True), what="fleet notification turn"))["events"]
        live, = [frame["data"] for frame in frames if frame.get("event") == "fleet_message"]
        assert live["event_id"] == receipt.event_id
        assert live["fleet"] == {
            "origin": "fleet", "author": "external", "authority": "information", "from": "fleet_controller",
            "text": request.text, "on_behalf_of": {"label": "operator claim"},
        }
        assert not any(frame.get("event") == "user_message" for frame in frames)
        result = await ctrl.request("history", "session_history", {"session_id": sid})
        rows = result["result"]["messages"]
        row, = [message for message in rows if message.get("notification", {}).get("kind") == "fleet_message"]
        assert row["role"] == "system"
        assert row["id"] == live["notification_id"]
        assert row["notification"]["fleet"] == live["fleet"]
        assert all(message["role"] != "user" for message in rows)
    finally:
        try:
            if ctrl is not None:
                await ctrl.close()
        finally:
            await contract.close()


@pytest.mark.asyncio
async def test_tui_pty_renders_fleet_provenance(tmp_path: Path):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    proc, master, slave = _start_tui_pty(home, tmp_path)
    try:
        output = bytearray()
        await asyncio.to_thread(read_pty_until, master, _PROMPT, process=proc, output=output, timeout=hang_guard(60))
        async with asyncio.timeout(hang_guard(30)):
            while not (roots := await asyncio.to_thread(list_active_fleet_roots, home)).items:
                await asyncio.sleep(0)
        request = _request(roots.items[0].address.to_wire())
        await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
        for token in (b"external, information only", b"operator claim", request.text.encode()):
            await asyncio.to_thread(read_pty_until, master, token, process=proc, output=output, timeout=hang_guard(30))
    finally:
        try:
            if proc.poll() is None:
                proc.kill()
            await asyncio.to_thread(reap_process, proc, timeout=hang_guard())
        finally:
            os.close(master)
            os.close(slave)
