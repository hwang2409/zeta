"""Exercise the receiver from the durable spool, without a fleet.send endpoint."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.branch_reads import (
    branch_entries,
    branch_messages,
    marker_view,
    resident_entries,
)
from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.processes import read_pty_until, reap_process
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_contract import ServeContract
from tests.test_fleet_presence import _PROMPT, _start_tui_pty, _wait_for_fleet_list
from zeta.attention_forks import create_discussion_fork
from zeta.attention_records import AttentionStore
from zeta.context_eviction.notification_lanes import is_notification_receipt
from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.context import ContextAssembler
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import NotificationInput
from zeta.core.store.eviction_view import stored_eviction_view
from zeta.core.store.notification_context import (
    NotificationContextRegistry,
    claimed_event,
)
from zeta.fleet import list_active_fleet_roots
from zeta.fleet.provenance import (
    FleetAttributionClaim,
    FleetExternalMessage,
    FleetIngress,
    FleetSendRequest,
    fleet_notification_data,
)
from zeta.fleet.spool import FleetSpoolError, accept_fleet_send, pending_fleet_sends
from zeta.protocol.harness_data import is_harness_notification
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.providers.completion import owned_completion
from zeta.providers.payload_common import provider_messages
from zeta.runtime.loop import AgentLoop, fleet_delivery
from zeta.session_incarnation import SessionOwner, current_owner
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH, advance
from zeta.tui.app import TUIApp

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
        await first.store.append_fork_async("before-fleet")
        assert [entry.id for entry in first.store.agent_notifications()] == [row.id]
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
        assert not third.schedule_notification_turn()
        await third.store.append_fork_async("before-fleet")
        assert not third.store.agent_notifications()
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
async def test_fleet_ack_on_sibling_cannot_strand_next_message(tmp_path, monkeypatch):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    # test-contract: seam scan the real spool only at the chosen transcript cuts.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 3600)
    session = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path, auto_project=False)
    sid = session.metadata.session_id
    owner = await asyncio.to_thread(current_owner, home, sid)
    assert owner is not None
    loop = None

    async def activate(opened):
        nonlocal loop
        backend = FakeBackend([ScriptedTurn(content=[TextContent("noted")])])
        loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty(), budget_home=home)
        loop.session_metadata = opened.metadata
        await loop.activate()
        return backend

    async def reopen():
        await loop.close()
        await asyncio.to_thread(loop.store.close)

        def open_active():
            opened = manager.open(sid)
            try:
                with opened.store.prompt_resume_lease() as should_compose:
                    assert should_compose
                return opened
            except BaseException:
                opened.store.close()
                raise

        return await activate(await asyncio.to_thread(open_active))

    async def deliver():
        async with asyncio.timeout(hang_guard(30)):
            return [event.data["event_id"] async for event in loop.run_notification_turn()
                    if "fleet" in event.data]

    try:
        await activate(session)
        session.store.append_checkpoint("earlier")
        address = loop.fleet_presence.address.to_wire()
        receiver = fleet_delivery._FleetReceiver(home, owner, loop.step_delivery)
        first = await asyncio.to_thread(accept_fleet_send, home, _request(address), ingress=FleetIngress.FLEET_CONTROLLER)
        await receiver.poll()
        a, = session.store.agent_notifications()
        x = (await loop.step_delivery.claim_request("idle_start")).staged
        assert x.notification_ids == (a.id,)
        loop.step_delivery.release_active()
        await session.store.append_fork_async("earlier")
        request = FleetSendRequest.from_wire({"target": address, "operation_id": "next", "text": "next message"})
        second = await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
        await receiver.poll()
        _, b = session.store.agent_notifications()
        y = (await loop.step_delivery.claim_request("idle_start")).staged
        loop.step_delivery.release_active()

        await reopen()
        retried = (await loop.step_delivery.claim_request("retry")).staged
        assert retried.notification_ids == y.notification_ids
        assert retried.notification_source == y.notification_source
        loop.step_delivery.release_active()
        await loop.store.switch_to_branch_async(x.notification_source[0])
        assert await deliver() == [first.event_id]
        settled_x = loop.store.active_branch_head_id()
        await loop.store.switch_to_branch_async(y.notification_source[0])

        backend = await reopen()
        assert [entry.id for entry in loop.store.agent_notifications()] == [b.id]
        assert await deliver() == [second.event_id], "physical ACK of A stranded B on the sibling branch"
        assert y.notification_ids == (a.id,)
        assert len(backend.calls) == 1
        messages, _ = backend.calls[0]
        notices = [item for msg in messages for item in msg.metadata.get("notifications", [])]
        assert [item["event_id"] for item in notices] == [second.event_id]
        assert notices[0]["fleet"]["authority"] == "information"
        await loop.store.switch_to_branch_async(settled_x)
        await reopen()
        assert not loop.store.agent_notifications()
        assert not loop.schedule_notification_turn()
        assembler = ContextAssembler(loop.store, token_budget=10_000)
        history = await assembler.assemble()
        assert [item["event_id"] for msg in history for item in msg.metadata.get("notifications", [])] == [first.event_id]
        assert not (await asyncio.to_thread(pending_fleet_sends, home, owner)).items
    finally:
        try:
            if loop is not None:
                try:
                    await loop.close()
                finally:
                    await asyncio.to_thread(loop.store.close)
        finally:
            await asyncio.to_thread(manager._storage_lease.close)
            if manager.project_registry is not None:
                await asyncio.to_thread(manager.project_registry._storage_lease.close)


_SEND_FROM_OTHER_PROCESS = """
import json
import sys
from pathlib import Path
from zeta.fleet.provenance import FleetIngress, FleetSendRequest
from zeta.fleet.spool import accept_fleet_send
request = FleetSendRequest.from_wire(json.loads(sys.argv[2]))
print(accept_fleet_send(Path(sys.argv[1]), request, ingress=FleetIngress.FLEET_CONTROLLER).event_id)
"""


@pytest.mark.asyncio
async def test_idle_receiver_skips_scans_until_the_spool_file_changes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    # test-contract: seam drive polls by hand; the resident receiver stays asleep.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 3600)
    session = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path, auto_project=False)
    loop = AgentLoop(FakeBackend([]), session.store, skill_catalog=SkillCatalog.empty(), budget_home=home)
    loop.session_metadata = session.metadata
    scans = []
    fail_next = []

    def counted(*args, **kwargs):
        scans.append(args)
        if fail_next:
            fail_next.pop()
            raise FleetSpoolError("simulated spool fault")
        return pending_fleet_sends(*args, **kwargs)

    try:
        await loop.activate()
        owner = await asyncio.to_thread(current_owner, home, session.store.session_id)
        receiver = fleet_delivery._FleetReceiver(home, owner, loop.step_delivery)
        # test-contract: seam count full scans through the module the receiver calls.
        monkeypatch.setattr(fleet_delivery, "pending_fleet_sends", counted)
        for _ in range(5):
            await receiver.poll()
        assert len(scans) == 1, f"idle receiver with no spool scanned {len(scans)} times in 5 polls"

        fail_next.append(True)
        # test-contract: seam move the backstop clock instead of waiting 60 s.
        receiver._full_at -= fleet_delivery._FLEET_FULL_POLL_SECONDS
        await receiver.poll()
        assert len(scans) == 2, "the backstop did not run a full scan"
        assert receiver.failed
        await receiver.poll()
        assert len(scans) == 3, "a failed scan was not retried on the next poll"
        assert not receiver.failed
        await receiver.poll()
        assert len(scans) == 3

        request = {"target": loop.fleet_presence.address.to_wire(), "operation_id": "op-other", "text": "from another process"}
        sent = []

        def scan_then_send(*args, **kwargs):
            # Another process commits a send after this scan read the spool.
            page = counted(*args, **kwargs)
            done = subprocess.run(
                [sys.executable, "-c", _SEND_FROM_OTHER_PROCESS, str(home), json.dumps(request)],
                capture_output=True, text=True, timeout=hang_guard(30), check=True,
            )
            sent.append(done.stdout.strip())
            return page

        with monkeypatch.context() as mp:
            # test-contract: seam commit a send from another process during a scan.
            mp.setattr(fleet_delivery, "pending_fleet_sends", scan_then_send)
            # test-contract: seam move the backstop clock instead of waiting 60 s.
            receiver._full_at -= fleet_delivery._FLEET_FULL_POLL_SECONDS
            await receiver.poll()
        assert len(scans) == 4
        assert not session.store.agent_notifications()
        await receiver.poll()
        assert len(scans) == 5, "a send committed during a scan did not trigger the next scan"
        assert [row.data["event_id"] for row in session.store.agent_notifications()] == sent
        # The send is still pending (not yet consumed), so each poll scans again.
        await receiver.poll()
        assert len(scans) == 6
    finally:
        try:
            await loop.close()
        finally:
            await asyncio.to_thread(session.store.close)
            await asyncio.to_thread(manager._storage_lease.close)
            if manager.project_registry is not None:
                await asyncio.to_thread(manager.project_registry._storage_lease.close)


def test_receiver_does_not_trust_a_spool_written_within_the_mtime_race_window(tmp_path):
    from zeta.fleet.spool import fleet_spool_file

    owner = SessionOwner("a" * 32, "b" * 32)
    receiver = fleet_delivery._FleetReceiver(tmp_path, owner, None)
    spool_file = fleet_spool_file(tmp_path, owner.source_session_id)
    assert receiver._signature() is None
    spool_file.parent.mkdir(parents=True)
    spool_file.write_bytes(b"x")
    # A later write in the same coarse clock tick could keep this exact mtime.
    assert receiver._signature() is fleet_delivery._UNKNOWN
    old = time.time_ns() - 2 * fleet_delivery._FLEET_RACY_NS
    os.utime(spool_file, ns=(old, old))
    info = spool_file.stat()
    assert receiver._signature() == (info.st_ino, info.st_size, old)


def _packed_receipts(context):
    return [m.content[0].text for m in context.messages if is_notification_receipt(m)]


@pytest.mark.asyncio
async def test_fleet_fresh_eviction_uses_receiving_lineage(tmp_path, monkeypatch):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    # test-contract: seam scan the real spool only at the chosen transcript cuts.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 3600)
    session = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path, auto_project=False)
    store = session.store
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), budget_home=home)
    loop.session_metadata = session.metadata
    try:
        await loop.activate()
        flow = loop.step_delivery
        address = loop.fleet_presence.address.to_wire()
        owner = await asyncio.to_thread(current_owner, home, store.session_id)
        receiver = fleet_delivery._FleetReceiver(home, owner, flow)

        async def admit(operation_id):
            request = FleetSendRequest.from_wire({"target": address, "operation_id": operation_id, "text": operation_id})
            await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
            await receiver.poll()
            row, = store.agent_notifications()
            return row.id

        async def stage(expected):
            assert (await flow.prepare_request("after_tools", [])).notification_ids == (expected,)

        async def deliver(expected):
            await stage(expected)
            await flow.acknowledge_active()
            await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent(f"consumed {expected}")]))

        async def fresh_eviction():
            assembler = ContextAssembler(store, token_budget=12_000)
            return _packed_receipts(await assembler.assemble_context(force=True, bypass_eviction_hysteresis=True))

        await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("old filler " * 9000)]))
        # B's raw row is shared. Y stages it but stops; sibling Z stages and ACKs it.
        b = await admit("shared-b")
        store.append_checkpoint("shared")
        await stage(b)
        flow.release_active()
        await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("after abandoned stage")]))
        y_head = store.active_branch_head_id()
        await store.append_fork_async("shared")
        await deliver(b)
        await store.switch_to_branch_async(y_head)
        assert not store.agent_notifications()
        assert await fresh_eviction() == [], "fresh eviction counted a stage that a sibling ACK abandoned"

        # A is admitted on Y and ACKed on W, whose ancestry lacks A's raw row.
        store.append_checkpoint("before-a")
        a = await admit("cross-a")
        await store.append_fork_async("before-a")
        await deliver(a)
        try:
            packed, = await fresh_eviction()
        except ConversationIntegrityError as exc:
            pytest.fail(f"fresh eviction could not join the root-owned fleet raw row: {exc}")
        assert "[notification nonlane] fleet_message=1 " in packed, packed
    finally:
        try:
            await loop.close()
        finally:
            await asyncio.to_thread(store.close)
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
        await ctrl.request("prompt", "send", {"text": "before fleet"})
        await await_or_fail(ctrl.event("agent_end"), what="initial user turn")
        history = await ctrl.request("before", "session_history", {"session_id": sid})
        anchor, = [row for row in history["result"]["messages"] if row["role"] == "user"]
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
        original = (await ctrl.request("tree", "session_tree", {"session_id": sid}))["result"]["branches"][0]["id"]
        fork = await ctrl.request("fork", "fork_message", {"session_id": sid, "message_id": anchor["id"]})
        assert "result" in fork, fork
        result = await ctrl.request("older", "session_history", {"session_id": sid})
        assert not any(message.get("notification", {}).get("kind") == "fleet_message" for message in result["result"]["messages"])
        switched = await ctrl.request("switch", "switch_branch", {"session_id": sid, "head_id": original})
        assert "result" in switched, switched
        restored = await ctrl.request("restored", "session_history", {"session_id": sid})
        assert restored["result"]["messages"] == rows

        # A queued burst must make progress in order: one live card and one
        # provider turn per receipt, without another user prompt or reconnect.
        burst = []
        for index in range(3):
            request = FleetSendRequest.from_wire({
                "target": address, "operation_id": f"burst-{index}", "text": f"burst message {index}",
            })
            burst.append(await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER))
        for receipt in burst:
            frames = (await await_or_fail(ctrl.event("agent_end", collect=True), what="fleet burst turn"))["events"]
            assert [frame["data"]["event_id"] for frame in frames if frame.get("event") == "fleet_message"] == [receipt.event_id]
    finally:
        try:
            if ctrl is not None:
                await ctrl.close()
        finally:
            await contract.close()


# A budget that fits the system prompt but not the staged fleet card: the wake
# fails with context_length_exceeded before any provider call.
_FAILING_BUDGET = 2_000


def _fleet_input(text: str) -> NotificationInput:
    data = fleet_notification_data(
        "fleet:" + "2" * 32, "op-failed-wake", FleetExternalMessage(FleetIngress.FLEET_CONTROLLER, text),
    )
    return NotificationInput("fleet_message", data, dedupe_key=data["event_id"])


@pytest.mark.asyncio
async def test_tui_failed_fleet_wake_renders_card(tmp_path):
    store = ConversationStore(tmp_path / "sessions")
    backend = FakeBackend([])
    loop = AgentLoop(
        backend, store, max_turns=3, skill_catalog=SkillCatalog.empty(),
        context_assembler=ContextAssembler(store, token_budget=_FAILING_BUDGET),
    )
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=False))
    stopped = asyncio.Event()
    # test-contract: seam system notices have no public publication event
    original = app._print_system

    def print_system(message: str) -> None:
        original(message)
        if "automatic retry stopped" in message:
            stopped.set()

    # test-contract: seam system notices have no public publication event
    app._print_system = print_system
    try:
        async with owned_app(app):
            await loop.step_delivery.produce(_fleet_input("failed wake probe"))
            # test-contract: seam notification wake has no public completion future
            app._submissions.wake()
            await await_or_fail(stopped.wait(), what="the failed wake stops its retry")
            assert backend.calls == [], "the wake failed before any provider call"
            screen = app.console.file.getvalue()
            assert screen.count("failed wake probe") == 1, f"the fleet card shows once on a failed wake:\n{screen}"
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.asyncio
async def test_failed_wake_card_is_not_repeated_when_retry_succeeds(tmp_path):
    store = ConversationStore(tmp_path)
    assembler = ContextAssembler(store, token_budget=_FAILING_BUDGET)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("noted")])])
    loop = AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty(), context_assembler=assembler)
    try:
        produced = await loop.step_delivery.produce(_fleet_input("retry probe"))
        failed = [event async for event in loop.run_notification_turn()]
        assert [event.data["notification_id"] for event in failed if event.type is StreamEventType.AGENT_NOTIFICATION] == [
            produced.entries[0].id
        ], "a wake that fails before the provider shows its card"
        assert any(event.type is StreamEventType.ERROR for event in failed)
        assembler.update_token_budget(200_000)
        retried = [event async for event in loop.run_notification_turn()]
        assert not any(event.type is StreamEventType.AGENT_NOTIFICATION for event in retried), "no second card on retry"
        assert len(backend.calls) == 1 and store.agent_notifications() == []
    finally:
        await loop.close()
        await asyncio.to_thread(store.close)


async def _failed_serve_fleet_wake(contract, home):
    ctrl = await contract.connect()
    await ctrl.request("hello", "hello", {"protocol_version": "1.2", "features": ["fleet_read_v1", "session_replay_seq"]})
    result = await ctrl.request("new", "new_session", {})
    sid = result["result"]["session"]["session_id"]
    listed = await _wait_for_fleet_list(ctrl, lambda page: any(item["session_id"] == sid for item in page["items"]), what="serve receiver")
    address = next(item["address"] for item in listed["items"] if item["session_id"] == sid)
    receipt = await asyncio.to_thread(accept_fleet_send, home, _request(address), ingress=FleetIngress.FLEET_CONTROLLER)
    frames = (await await_or_fail(ctrl.event("agent_end", collect=True), what="failed fleet wake"))["events"]
    return ctrl, receipt, frames


async def _serve_with_failing_budget(tmp_path):
    root = tmp_path / "serve"
    root.mkdir()
    home = root / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    return home, await ServeContract.start(root, "unix", settings=f"token_budget = {_FAILING_BUDGET}\n")


@pytest.mark.asyncio
async def test_serve_socket_failed_fleet_wake_publishes_card(tmp_path: Path):
    home, contract = await _serve_with_failing_budget(tmp_path)
    ctrl = None
    try:
        ctrl, receipt, frames = await _failed_serve_fleet_wake(contract, home)
        assert any(frame.get("event") == "error" for frame in frames), frames
        live = [frame["data"] for frame in frames if frame.get("event") == "fleet_message"]
        assert [card["event_id"] for card in live] == [receipt.event_id], frames
        assert live[0]["fleet"]["text"] == "status from remote spool"
    finally:
        try:
            if ctrl is not None:
                await ctrl.close()
        finally:
            await contract.close()


@pytest.mark.asyncio
async def test_serve_reconnect_does_not_rewake_stopped_notification(tmp_path: Path):
    home, contract = await _serve_with_failing_budget(tmp_path)
    ctrl = second = None
    try:
        ctrl, _receipt, frames = await _failed_serve_fleet_wake(contract, home)
        assert any(frame.get("event") == "error" for frame in frames), frames
        await ctrl.close()
        ctrl = None
        second = await contract.connect()
        await second.request("hello", "hello", {"protocol_version": "1.2", "features": ["fleet_read_v1", "session_replay_seq"]})
        # A wake started on attach would make this send busy, or end before it.
        reply = await second.request("after", "send", {"text": "after reconnect"})
        assert "result" in reply, f"the attach started a wake for the stopped notification: {reply}"
        frames = (await await_or_fail(second.event("agent_end", collect=True), what="user turn after reconnect"))["events"]
        wakes = [frame for frame in frames if frame.get("event") == "turn_start" and (frame.get("data") or {}).get("cause")]
        assert wakes == [], f"the attach re-woke the stopped notification: {wakes}"
        assert not any(frame.get("event") == "fleet_message" for frame in frames), "the card showed once already"
    finally:
        try:
            for client in (ctrl, second):
                if client is not None:
                    await client.close()
        finally:
            await contract.close()


class _RejectingBackend(OfflineBackend):
    """A provider that rejects every request with an error the retry policy does not repeat."""

    def __init__(self) -> None:
        self.calls = 0

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo(
            "invalid_request_error", "the model rejected the request", status_code=400, provider_error=True,
        ))


async def _frames_to_agent_end(client, what):
    """Events in arrival order up to the next agent_end."""
    frames = []
    while (frame := await await_or_fail(client.event(), what=what))["event"] != "agent_end":
        frames.append(frame)
    return frames


@pytest.mark.asyncio
async def test_serve_model_switch_rewakes_stopped_notification(tmp_path: Path):
    rejecting = _RejectingBackend()
    accepting = FakeBackend([ScriptedTurn(content=[TextContent("noted")])] * 2)

    def backends(provider, model, home):
        del provider, home
        return (accepting if model == "gpt-5.5" else rejecting), model or "gpt-5.4"

    server = replay_server(tmp_path, "unix", backends)
    client = None
    await await_or_fail(server.start(), what="start serve")
    try:
        client = await await_or_fail(connect_replay(server, "unix"), what="connect controller")
        await negotiate(client, replay=False, protocol_version="1.2")
        created = await client.request(2, "new_session", {})
        sid = created["result"]["session"]["session_id"]
        loop = server.controllers.attached().runtime.loop
        await loop.step_delivery.produce(_fleet_input("capacity probe"))
        failed = await _frames_to_agent_end(client, "the failed wake")
        assert any(frame["event"] == "error" for frame in failed) and rejecting.calls == 1, failed
        switched = await client.request(3, "set_settings", {"session_id": sid, "model": "gpt-5.5", "approval_mode": "ask"})
        assert "result" in switched, switched
        # A send after the switch shows whether the switch itself started a wake.
        await client.send(4, "send", {"text": "after switch"})
        frames = await _frames_to_agent_end(client, "the turn after the switch")
        starts = [frame for frame in frames if frame["event"] == "turn_start"]
        assert starts and (starts[0].get("data") or {}).get("cause"), (
            f"the model switch did not wake the stopped notification: {starts}"
        )
        sent = [block.text for message in accepting.calls[0][0] for block in message.content if isinstance(block, TextContent)]
        assert any("capacity probe" in text for text in sent), "the new model received the notification"
        assert loop.store.agent_notifications() == [], "the notification is delivered"
    finally:
        try:
            if client is not None:
                await client.close()
        finally:
            await await_or_fail(server.close(), what="close serve")


async def _pty_token(proc, master, token, output):
    await asyncio.to_thread(
        read_pty_until, master, token, process=proc, output=output, timeout=hang_guard(30),
    )


async def _kill_pty(proc, master, slave):
    try:
        if proc.poll() is None:
            proc.kill()
        await asyncio.to_thread(reap_process, proc, timeout=hang_guard())
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.asyncio
async def test_tui_pty_crash_recovers_pending_fleet_and_can_fork(tmp_path: Path):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    proc, master, slave = _start_tui_pty(home, tmp_path)
    try:
        output = bytearray()
        await _pty_token(proc, master, _PROMPT, output)
        os.write(master, b"/checkpoint before-fleet\r")
        await _pty_token(proc, master, b"checkpoint 'before-fleet' at seq", output)
        async with asyncio.timeout(hang_guard(30)):
            while not (roots := await asyncio.to_thread(list_active_fleet_roots, home)).items:
                await asyncio.sleep(0)
        root, = roots.items
        # The checkpoint row can print before the draft writer thread removes
        # the submitted command's saved draft; a crash in that gap would
        # restore the command into the resumed composer, so freeze only after
        # the draft is gone.
        draft = home / "sessions" / root.session_id / "draft"
        async with asyncio.timeout(hang_guard(30)):
            while await asyncio.to_thread(draft.exists):
                await asyncio.sleep(0)
        owner = await asyncio.to_thread(current_owner, home, root.session_id)
        assert owner is not None
        request = _request(root.address.to_wire())
        # Freeze the recipient before acceptance, then kill it without graceful
        # close. The exact-root lease stays live through the acceptance point.
        proc.send_signal(signal.SIGSTOP)
        receipt = await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
        pending = await asyncio.to_thread(pending_fleet_sends, home, owner)
        assert [item.receipt for item in pending.items] == [receipt]
    finally:
        await _kill_pty(proc, master, slave)
    assert proc.returncode == -signal.SIGKILL

    proc, master, slave = _start_tui_pty(home, tmp_path, "--resume", root.session_id)
    try:
        output = bytearray()
        for token in (b"external, information only", b"operator claim", request.text.encode()):
            await _pty_token(proc, master, token, output)
        # Exercise a real provider request even if the TUI is still loading
        # its startup view when the recovered background card first renders.
        os.write(master, b"confirm restart\r")
        await _pty_token(proc, master, b"you said: confirm restart", output)
        async with asyncio.timeout(hang_guard(30)):
            while (await asyncio.to_thread(pending_fleet_sends, home, owner)).items:
                # test-contract: latency exercise the real receiver's spool ack poll.
                await asyncio.sleep(0.05)
        os.write(master, b"/fork before-fleet\r")
        await _pty_token(proc, master, b"forked to checkpoint 'before-fleet'", output)
        assert await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER) == receipt
    finally:
        await _kill_pty(proc, master, slave)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_fleet", [True, False], ids=["fleet-and-child", "child-only"])
async def test_discussion_copy_keeps_settled_fleet_and_child_run_history(tmp_path, monkeypatch, with_fleet):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "Demo")
    source = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path, project_id=project.project_id,
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("noted")]) for _ in range(1 + with_fleet)])
    loop = AgentLoop(backend, source.store, skill_catalog=SkillCatalog.empty(), budget_home=home)
    loop.session_metadata = source.metadata
    # test-contract: seam drive the real spool scan at an exact transcript cut.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 3600)
    sid = source.metadata.session_id
    try:
        await loop.activate()
        address = loop.fleet_presence.address.to_wire()
        owner = await asyncio.to_thread(current_owner, home, sid)
        receiver = fleet_delivery._FleetReceiver(home, owner, loop.step_delivery)
        if with_fleet:
            first = await asyncio.to_thread(
                accept_fleet_send, home, _request(address), ingress=FleetIngress.FLEET_CONTROLLER,
            )
            await receiver.poll()
            async with asyncio.timeout(hang_guard(30)):
                async for _ in loop.run_notification_turn():
                    pass
        async def record_completion(index):
            run_id = f"{sid}:{index}"
            started = await source.store.append_child_run_started_async(run_id, None, "worker", "task", "now")
            registry = NotificationContextRegistry(source.store)
            registered = await registry.register({
                "session_id": sid, "work": {"kind": "child_run", "id": run_id},
                "correlation_key": "worker-finished", "context": {"data": "source-only context"},
            })
            assert registered["accepted"]
            child, created = await source.store.append_agent_notification_if_absent_async({
                **notification_payloads()["agent_completion"],
                "child_instance_id": run_id, "child_session_path": str(source.store.session_dir / f"agents/{index}"),
            })
            assert created
            return started, child

        started, child = await record_completion(1)
        run_id = started.data["run_id"]
        async with asyncio.timeout(hang_guard(30)):
            async for _ in loop.run_notification_turn():
                pass
        assert not source.store.agent_notifications()
        child_input = next(message for message in backend.calls[-1][0] if claimed_event(message))
        child_stage = next(row for row in branch_entries(source.store) if row.type == "message"
                           and claimed_event(Message.from_dict(row.data["message"])))
        assert claimed_event(child_input) == {"items": [{
            "correlation_key": "worker-finished", "work": {"kind": "child_run", "id": run_id},
        }]}
        # Exercise a compressed view and its delta: both can contain the source
        # provider frame even when the transcript row is safely projected.
        view = [{"seq": child_stage.seq, "message": child_stage.data["message"]}]
        replaces = []
        for _ in range(2):
            stored = stored_eviction_view(view, replaces, branch_entries(source.store))
            assert stored.view_base == (replaces[0] if replaces else None)
            marker_id = source.store.commit_compaction_marker(
                "evicted child update", child_stage.seq, child_stage.seq,
                replaces=replaces, expected_parent_id=source.store.active_branch_head_id(),
                kind="evict", stored_view=stored,
            )
            replaces = [marker_id]
        source.store.append_checkpoint("discussion-base")
        await source.store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("sibling-only input")]))
        source.store.append_fork("discussion-base")
        pending_ids = []
        if with_fleet:
            request = FleetSendRequest.from_wire({"target": address, "operation_id": "still-pending", "text": "not inherited"})
            receipt = await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
            await receiver.poll()
            pending, = source.store.agent_notifications()
            assert pending.data["event_id"] == receipt.event_id
            pending_ids.append(pending.id)
            pending_claim = await loop.step_delivery.claim_request("after_tools")
            assert pending_claim.staged.notification_ids
            loop.step_delivery.release_active()
        _, pending_child = await record_completion(2)
        pending_ids.append(pending_child.id)
        staged_child = (await loop.step_delivery.claim_request("after_tools")).staged
        assert staged_child.notification_ids == (pending_child.id,)
        assert claimed_event(staged_child.notification_message)
        loop.step_delivery.release_active()
        compacted = await source.store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("old compacted input")]))
        await source.store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("retained newer input")]))
        source.store.append_compaction_marker("digest", compacted.seq, compacted.seq)
        anchor = await source.store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("Need a choice")]))
        record = await asyncio.to_thread(
            AttentionStore(source.store.session_dir, writer_epoch=WRITER_EPOCH).request,
            session_id=sid, project_id=project.project_id, entry_id=anchor.id, entry_seq=anchor.seq,
            title="Pick one", why="Decide how to continue",
        )
        try:
            fork_id = await asyncio.to_thread(create_discussion_fork, home, sid, record.id)
        except ConversationIntegrityError as exc:
            pytest.fail(f"discussion could not reopen settled history without source authority: {exc}")
        fork = await asyncio.to_thread(manager.open, fork_id)
        try:
            assert not fork.store.agent_notifications(), "discussion inherited the source root's live delivery"
            assembler = ContextAssembler(fork.store, token_budget=10_000, retained_tail=8)
            messages = await assembler.assemble()
            texts = [block.text for msg in messages for block in msg.content if isinstance(block, TextContent)]
            assert "retained newer input" in texts, "fork compaction hid newer input outside the source range"
            assert "old compacted input" not in texts, "fork compaction exposed compacted input"
            notices = [msg for msg in branch_messages(fork.store) if msg.metadata.get("zeta_event") == "agent_notifications"]
            delivered = [item for msg in notices for item in msg.metadata["notifications"]]
            child_result, = [item for item in delivered if item["kind"] == "agent_completion"]
            assert child_result == child_input.metadata["notifications"][0]
            assert child_result["child_instance_id"] == run_id
            assert not any(claimed_event(msg) for msg in notices)
            assert not any("source-only context" in text for text in texts)
            assert not any(message.metadata.get("eviction_view_invalid") for message in messages)
            retained, = [item for message in messages for item in message.metadata.get("notifications", [])
                         if item["kind"] == "agent_completion"]
            assert retained == child_result
            if with_fleet:
                fleet, = [item for item in delivered if item["kind"] == "fleet_message"]
                assert fleet["event_id"] == first.event_id
                assert fleet["fleet"]["authority"] == "information"
            assert not fork.store.delivery_fold.fleet_notifications
            original_rows = resident_entries(source.store)
            copied = resident_entries(fork.store)[:len(original_rows)]
            assert [(row.id, row.seq, row.parent_id) for row in copied] == [
                (row.id, row.seq, row.parent_id) for row in original_rows
            ]
            assert not any(row.type == "notification_context_registered" for row in copied)
            # The start and the completion are historical facts, not fork-owned work.
            assert next(row for row in copied if row.id == started.id) == started
            assert next(row for row in copied if row.id == child.id) == child
            assert not any(
                block.text == "sibling-only input"
                for msg in branch_messages(fork.store) for block in msg.content if isinstance(block, TextContent)
            )
            assert [entry.id for entry in source.store.agent_notifications()] == pending_ids
        finally:
            await asyncio.to_thread(fork.store.close)
    finally:
        await loop.close()
        await asyncio.to_thread(source.store.close)
        await asyncio.to_thread(manager.project_registry._storage_lease.close)
        await asyncio.to_thread(manager._storage_lease.close)


def _notice_texts(context):
    return [block.text for msg in provider_messages(context.messages) for block in msg.content
            if isinstance(block, TextContent) and block.text.startswith("[zeta] context eviction: ")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("view", "with_fleet", "task_anchor"), [
    pytest.param("full", False, False, id="full-child-only"),
    pytest.param("delta", False, False, id="delta-child-only"),
    pytest.param("delta", True, False, id="delta-fleet-and-child"),
    pytest.param("full", True, True, id="full-retained-task-anchor"),
    pytest.param("delta", True, True, id="delta-retained-task-anchor"),
])
async def test_discussion_fresh_eviction_keeps_packed_notification_history(tmp_path, monkeypatch, view, with_fleet, task_anchor):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "Demo")
    source = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path, project_id=project.project_id,
    )
    store = source.store
    backend = FakeBackend([ScriptedTurn(content=[TextContent("noted")]) for _ in range(1 + with_fleet + task_anchor)])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), budget_home=home)
    loop.session_metadata = source.metadata
    # test-contract: seam drive the real spool scan at an exact transcript cut.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 3600)
    sid = source.metadata.session_id
    try:
        await loop.activate()
        await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("old filler " * 9000)]))
        if task_anchor:
            await loop.step_delivery.produce(NotificationInput(
                "task_exit", notification_payloads()["task_exited"], dedupe_key="task-1",
            ))
            async with asyncio.timeout(hang_guard(30)):
                async for _ in loop.run_notification_turn():
                    pass
            task_receipt, = [row for row in branch_entries(store) if row.type == "message"
                             and row.data["message"].get("metadata", {}).get("zeta_event") == "agent_notifications"]
        if with_fleet:
            owner = await asyncio.to_thread(current_owner, home, sid)
            receiver = fleet_delivery._FleetReceiver(home, owner, loop.step_delivery)
            address = loop.fleet_presence.address.to_wire()
            await asyncio.to_thread(accept_fleet_send, home, _request(address), ingress=FleetIngress.FLEET_CONTROLLER)
            await receiver.poll()
            async with asyncio.timeout(hang_guard(30)):
                async for _ in loop.run_notification_turn():
                    pass
        run_id = f"{sid}:1"
        await store.append_child_run_started_async(run_id, None, "worker", "task", "now")
        registered = await NotificationContextRegistry(store).register({
            "session_id": sid, "work": {"kind": "child_run", "id": run_id},
            "correlation_key": "worker-finished", "context": {"data": "source-only context"},
        })
        assert registered["accepted"]
        await store.append_agent_notification_if_absent_async({
            **notification_payloads()["agent_completion"],
            "child_instance_id": run_id, "child_session_path": str(store.session_dir / "agents/1"),
        })
        async with asyncio.timeout(hang_guard(30)):
            async for _ in loop.run_notification_turn():
                pass
        assert not store.agent_notifications()
        # Production fresh evictions pack the settled child-run receipt; a second
        # pass stores the same pack by reference in a delta view.
        packs = []
        for _ in range(1 if view == "full" else 2):
            await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("later filler " * 900)]))
            packs.append(_packed_receipts(await ContextAssembler(store, token_budget=12_000).assemble_context(
                force=True, bypass_eviction_hysteresis=True,
            )))
        packed, = packs[-1]
        assert f"[notification lane {run_id}]" in packed
        assert ("fleet_message=1" in packed) == with_fleet
        marker = store.latest_compaction_marker()
        assert "view_zlib" in marker.data and ("view_base" in marker.data) == (view == "delta")
        if task_anchor:
            assert "task_exited=1" in packed
            packed_item, = [item for item in marker_view(store, marker)
                            if is_notification_receipt(Message.from_dict(item["message"]))]
            assert packed_item["seq"] == task_receipt.seq
        anchor = await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("Need a choice")]))
        record = await asyncio.to_thread(
            AttentionStore(store.session_dir, writer_epoch=WRITER_EPOCH).request,
            session_id=sid, project_id=project.project_id, entry_id=anchor.id, entry_seq=anchor.seq,
            title="Pick one", why="Decide how to continue",
        )
        fork_id = await asyncio.to_thread(create_discussion_fork, home, sid, record.id)
        fork = await asyncio.to_thread(manager.open, fork_id)
        try:
            assembler = ContextAssembler(fork.store, token_budget=12_000)
            inherited = f"[zeta] context eviction: {packed}"
            initial_marker = fork.store.latest_compaction_marker()
            direct = await assembler.assemble_context()
            assert _notice_texts(direct).count(inherited) == 1
            if task_anchor:
                assert any(row.id == task_receipt.id and row.seq == task_receipt.seq
                           for row in branch_entries(fork.store))

            live_run_id = f"{fork_id}:1"
            await fork.store.append_child_run_started_async(live_run_id, None, "live worker", "task", "now")
            await fork.store.append_agent_notification_if_absent_async({
                **notification_payloads()["agent_completion"],
                "child_instance_id": live_run_id, "child_session_path": str(fork.store.session_dir / "agents/1"),
            })
            live_loop = AgentLoop(FakeBackend([ScriptedTurn(content=[TextContent("noted")])]), fork.store,
                                  skill_catalog=SkillCatalog.empty(), budget_home=home)
            live_loop.session_metadata = fork.metadata
            try:
                await live_loop.activate()
                async with asyncio.timeout(hang_guard(30)):
                    async for _ in live_loop.run_notification_turn():
                        pass
            finally:
                await live_loop.close()

            previous = initial_marker
            for _ in range(2):
                await fork.store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("fork filler " * 900)]))
                context = await assembler.assemble_context(force=True, bypass_eviction_hysteresis=True)
                fresh = fork.store.latest_compaction_marker()
                assert fresh.id != previous.id, "the fork did not run a fresh eviction"
                previous = fresh
                notices = _notice_texts(context)
                assert notices.count(inherited) == 1, "fresh eviction must keep inherited notification history exactly once"
                live, = _packed_receipts(context)
                assert f"[notification lane {live_run_id}] agent_completion=1" in live
                assert run_id not in live and "fleet_message=" not in live and "task_exited=" not in live
                assert all("source-only context" not in text for text in notices)
                assert not fork.store.agent_notifications()
                assert not fork.store.delivery_fold.fleet_notifications
        finally:
            await asyncio.to_thread(fork.store.close)
    finally:
        await loop.close()
        await asyncio.to_thread(store.close)
        await asyncio.to_thread(manager.project_registry._storage_lease.close)
        await asyncio.to_thread(manager._storage_lease.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["before_write", "after_write", "fatal"])
async def test_fleet_receiver_handles_transcript_fault(tmp_path, monkeypatch, fault):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path, auto_project=False)
    loop = AgentLoop(FakeBackend([ScriptedTurn(content=[TextContent("noted")])]), opened.store, skill_catalog=SkillCatalog.empty(), budget_home=home)
    loop.session_metadata = opened.metadata
    # test-contract: seam shorten the polling clock; exercise the real spool and writer.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 0.01)
    try:
        await loop.activate()
        original = type(opened.store)._write_line
        failed = asyncio.Event()
        wake = asyncio.Event()
        owner_loop = asyncio.get_running_loop()

        attempted = False

        def write(store, line):
            nonlocal attempted
            if store.session_id != opened.store.session_id or b'"fleet_message"' not in line or attempted:
                return original(store, line)
            attempted = True
            owner_loop.call_soon_threadsafe(failed.set)
            if fault == "fatal":
                        raise ConversationIntegrityError("irrecoverable transcript integrity failure")
            if fault == "after_write":
                original(store, line)
            raise OSError("transient transcript append failure")

        # test-contract: seam fault the durable writer, not the resident reader.
        monkeypatch.setattr(type(opened.store), "_write_line", write)
        loop.set_background_wake_callback(wake.set)
        receipt = await asyncio.to_thread(accept_fleet_send, home, _request(loop.fleet_presence.address.to_wire()), ingress=FleetIngress.FLEET_CONTROLLER)
        await await_or_fail(failed.wait(), what="attempted transcript write")
        if fault == "fatal":
            await await_or_fail(loop._fleet_receiver_task, what="receiver shutdown")
            assert loop.fleet_presence is None, "stopped receiver is still accepting sends"
            assert not (await asyncio.to_thread(list_active_fleet_roots, home)).items
            return
        # Race the wake against receiver exit, so loss of the poll task fails
        # at the behavior assertion rather than waiting for a timeout.
        loop._fleet_receiver_task.add_done_callback(lambda _: wake.set())
        await await_or_fail(wake.wait(), what="delivery on next poll or receiver exit")
        assert not loop._fleet_receiver_task.done(), "transient transcript write stopped the receiver"
        async with asyncio.timeout(hang_guard(30)):
            events = [event async for event in loop.run_notification_turn()]
        assert sum(event.data.get("event_id") == receipt.event_id for event in events) == 1
        assert [entry.data["event_id"] for entry in opened.store.agent_notifications(pending_only=False)] == [receipt.event_id]
    finally:
        await loop.close()
        await asyncio.to_thread(opened.store.close)
        await asyncio.to_thread(manager.project_registry._storage_lease.close)
        await asyncio.to_thread(manager._storage_lease.close)
