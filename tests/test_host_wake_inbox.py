"""Inbox pollers on the host wake channel, through real activation (ZETA-625, S1)."""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.test_resident_execution import (
    _hex_id,
    _make_backend_builder,
    _MutableClock,
    _publish_relay_inbox_message,
)
from tests.test_resident_lifecycle import (
    _create_resident_fixture_async,
    _enroll_relay,
    _RelayWire,
    _write_account,
)
from zeta import host_wake
from zeta._unix_permissions import private_temp_parent
from zeta.core.store import ConversationStore
from zeta.host_wake import PollPace
from zeta.project_inbox import InboxDeliveryPendingError, ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.resident import ResidentSession
from zeta.resident import _execution as resident_execution
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop import project_inbox as inbox_loop
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry

pytestmark = pytest.mark.platform

_SEND = """
import sys
from pathlib import Path
from zeta import host_wake
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry

home, project, title, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
if mode == "no-wake":
    host_wake.wake_hosts = lambda *_args: None  # an old-build writer
registry = ProjectRegistry(home / "projects")
try:
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    if mode == "reply":
        project, original = project.split(":")
        print(inbox.send_user(
            from_project=project, from_session="e" * 32, to_project=sys.argv[5],
            kind="reply", title=title, body="answer", in_reply_to=original,
        ))
    else:
        print(inbox.send_user(
            from_project=project, from_session="f" * 32, to_project=project,
            kind="info", title=title, body="b",
        ))
finally:
    registry._storage_lease.close()
"""

_PUBLISH_ASSIGNMENT = """
import sys
from pathlib import Path
from tests.test_resident_execution import _publish_relay_inbox_message

home, project, session, relay, message_id = sys.argv[1:6]
assert _publish_relay_inbox_message(Path(home), project, session, relay, message_id=message_id) == "imported"
"""


@pytest.fixture
def short_parent() -> Iterator[Path]:
    parent = Path(tempfile.mkdtemp(prefix="zw", dir=private_temp_parent()))
    try:
        yield parent
    finally:
        shutil.rmtree(parent, ignore_errors=True)


async def _subprocess(*args: str) -> str:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", *args, stdout=asyncio.subprocess.PIPE,
    )
    out, _ = await await_or_fail(process.communicate(), what="writer process")
    assert process.returncode == 0
    return out.decode().strip()


async def _send(home: Path, project_id: str, title: str, mode: str = "wake") -> str:
    return await _subprocess(_SEND, str(home), project_id, title, mode)


@dataclass
class _Root:
    loop: AgentLoop
    registry: ProjectRegistry
    project_id: str


@asynccontextmanager
async def _root(home: Path, monkeypatch: pytest.MonkeyPatch, *, fast: float) -> AsyncIterator[_Root]:
    # test-contract: seam both inbox periods follow the fast constant; 3600 s makes delivery prove the wake
    monkeypatch.setattr(inbox_loop, "_INBOX_POLL_SECONDS", fast)
    home.parent.mkdir(parents=True, exist_ok=True)
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    store = ConversationStore(home / "sessions")
    loop = None
    try:
        project = await asyncio.to_thread(registry.create_project, "root", "wake", str(home))
        tools = ToolRegistry(
            home, skill_catalog=SkillCatalog.empty(), project_registry=registry,
            project_id=project.project_id, inbox_enabled=True,
        )
        loop = AgentLoop(FakeBackend([]), store, registry=tools, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        yield _Root(loop, registry, project.project_id)
    finally:
        if loop is not None:
            await loop.close()
        store.close()
        await asyncio.to_thread(registry._storage_lease.close)


def _delivered_ids(loop: Any) -> set[str]:
    return {
        message_id
        for notice in loop.store.agent_notifications()
        for message_id in notice.data.get("message_ids") or ()
    }


async def _until_delivered(loop: Any, message_id: str, what: str) -> None:
    async def wait() -> None:
        while message_id not in _delivered_ids(loop):
            done = loop._project_inbox_poll_done
            done.clear()
            await asyncio.wait_for(done.wait(), hang_guard())

    await await_or_fail(wait(), what=what)


async def _next_pass(loop: Any, what: str) -> None:
    done = loop._project_inbox_poll_done
    done.clear()
    await await_or_fail(done.wait(), what=what)


@pytest.mark.asyncio
async def test_a_cross_process_send_wakes_the_root_poller(short_parent, monkeypatch) -> None:
    home = short_parent / "h"
    async with _root(home, monkeypatch, fast=3600) as root:
        loop = root.loop
        await loop.activate()
        assert loop._project_inbox_wake.live
        message_id = await _send(home, root.project_id, "cross process")
        await _until_delivered(loop, message_id, "woken inbox delivery")


@pytest.mark.asyncio
async def test_without_a_live_channel_the_fast_poll_still_delivers(tmp_path, monkeypatch) -> None:
    home = tmp_path / ("n" * 110) / "h"
    async with _root(home, monkeypatch, fast=0.01) as root:
        loop = root.loop
        await loop.activate()
        assert not loop._project_inbox_wake.live
        message_id = await _send(home, root.project_id, "polled")
        await _until_delivered(loop, message_id, "polled inbox delivery")


@pytest.mark.asyncio
async def test_a_find_no_wake_announced_holds_the_fast_period(short_parent, monkeypatch) -> None:
    home = short_parent / "h"
    async with _root(home, monkeypatch, fast=0.01) as root:
        loop = root.loop
        await loop.activate()
        sub = loop._project_inbox_wake
        assert sub.live
        message_id = await _send(home, root.project_id, "old build", "no-wake")
        await _until_delivered(loop, message_id, "unannounced delivery")
        assert loop._inbox_pace.hold_until > 0
        await _next_pass(loop, "a clean pass after the find")
        assert loop._inbox_pace.period(sub) == 0.01


@pytest.mark.asyncio
async def test_a_pending_intent_wakes_its_sender_and_the_recovery_starts_no_hold(
    short_parent, monkeypatch
) -> None:
    home = short_parent / "h"
    async with _root(home, monkeypatch, fast=0.01) as root:
        loop = root.loop
        await loop.activate()
        assert loop._project_inbox_wake.live
        target = await asyncio.to_thread(root.registry.create_project, "target", "wake")
        inbox = loop._inbox_scanner.inbox
        real_publish = ProjectInbox._publish_outgoing
        failed: list[bool] = []

        def fail_once(self, *args: Any) -> Any:
            if not failed:
                failed.append(True)
                raise OSError("recipient unavailable")
            return real_publish(self, *args)

        # test-contract: seam the first recipient publish fails after the durable intent landed
        monkeypatch.setattr(ProjectInbox, "_publish_outgoing", fail_once)
        real_wake = host_wake.wake_hosts
        # test-contract: seam the intent's own wake is lost, so a timeout pass runs the recovery
        monkeypatch.setattr(host_wake, "wake_hosts", lambda *_args: None)
        with pytest.raises(InboxDeliveryPendingError):
            await asyncio.to_thread(
                inbox.send_agent,
                from_project=root.project_id, from_session=loop.store.session_id,
                to_project=target.project_id, kind="info", title="pending", body="b",
            )
        monkeypatch.setattr(host_wake, "wake_hosts", real_wake)

        async def recovered() -> None:
            while not (await asyncio.to_thread(inbox.list, target.project_id))["new"]:
                await _next_pass(loop, "recovery pass")

        await await_or_fail(recovered(), what="durable intent recovery")
        # The recovery's own publish woke this process before the pass ended: no hold.
        assert loop._inbox_pace.hold_until == 0


@pytest.mark.asyncio
async def test_a_pending_intent_wake_reaches_the_sender_without_a_tick(short_parent, monkeypatch) -> None:
    home = short_parent / "h"
    async with _root(home, monkeypatch, fast=3600) as root:
        loop = root.loop
        await loop.activate()
        target = await asyncio.to_thread(root.registry.create_project, "target", "wake")
        inbox = loop._inbox_scanner.inbox
        real_publish = ProjectInbox._publish_outgoing
        failed: list[bool] = []

        def fail_once(self, *args: Any) -> Any:
            if not failed:
                failed.append(True)
                raise OSError("recipient unavailable")
            return real_publish(self, *args)

        # test-contract: seam the first recipient publish fails after the durable intent landed
        monkeypatch.setattr(ProjectInbox, "_publish_outgoing", fail_once)
        with pytest.raises(InboxDeliveryPendingError):
            await asyncio.to_thread(
                inbox.send_agent,
                from_project=root.project_id, from_session=loop.store.session_id,
                to_project=target.project_id, kind="info", title="pending", body="b",
            )

        async def recovered() -> None:
            while not (await asyncio.to_thread(inbox.list, target.project_id))["new"]:
                await _next_pass(loop, "recovery pass")

        await await_or_fail(recovered(), what="intent wake recovery")


@pytest.mark.asyncio
async def test_a_cross_process_reply_close_wakes_the_original_sender(short_parent, monkeypatch) -> None:
    home = short_parent / "h"
    async with _root(home, monkeypatch, fast=3600) as root:
        loop = root.loop
        await loop.activate()
        target = await asyncio.to_thread(root.registry.create_project, "target", "wake")
        inbox = loop._inbox_scanner.inbox
        original = await asyncio.to_thread(
            inbox.send_agent,
            from_project=root.project_id, from_session=loop.store.session_id,
            to_project=target.project_id, kind="question", title="asked", body="b",
        )
        reply = await _subprocess(
            _SEND, str(home), f"{target.project_id}:{original}", "answer", "reply", root.project_id
        )
        await _until_delivered(loop, reply, "reply delivery")

        async def closed() -> None:
            while not (await asyncio.to_thread(inbox.list, target.project_id))["done"]:
                await _next_pass(loop, "close pass")

        await await_or_fail(closed(), what="original closed by the reply")


@pytest.mark.asyncio
async def test_a_failed_inbox_pass_cools_down_even_when_woken(short_parent, monkeypatch) -> None:
    home = short_parent / "h"
    async with _root(home, monkeypatch, fast=3600) as root:
        loop = root.loop
        inbox = ProjectInbox(root.registry, sessions_root=home / "sessions")
        stale = await asyncio.to_thread(
            inbox.send_user,
            from_project=root.project_id, from_session="f" * 32,
            to_project=root.project_id, kind="info", title="stale", body="b",
        )
        assert await asyncio.to_thread(inbox.claim, root.project_id, stale, "d" * 32) is not None
        passes: list[int] = []
        started = {1: asyncio.Event(), 2: asyncio.Event()}
        recoveries: list[int] = []
        waits: list[int] = []
        cooling = asyncio.Event()
        release = asyncio.Event()
        real_poll = loop._poll_project_inbox_once
        real_recover = ProjectInbox._recover_stale
        real_record = ProjectInbox._publish_record
        real_wait = PollPace.wait

        async def counted_poll() -> Any:
            passes.append(1)
            started.get(len(passes), asyncio.Event()).set()
            return await real_poll()

        def counted_recover(self, *args: Any, **kwargs: Any) -> None:
            recoveries.append(len(passes))
            real_recover(self, *args, **kwargs)

        def fail_recovery_publish_once(self, *args: Any, **kwargs: Any) -> None:
            if sys._getframe(1).f_code.co_name == "_recover_stale" and len(recoveries) == 1:
                raise OSError("recovery publish failed after the generation advanced")
            real_record(self, *args, **kwargs)

        async def spy_wait(self, event: asyncio.Event, sub: Any) -> bool:
            waits.append(len(passes))
            return await real_wait(self, event, sub)

        async def gated_cool(self) -> None:
            waits.append(-len(passes))  # the cooldown entry, by pass count
            cooling.set()
            await await_or_fail(release.wait(), what="test releases the cooldown")

        # test-contract: seam count the real supervisor passes
        monkeypatch.setattr(loop, "_poll_project_inbox_once", counted_poll)
        # test-contract: seam count stale-claim recoveries, so no pass outside the counted supervisor uses the fault
        monkeypatch.setattr(ProjectInbox, "_recover_stale", counted_recover)
        # test-contract: seam fail the first recovery publish after its generation advance (a real mark)
        monkeypatch.setattr(ProjectInbox, "_publish_record", fail_recovery_publish_once)
        # test-contract: seam record each wait entry by pass count
        monkeypatch.setattr(PollPace, "wait", spy_wait)
        # test-contract: seam gate the cooldown sleep instead of reading a clock
        monkeypatch.setattr(PollPace, "_cool", gated_cool)

        await loop.activate()
        first = await await_or_fail(
            _first_of(cooling, started[2]), what="cooldown or a second pass"
        )
        assert len(passes) == 1, "a pass started before the cooldown after a failed pass"
        assert first is cooling
        assert recoveries == [1]
        assert loop._project_inbox_health_state == "degraded"

        second = await _send(home, root.project_id, "second writer")
        release.set()
        await await_or_fail(started[2].wait(), what="the pass after the cooldown")
        await _until_delivered(loop, second, "delivery after the cooldown")
        assert stale in _delivered_ids(loop)
        # The failed pass's self-wake and the second writer's wake made one pass.
        assert waits[:3] == [0, 1, -1]
        assert waits[3] == 2


async def _first_of(*events: asyncio.Event) -> asyncio.Event:
    waiters = {asyncio.ensure_future(asyncio.wait_for(event.wait(), hang_guard())): event for event in events}
    try:
        done, _ = await asyncio.wait(waiters, timeout=hang_guard(), return_when=asyncio.FIRST_COMPLETED)
        assert done, "no event fired"
        return waiters[next(iter(done))]
    finally:
        for waiter in waiters:
            waiter.cancel()
        await asyncio.wait_for(asyncio.gather(*waiters, return_exceptions=True), hang_guard())


# -- resident ----------------------------------------------------------------------


def _handler(dispatched: list[int], admitted: asyncio.Event):
    async def complete(step, messages, schemas, control):
        del step, messages, schemas
        dispatched.append(1)
        admitted.set()
        lease = await control.session_tree_turn.admit_attempt()
        usage = {"input_tokens": 5, "output_tokens": 5}
        try:
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(
                MessageRole.ASSISTANT, [TextContent("handled")],
            ), data={"usage": usage, "stop_reason": "end_turn"})
        finally:
            await lease.settle(usage)

    return complete


@pytest.mark.asyncio
async def test_a_cross_process_assignment_wakes_the_resident(short_parent, monkeypatch) -> None:
    # test-contract: seam the resident period is long, so admission proves the wake
    monkeypatch.setattr(resident_execution, "_POLL_INTERVAL_SECONDS", 3600)
    home, _, sid, project, relay = await _create_resident_fixture_async(short_parent)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    dispatched: list[int] = []
    admitted = asyncio.Event()
    resident = await ResidentSession.open(
        home, sid, project, backend_builder=_make_backend_builder(_handler(dispatched, admitted), []),
        relay_transport=wire, clock=_MutableClock(),
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial resident idle")
        assert resident.loop._project_inbox_wake.live
        await _subprocess(_PUBLISH_ASSIGNMENT, str(home), project, sid, relay, _hex_id(201))
        await await_or_fail(admitted.wait(), what="resident admission on the wake")
    finally:
        await resident.close("test_done")


@pytest.mark.asyncio
async def test_a_degraded_resident_pass_cools_down_even_when_woken(short_parent, monkeypatch) -> None:
    # test-contract: seam the resident period is long, so a pass after the cooldown proves the wake
    monkeypatch.setattr(resident_execution, "_POLL_INTERVAL_SECONDS", 3600)
    home, _, sid, project, relay = await _create_resident_fixture_async(short_parent)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    def seed() -> None:
        registry = ProjectRegistry(home / "projects")
        try:
            inbox = ProjectInbox(registry, sessions_root=home / "sessions")
            stale = inbox.send_user(
                from_project=project, from_session="f" * 32, to_project=project,
                kind="info", title="stale", body="b",
            )
            assert inbox.claim(project, stale, "d" * 32) is not None
        finally:
            registry._storage_lease.close()
        assert _publish_relay_inbox_message(home, project, sid, relay, message_id=_hex_id(202)) == "imported"

    await asyncio.to_thread(seed)
    passes: list[int] = []
    second_pass = asyncio.Event()
    recoveries: list[int] = []
    cooling = asyncio.Event()
    release = asyncio.Event()
    cool_entries: list[int] = []
    real_pass = resident_execution.ResidentExecutionOwner._run_pass
    real_recover = ProjectInbox._recover_stale
    real_record = ProjectInbox._publish_record

    async def counted_pass(self) -> bool:
        passes.append(1)
        if len(passes) == 2:
            second_pass.set()
        return await real_pass(self)

    def counted_recover(self, *args: Any, **kwargs: Any) -> None:
        recoveries.append(len(passes))
        real_recover(self, *args, **kwargs)

    def fail_recovery_publish_once(self, *args: Any, **kwargs: Any) -> None:
        if sys._getframe(1).f_code.co_name == "_recover_stale" and len(recoveries) == 1:
            raise OSError("recovery publish failed after the generation advanced")
        real_record(self, *args, **kwargs)

    async def gated_cool(self) -> None:
        cool_entries.append(len(passes))
        cooling.set()
        await await_or_fail(release.wait(), what="test releases the cooldown")

    # test-contract: seam count the real resident passes
    monkeypatch.setattr(resident_execution.ResidentExecutionOwner, "_run_pass", counted_pass)
    # test-contract: seam count stale-claim recoveries, so no uncounted pass uses the fault
    monkeypatch.setattr(ProjectInbox, "_recover_stale", counted_recover)
    # test-contract: seam fail the first recovery publish after its generation advance (a real mark)
    monkeypatch.setattr(ProjectInbox, "_publish_record", fail_recovery_publish_once)
    # test-contract: seam gate the cooldown sleep instead of reading a clock
    monkeypatch.setattr(PollPace, "_cool", gated_cool)
    dispatched: list[int] = []
    admitted = asyncio.Event()
    opening = asyncio.ensure_future(ResidentSession.open(
        home, sid, project, backend_builder=_make_backend_builder(_handler(dispatched, admitted), []),
        relay_transport=wire, clock=_MutableClock(),
    ))
    resident = None
    try:
        first = await await_or_fail(_first_of(cooling, second_pass), what="cooldown or a second pass")
        assert len(passes) == 1, "a resident pass re-ran at once after a degraded pass"
        assert first is cooling
        assert recoveries == [1]
        resident = await await_or_fail(opening, what="resident open")
        assert resident.loop._project_inbox_health_state == "degraded"
        assert dispatched == []

        await _send(home, project, "second writer")
        release.set()
        await await_or_fail(second_pass.wait(), what="the pass after the cooldown")
        assert cool_entries == [1]
        assert len(passes) >= 2
        await await_or_fail(admitted.wait(), what="assignment admitted after the cooldown")
    finally:
        release.set()
        if resident is None:
            resident = await await_or_fail(opening, what="resident open")
        await resident.close("test_done")
