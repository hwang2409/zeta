"""Observe inbox durability and task ownership across the relay wire seam."""
from __future__ import annotations

import asyncio
import json
import os
import threading
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import httpx
import pytest
import pytest_asyncio

from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail, hang_guard
from tests.test_project_inbox import _projects
from zeta.project_inbox import InboxError, ProjectInbox
from zeta.relay.bridge import (
    RelayBridge,
    RelayNotEnrolled,
    _lease_outcome,
    _lease_step,
    _LeaseState,
)
from zeta.relay.client import RelayError, exchange_enrollment
from zeta.relay.credential import save_credential

_SESSION = "b" * 32
_NOW = datetime.fromisoformat("2026-01-01T00:00:00Z")


class _Clock:
    def __init__(self):
        self.waiters = defaultdict(asyncio.Queue)
        self.renew_stopped = asyncio.Event()

    async def sleep(self, seconds):
        gate = asyncio.Event()
        self.waiters[seconds].put_nowait(gate)
        try:
            # test-contract: seam the bridge owns cancellation of its injected sleep
            await gate.wait()
        finally:
            if seconds == 30:
                self.renew_stopped.set()

    async def pending(self, seconds):
        return await asyncio.wait_for(self.waiters[seconds].get(), 10)

    async def release(self, seconds):
        (await self.pending(seconds)).set()


class _Wire(httpx.MockTransport):
    def __init__(self):
        self.time = 0
        self.fake = FakeRelay(lambda: self.time)
        self.calls = Counter()
        self.events = defaultdict(asyncio.Queue)
        self.faults = defaultdict(list)
        self.closed = asyncio.Event()
        super().__init__(self.handle)

    async def handle(self, request):
        route = request.url.path.rsplit("/", 1)[-1]
        self.calls[route] += 1
        data = json.loads(request.content) if request.content else {}
        try:
            if self.faults[route]:
                response = await self.faults[route].pop(0)(request)
            else:
                response = await self.fake.handle(request)
            return response
        finally:
            self.events[route].put_nowait(data)

    async def next(self, route):
        return await asyncio.wait_for(self.events[route].get(), 10)

    async def aclose(self):
        self.closed.set()
        await super().aclose()


class _Inbox(ProjectInbox):
    def __init__(self, registry, home):
        super().__init__(registry, sessions_root=home / "sessions")
        self.before_publish = lambda _: None
        self.results = []

    def _publish_relay_record(self, record):
        self.before_publish(record)
        outcome = super()._publish_relay_record(record)
        self.results.append(outcome)
        return outcome


class _Harness:
    def __init__(self, home, registry, project):
        self.home = home
        self.clock = _Clock()
        self.wire = _Wire()
        self.inbox = _Inbox(registry, home)
        self.owner_loop = asyncio.get_running_loop()
        self.wakes = asyncio.Queue()
        self.tasks = []
        self.notices = []
        self.clock_offset = timedelta()
        self.project = project
        self.address = f"runner/{project}/receiver"
        self.bridge = self.make_bridge(home)

    def make_bridge(self, home, session=_SESSION, *, recover_control=None):
        return RelayBridge(
            home, self.inbox, project_id=self.project, session_id=session,
            notify=lambda: self.owner_loop.call_soon_threadsafe(self.wakes.put_nowait, True),
            notice=self.notices.append, now=lambda: _NOW + timedelta(seconds=self.wire.time) + self.clock_offset, sleep=self.clock.sleep, transport=self.wire, start_task=self.start_task,
            recover_control=recover_control,
        )

    def start_task(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.append(task)
        return task

    async def join(self):
        assert await self.bridge.join("receiver") == self.address
        await self.wire.next("join")
        await self.wire.next("stream")

    async def send(self):
        return await self.bridge.send(self.address, "info", "relay delivery", "hello")

    async def records(self):
        return (await asyncio.wait_for(asyncio.to_thread(self.inbox.read, self.project), 10))["new"]


@pytest_asyncio.fixture
async def harness(tmp_path):
    home, registry, _, project = await asyncio.to_thread(_projects, tmp_path)
    h = _Harness(home, registry, project.project_id)
    try:
        await _enroll(h, home)
        yield h
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(registry._storage_lease.close)


async def _enroll(h, home):
    fake = h.wire.fake
    credential = await exchange_enrollment(ORIGIN, "runner", fake.issue_token(), transport=fake.transport)
    await asyncio.to_thread(save_credential, home, credential)


async def _lease_and_busy_inbox(h):
    release = threading.Event()
    entered = asyncio.Event()

    def block(_):
        h.owner_loop.call_soon_threadsafe(entered.set)
        assert release.wait(10), "import gate did not open"

    h.inbox.before_publish = block
    try:
        await h.send()
        await asyncio.wait_for(entered.wait(), 10)
        await h.clock.release(30)
        await h.wire.next("renew")
        assert h.wire.calls["ack"] == 0
        assert await h.records() == []
    finally:
        release.set()
    assert await h.wire.next("ack") == {"cursor": 1}
    assert await asyncio.wait_for(h.wakes.get(), 10)
    assert h.inbox.results == ["imported"]


async def _held_handshake(h):
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold(request):
        entered.set()
        await asyncio.wait_for(release.wait(), 10)
        return await h.wire.fake.handle(request)

    h.wire.faults["stream"].append(hold)
    try:
        assert await h.bridge.join("receiver") == h.address
        await asyncio.wait_for(entered.wait(), 10)
        assert h.bridge.status()["state"] == "joining", "live before HTTP 200"
    finally:
        release.set()
    await h.wire.next("stream")
    assert h.bridge.status()["state"] == "live"


async def _renew_failure(h, past_deadline):
    async def fail(_):
        raise httpx.ReadTimeout("renew response lost")

    h.wire.faults["renew"].append(fail)
    h.wire.time = 30
    await h.clock.release(30)
    await h.wire.next("renew")
    assert h.bridge.status()["state"] == "reconnecting", "failed renewal still reports live"
    gate = await h.clock.pending(1)
    if past_deadline:
        h.wire.faults["renew"].append(fail)
        h.wire.time = 89
        gate.set()
        await h.wire.next("renew")
        # The second backoff would be two seconds, but the lease has one left.
        gate = await h.clock.pending(0.5)
        h.wire.time = 90
        gate.set()
        await h.wire.next("join")
        h.wire.fake.tick()  # Wake the fake stream so it observes the lease deadline.
        await h.clock.release(1)
        await h.wire.next("stream")
        assert h.notices == ["rejoined"]
        assert h.wire.calls["renew"] == 3  # Includes validation on the replacement.
    else:
        h.wire.time = 31
        gate.set()
        await h.wire.next("renew")
        h.wire.time = 91  # Past the original deadline, inside the renewed lease.
        assert (await h.bridge.addresses()).items == (h.address,)
        assert h.wire.calls["join"] == 1 and h.notices == []
    assert h.bridge.status() == {"state": "live", "address": h.address, "last_error": None}


async def _renew_crosses_deadline(h):
    async def fail(_):
        h.wire.time = 90
        raise httpx.ReadTimeout("renew failed at expiry")

    h.wire.faults["renew"].append(fail)
    h.wire.time = 30
    await h.clock.release(30)
    await h.wire.next("renew")
    assert h.wire.calls["join"] == 2, "lease expired during renew without immediate rejoin"
    assert h.notices == ["rejoined"]


async def _conflict(h):
    def reject(record):
        h.inbox.before_publish = lambda _: None
        conflict = dict(record, body="conflicting immutable content")
        h.inbox._publish_relay_record(conflict)

    h.inbox.before_publish = reject
    first = await h.send()
    await h.send()
    await h.clock.release(1)
    await h.wire.next("stream")
    await h.clock.pending(2)
    assert h.wire.calls["ack"] == 0
    assert [r["id"] for r in await h.records()] == [first["id"]]
    status = h.bridge.status()
    assert status["state"] == "reconnecting"
    assert status["last_error"] == "cannot import a message into the inbox"
    assert h.notices == ["import_degraded"]


async def _notice_after_recovery(h):
    def reject(_):
        raise InboxError("temporary import failure")

    h.inbox.before_publish = reject
    await h.send()
    await h.clock.release(1)
    await h.wire.next("stream")
    gate = await h.clock.pending(2)
    assert h.notices == ["import_degraded"]
    h.inbox.before_publish = lambda _: None
    gate.set()
    assert await h.wire.next("ack") == {"cursor": 1}
    h.inbox.before_publish = reject
    await h.send()
    await h.clock.pending(1)
    assert h.notices == ["import_degraded", "import_degraded"]

async def _reconnect(h):
    await h.clock.pending(30)  # Keep renewal parked, separate from capped reconnects.
    h.wire.fake.inject_frame(b"event: unexpected\n\n")
    for delay in (1, 2, 4, 8, 16, 30, 30):
        await h.clock.release(delay)
        await h.wire.next("stream")
        assert h.bridge.status()["state"] == "live"
        h.wire.fake.close_stream()
    await h.clock.pending(30)
    assert h.bridge.status()["state"] == "reconnecting"


async def _lost_ack(h):
    async def drop(_):
        assert h.inbox.results == ["imported"]
        raise httpx.ReadError("ack not delivered")

    h.wire.faults["ack"].append(drop)
    sent = await h.send()
    assert await h.wire.next("ack") == {"cursor": 1}
    await h.clock.release(1)
    await h.wire.next("stream")
    assert await h.wire.next("ack") == {"cursor": 1}
    assert h.inbox.results == ["imported", "duplicate"]
    assert [r["id"] for r in await h.records()] == [sent["id"]]
    assert h.wakes.qsize() == 1


@pytest.mark.platform
@pytest.mark.asyncio
async def test_relay_retries_directory_sync_before_ack(harness, monkeypatch):
    h = harness
    await h.join()
    new = h.home / "projects" / h.project / "inbox" / "new"
    sync = os.fsync
    failures = 0

    def sync_inbox(fd):
        nonlocal failures
        if new.exists() and os.path.samestat(new.stat(), os.fstat(fd)) and failures < 2:
            failures += 1
            raise OSError("injected inbox sync failure")
        sync(fd)

    # test-contract: seam fail the directory sync, not the file write or rename.
    monkeypatch.setattr(os, "fsync", sync_inbox)
    await h.send()
    await h.clock.release(1)
    await h.wire.next("stream")
    retry = asyncio.create_task(h.clock.pending(2))
    early_ack = asyncio.create_task(h.wire.next("ack"))
    try:
        await await_or_fail(asyncio.wait((retry, early_ack), return_when=asyncio.FIRST_COMPLETED),
                            what="inbox sync retry or premature ack")
        assert not early_ack.done(), "visible inbox record must be synced before ack"
        retry.result().set()
    finally:
        retry.cancel()
        early_ack.cancel()
        await await_or_fail(asyncio.gather(retry, early_ack, return_exceptions=True), what="drain relay sync observers")
    await h.wire.next("stream")
    assert await h.wire.next("ack") == {"cursor": 1}
    assert failures == 2 and h.inbox.results == ["duplicate"]
    assert len(await h.records()) == 1


async def _expired(h):
    h.wire.fake.pause_streams()
    await h.send()
    h.wire.time += 1
    live = await h.send()
    h.clock_offset = timedelta(days=1, seconds=-1)
    h.wire.fake.resume_streams()
    assert await h.wire.next("ack") == {"cursor": 1}
    assert await h.wire.next("ack") == {"cursor": 2}
    assert [r["id"] for r in await h.records()] == [live["id"]]


async def _unauthorized(_):
    return httpx.Response(401)


async def _rejoin_then_revoke(h, route):
    h.wire.faults[route].extend((_unauthorized, _unauthorized))
    if route == "send":
        with pytest.raises(RelayError, match="401"):
            await h.send()
    elif route == "ack":
        await h.send()
    elif route == "renew":
        await h.clock.release(30)
        await h.wire.next("renew")
    else:
        h.wire.fake.close_stream()
        await h.clock.release(1)
    await asyncio.wait_for(h.wire.closed.wait(), 10)
    assert h.wire.calls["join"] == 2
    assert h.wire.calls[route] == (3 if route == "stream" else 2)
    assert h.wire.calls["leave"] == 0
    assert h.notices == ["rejoined", "revoked"]
    status = h.bridge.status()
    assert status["state"] == "degraded" and "authorization" in status["last_error"]
    with pytest.raises(RuntimeError, match="authorization"):
        await h.send()


async def _send_retry(h):
    async def lost_response(request):
        assert (await h.wire.fake.handle(request)).status_code == 201
        raise httpx.ReadError("send response lost")

    async def busy(_):
        return httpx.Response(503, json={"code": "busy"})

    for fault, retried in ((lost_response, True), (busy, False)):
        h.wire.faults["send"].append(fault)
        result = await h.send()
        first = await h.wire.next("send")
        second = await h.wire.next("send")
        assert first == second and first["id"] == result["id"]
        assert result["retried"] is retried


async def _close_drains(h):
    entered, stream_closed = asyncio.Event(), asyncio.Event()
    release = threading.Event()

    async def record_close(request):
        response = await h.wire.fake.handle(request)
        close_stream = response.stream.aclose

        async def close():
            await close_stream()
            stream_closed.set()

        response.stream.aclose = close
        return response

    h.wire.faults["stream"].append(record_close)
    h.wire.fake.close_stream()
    await h.clock.release(1)
    await h.wire.next("stream")

    def block(_):
        h.owner_loop.call_soon_threadsafe(entered.set)
        assert release.wait(10), "import gate did not open"

    h.inbox.before_publish = block
    sent = await h.send()
    try:
        await asyncio.wait_for(entered.wait(), 10)
        await h.clock.pending(30)
        h.tasks[0].cancel()
        await asyncio.wait_for(h.clock.renew_stopped.wait(), 10)
        # The owner must not leave or close the client until the worker returns.
        assert not h.tasks[0].done()
        assert h.wire.calls["ack"] == h.wire.calls["leave"] == 0
    finally:
        release.set()
    await asyncio.wait_for(h.bridge.aclose(), 10)
    await asyncio.wait_for(stream_closed.wait(), 10)
    assert all(task.done() for task in h.tasks)
    assert h.wire.closed.is_set() and h.bridge.status()["state"] == "closed"
    assert h.wire.calls["leave"] == 1 and h.wire.calls["ack"] == 0
    assert [r["id"] for r in await h.records()] == [sent["id"]]
    replay = h.make_bridge(h.home)
    try:
        await replay.join("receiver")
        assert await h.wire.next("ack") == {"cursor": 1}
        assert h.inbox.results == ["imported", "duplicate"]
    finally:
        await replay.aclose()


async def _not_enrolled(h):
    missing = h.make_bridge(h.home / "not-enrolled")
    try:
        with pytest.raises(RelayNotEnrolled) as error:
            await missing.join("receiver")
        assert str(error.value) == "this machine is not enrolled; henry runs `zeta relay enroll ...`"
        assert missing.status()["state"] == "off"
        assert h.wire.calls["join"] == 0
    finally:
        await missing.aclose()


async def _join_conflict(h):
    assert await h.bridge.join("receiver") == h.address
    assert h.wire.calls["join"] == 1
    with pytest.raises(RuntimeError, match="leave"):
        await h.bridge.join("other")
    other = h.make_bridge(h.home, session="a" * 32)
    try:
        with pytest.raises(RelayError, match="409.*address_in_use"):
            await other.join("receiver")
    finally:
        await other.aclose()
    await h.bridge.leave()
    assert h.bridge.status()["state"] == "off"
    assert await h.bridge.join("other") != h.address


@pytest.mark.parametrize("steps", [
    pytest.param([
        (90, "sleep", 30, None),
        (60, "renew", 0, "failed"),
        (60, "sleep", 1, None),
        (59, "renew", 0, "failed"),
        (59, "sleep", 2, None),
        (57, "renew", 0, "ok"),
        (90, "sleep", 30, None),
        (60, "renew", 0, "failed"),
        (1, "sleep", 0.5, None),
    ], id="retry-then-renewed"),
    pytest.param([
        (90, "sleep", 30, None),
        (60, "renew", 0, "failed"),
        (0, "rejoin", 0, "failed"),
        (0, "sleep", 1, None),
        (-1, "rejoin", 0, "failed"),
        (-1, "sleep", 2, None),
        (-3, "rejoin", 0, "failed"),
        (-3, "sleep", 4, None),
        (-7, "rejoin", 0, "failed"),
        (-7, "sleep", 5, None),
        (-12, "rejoin", 0, "ok"),
        (90, "validate", 0, "ok"),
        (20, "sleep", 10, None),
    ], id="expired-then-rejoined"),
    pytest.param([
        (90, "sleep", 30, None),
        (60, "renew", 0, "unauthorized"),
        (60, "rejoin", 0, "ok"),
        (90, "validate", 0, "unauthorized"),
        (90, "revoke", 0, None),
    ], id="replacement-unauthorized"),
    pytest.param([
        (90, "sleep", 30, None),
        (60, "renew", 0, "unauthorized"),
        (60, "rejoin", 0, "ok"),
        (90, "validate", 0, "failed"),
        (90, "sleep", 1, "replaced"),
        (90, "sleep", 30, None),
        (60, "renew", 0, "failed"),
        (60, "sleep", 1, None),
    ], id="external-replacement-resets-validation-and-backoff"),
])
def test_lease_transitions(steps):
    state = _LeaseState()
    for remaining, expected_op, expected_delay, outcome in steps:
        op, delay, state = _lease_step(state, remaining)
        assert (op, delay) == (expected_op, expected_delay)
        if outcome == "replaced":
            state = _lease_outcome(state, "replaced", None)
        elif outcome is not None:
            state = _lease_outcome(state, op, outcome)


@pytest.mark.parametrize("scenario,args", [
    pytest.param(_held_handshake, (), id="held-handshake"),
    pytest.param(_renew_failure, (False,), id="renew-recovers"),
    pytest.param(_renew_failure, (True,), id="lease-deadline"),
    pytest.param(_renew_crosses_deadline, (), id="renew-crosses-deadline"),
    pytest.param(_lease_and_busy_inbox, (), id="lease-and-wake"),
    pytest.param(_conflict, (), id="conflict"),
    pytest.param(_reconnect, (), id="backoff"),
    pytest.param(_lost_ack, (), id="ack-replay"),
    pytest.param(_notice_after_recovery, (), id="notices-reset"),
    pytest.param(_not_enrolled, (), id="not-enrolled"),
    pytest.param(_expired, (), id="expired"),
    pytest.param(_send_retry, (), id="send-retry"),
    pytest.param(_close_drains, (), id="close-drains"),
    pytest.param(_join_conflict, (), id="join-conflict"),
    *[pytest.param(_rejoin_then_revoke, (route,), id=f"{route}-401") for route in ("send", "ack", "renew", "stream")],
])
@pytest.mark.asyncio
async def test_bridge(harness, scenario, args):
    if scenario not in (_not_enrolled, _held_handshake):
        await harness.join()
    await scenario(harness, *args)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
async def test_stream_refuses_wrong_address_for_same_project_and_session(harness, expired):
    h = harness
    frame = {
        "id": "a" * 32, "from": h.address, "from_session_id": _SESSION,
        "to": f"runner/{h.project}/other", "to_session_id": _SESSION,
        "kind": "info", "title": "relay delivery", "body": "hello", "in_reply_to": None,
        "created_at": "2025-12-31T12:00:00Z",
        "expires_at": "2025-12-31T23:00:00Z" if expired else "2026-01-01T01:00:00Z",
    }

    async def wrong_address(_):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            content=f"id: 1\nevent: message\ndata: {json.dumps(frame)}\n\n",
        )

    h.wire.faults["stream"].append(wrong_address)
    await h.join()
    await h.clock.pending(1)
    assert h.wire.calls["ack"] == 0, "wrong joined address must not advance the cursor"
    assert await h.records() == []


@pytest.mark.asyncio
async def test_restore_retries_with_one_owner(harness):
    h = harness

    async def unavailable(_):
        return httpx.Response(503, json={"error": "busy"})

    h.wire.faults["join"].append(unavailable)
    await asyncio.wait_for(h.bridge.restore(h.address), 10)
    assert h.bridge.status()["state"] == "reconnecting"
    assert h.wire.calls["join"] == 1
    await asyncio.wait_for(h.bridge.restore(h.address), 10)
    await h.clock.release(1)
    await h.wire.next("stream")
    assert h.bridge.status()["state"] == "live"
    assert h.wire.calls["join"] == 2
    assert len(h.tasks) == 1
    assert len(h.wire.fake._active_streams(h.address)) == 1


@pytest.mark.asyncio
async def test_restore_recovers_control_while_relay_is_unavailable(harness):
    h = harness
    recovered = asyncio.Event()

    async def recover_control():
        recovered.set()

    async def unavailable(_):
        return httpx.Response(503, json={"error": "busy"})

    await h.bridge.aclose()
    h.bridge = h.make_bridge(h.home, recover_control=recover_control)
    h.wire.faults["join"].append(unavailable)
    await await_or_fail(h.bridge.restore(h.address), what="restore while relay is unavailable")
    await await_or_fail(recovered.wait(), what="recover local custody without a relay join")
    assert h.wire.calls["join"] == 1
    assert h.wire.calls["stream"] == 0


@pytest.mark.asyncio
async def test_accepted_controls_recover_without_a_saved_address(harness):
    h = harness
    recovered = asyncio.Event()

    async def recover_control():
        recovered.set()

    await h.bridge.aclose()
    h.bridge = h.make_bridge(h.home, recover_control=recover_control)
    h.bridge.start_control_recovery()
    h.bridge.start_control_recovery()
    await await_or_fail(recovered.wait(), what="recover local custody without an address")
    assert h.bridge.status()["address"] is None
    assert len(h.tasks) == 1
    assert h.wire.calls["join"] == 0


@pytest.mark.asyncio
async def test_control_recovery_survives_an_unexpected_failure(harness):
    h = harness
    failed, retried = asyncio.Event(), asyncio.Event()

    async def recover_control():
        if not failed.is_set():
            failed.set()
            raise RuntimeError("injected recovery failure")
        retried.set()

    await h.bridge.aclose()
    h.bridge = h.make_bridge(h.home, recover_control=recover_control)
    h.bridge.start_control_recovery()
    [task] = h.tasks
    await await_or_fail(failed.wait(), what="first control recovery pass")
    h.bridge._control_wake.set()
    await await_or_fail(retried.wait(), what="retry control recovery after a failed pass")
    assert not task.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["join", "leave"])
async def test_cancelled_relay_action_drains_intent_save(harness, action):
    h = harness
    entered = asyncio.Event()
    release = asyncio.Event()
    saved = h.address if action == "leave" else None
    if action == "leave":
        await h.join()

    async def save(address):
        nonlocal saved
        entered.set()
        await asyncio.wait_for(release.wait(), 10)
        saved = address

    h.bridge._save_address = save
    task = asyncio.create_task(h.bridge.leave() if action == "leave" else h.bridge.join("receiver"))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        assert len(h.wire.fake._active_streams(h.address)) == (action == "leave")
        task.cancel()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
    assert saved == (None if action == "leave" else h.address)
    assert h.bridge.status()["address"] == saved
    assert not h.wire.fake._active_streams(h.address)
    assert h.wire.calls["leave"] == 1


@pytest.mark.asyncio
async def test_explicit_unsupported_authority_fallback_is_a_new_information_intent(harness):
    h = harness
    await h.join()
    message_id = "4" * 32
    args = (h.address, "change_request", "relay work", "only information on an old relay")
    with pytest.raises(RelayError, match="409.*capability_unavailable"):
        await h.bridge.send(*args, message_id=message_id, authority_envelope="{}")
    assert h.wire.calls["send"] == 0
    sent = await h.bridge.send(
        *args, message_id=message_id, authority_envelope="{}", allow_unsigned_fallback=True,
    )
    assert sent["authority_carried"] is False and sent["id"] != message_id
    assert "authority_envelope" not in await h.wire.next("send")
    await h.wire.next("ack")
    records = (await asyncio.to_thread(h.inbox.list, h.project))["new"]
    assert [(row["id"], row["authority"]) for row in records] == [(sent["id"], "information")]


@pytest.mark.asyncio
async def test_unverifiable_carrier_is_durable_information(harness):
    h = harness
    h.wire.fake.authority = True
    await h.join()
    sent = await h.bridge.send(
        h.address, "change_request", "relay work", "no verified effect",
        message_id="4" * 32, authority_envelope="{}",
    )
    assert sent["authority_carried"] is True
    await h.wire.next("ack")
    assert [(row["id"], row["authority"]) for row in (await asyncio.to_thread(h.inbox.list, h.project))["new"]] == [(sent["id"], "information")]


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["pending", "accepted", "before_ack", "target", "payload", "effect", "unreadable", "ambiguous", "receipt", "operator_originated",
    "empty_senders", "bad_signature", "expired_signature", "unsigned_unlisted",
])
async def test_signed_relay_recovers_exact_effect(tmp_path, monkeypatch, caplog, cut):
    from dataclasses import asdict, replace

    from tests.test_authority_policy import NOW, make_trust
    from tests.test_authority_session import PAYLOAD, bootstrap_signed, prepare
    from zeta.authority import (
        AdmissionFacts,
        AuthorityPolicy,
        AuthorityRefusal,
        AuthorityTarget,
        wire,
    )
    from zeta.authority.session import SessionPreparation
    from zeta.core.session import SessionManager
    from zeta.resident._execution import _scan_new_trusted_assignments_sync

    home = tmp_path / ".zeta"
    trust = await asyncio.to_thread(make_trust, home, epoch=29)
    _, registry, _, project = await asyncio.to_thread(_projects, tmp_path)
    registry._storage_lease.close()
    await asyncio.to_thread(bootstrap_signed, trust, device="runner", project=project.project_id)
    registry = await asyncio.to_thread(type(registry), home / "projects")
    h = _Harness(home, registry, project.project_id)
    manager = await asyncio.to_thread(SessionManager, home)
    trust.policy = AuthorityPolicy(home, sessions=manager, clock=trust.clock)
    # test-contract: seam hold authority time fixed for throwaway signed objects
    monkeypatch.setattr(AuthorityPolicy, "_now", lambda _: NOW)
    target = AuthorityTarget("runner", h.project)
    creation = trust.envelope("session.create", PAYLOAD, operation="relay-target", target=asdict(target),
                              one_shot=False, certificate_id=trust.session_certificate)
    facts = AdmissionFacts(session=SessionPreparation(lambda _: replace(prepare(home), project_id=h.project)))
    try:
        admitted = await asyncio.to_thread(trust.policy.admit, creation, PAYLOAD, target, facts)
        session = admitted.effect["id"]
        if cut not in {"empty_senders", "unsigned_unlisted"}:
            opened = await asyncio.to_thread(manager.open, session)
            try:
                await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, (h.address,))
            finally:
                await asyncio.to_thread(opened.store.close)
        h.bridge = h.make_bridge(home, session=session)
        h.wire.fake.authority = True
        await _enroll(h, home)
        await h.join()
        mid = "4" * 32
        payload = wire.canonical({"version": 1, "relay_message_id": mid, "from": h.address, "to": h.address,
                                  "from_session_id": session, "to_session_id": session, "kind": "change_request",
                                  "title": "relay work", "body": "throwaway message", "in_reply_to": None})
        target = replace(target, session_id=session)
        source = {"authority": "operator_originated", "source": {"class": "imessage", "event_id": "event"}}
        envelope = trust.envelope("work.request", payload, operation="relay:" + mid, target=asdict(target),
                                  one_shot=False, certificate_id=trust.session_certificate,
                                  **(source if cut == "operator_originated" else {}))
        if cut == "expired_signature":
            envelope = trust.envelope(
                "work.request", payload, operation="relay:" + mid, target=asdict(target),
                one_shot=False, certificate_id=trust.session_certificate,
                issued_at=wire.ts(NOW - timedelta(minutes=4)), expires_at=wire.ts(NOW - timedelta(minutes=3)),
            )
        elif cut == "bad_signature":
            sig = envelope["signature"]
            envelope["signature"] = ("B" if sig[0] == "A" else "A") + sig[1:]
        carrier = json.dumps(envelope, indent=1)
        with pytest.raises(AuthorityRefusal, match="reserved_operation"):
            await asyncio.to_thread(trust.policy.admit, envelope, payload, target, AdmissionFacts())
        with monkeypatch.context() as patch:
            def fail(*_args, **_kwargs):
                raise InboxError("injected durable cut")

            async def fail_ack(_request):
                raise httpx.ReadTimeout("injected lost acknowledgement")

            actual_address = h.address
            title = "relay work"
            if cut == "target":
                # The relay routes to the same local project/session at a different full address.
                await h.bridge.aclose()
                h.bridge = h.make_bridge(home, session=session)
                await h.bridge.join("other")
                await h.wire.next("join")
                await h.wire.next("stream")
                actual_address = f"runner/{h.project}/other"
                opened = await asyncio.to_thread(manager.open, session)
                try:
                    await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, (actual_address,))
                finally:
                    await asyncio.to_thread(opened.store.close)
            if cut == "payload":
                title = "changed work"
            if cut == "pending":
                # test-contract: durability cut after pending commit and before inbox lock
                patch.setattr(h.inbox, "_directories", fail)
            elif cut == "accepted":
                # test-contract: durability cut after acceptance and before inbox publication
                patch.setattr(h.inbox, "_publish_record", fail)
            elif cut in {"before_ack", "effect", "unreadable", "ambiguous", "receipt"}:
                h.wire.faults["ack"].append(fail_ack)
            carried = cut != "unsigned_unlisted"
            sent = await h.bridge.send(actual_address, "change_request", title, "throwaway message",
                                       message_id=mid, authority_envelope=carrier if carried else None)
            assert bool(sent.get("authority_carried")) is carried
            assert (await h.wire.next("send")).get("authority_envelope") == (carrier if carried else None)
            if cut in {"target", "payload", "operator_originated", "bad_signature", "expired_signature", "unsigned_unlisted"}:
                await h.wire.next("ack")
                [information] = (await asyncio.to_thread(h.inbox.list, h.project))["new"]
                assert information["authority"] == "information"
                assert len(trust.stored()["receipts"]) == 1
                return
            if cut == "empty_senders":
                await h.wire.next("ack")
                [work] = (await asyncio.to_thread(h.inbox.list, h.project))["new"]
                assert work["authority"] == "trusted_assignment"
                candidates = await asyncio.to_thread(_scan_new_trusted_assignments_sync, h.inbox, h.project, session)
                assert [candidate.message_id for candidate in candidates] == [mid]
                return
            await h.clock.pending(1)
            assert h.wire.calls["ack"] == (1 if cut in {"before_ack", "effect", "unreadable", "ambiguous", "receipt"} else 0)
            [row] = [row for row in trust.stored()["replay"] if row["operation_id"] == "relay:" + mid]
            assert row["state"] == ("pending" if cut == "pending" else "accepted")
            diagnostic = await asyncio.to_thread(AuthorityPolicy(home).inspect)
            assert (diagnostic.effect_mismatch or {}).get("count", 0) == (1 if cut == "accepted" else 0)
        await h.bridge.aclose()
        if cut in {"before_ack", "effect", "unreadable", "ambiguous", "receipt"}:
            await h.wire.next("ack")
        if cut in {"effect", "unreadable", "ambiguous", "receipt"}:
            path = home / "projects" / h.project / "inbox" / "new" / f"{mid}.json"
            local = json.loads(path.read_bytes())
            if cut == "effect":
                path.write_text(json.dumps(dict(local, created_at="2026-01-01T00:00:00.000Z")))
            elif cut == "unreadable":
                path.write_text("{")
            elif cut == "ambiguous":
                (path.parent.parent / "done" / path.name).write_bytes(path.read_bytes())
            else:
                state = trust.stored()
                receipt = next(r for r in state["receipts"] if r["receipt_id"] == row["receipt_id"])
                receipt["operation_key_digest"] = wire.sha(b"wrong receipt join")
                trust.record.write_bytes(wire.canonical(state))
        h.bridge = h.make_bridge(home, session=session)
        await h.join()
        if cut in {"effect", "unreadable", "ambiguous", "receipt"}:
            await h.clock.pending(1)
            assert h.wire.calls["ack"] == 1
            projected = (await asyncio.to_thread(h.inbox.list, h.project))["new"]
            assert all(record["authority"] == "information" and "mesh_receipt_id" not in record
                       for record in projected)
            diagnostic = await asyncio.to_thread(AuthorityPolicy(home).inspect)
            reason = {"effect": "effect_digest_mismatch", "unreadable": "effect_unreadable",
                      "ambiguous": "effect_ambiguous", "receipt": "effect_ambiguous"}[cut]
            finding = {"operation_key_digest": row["receipt_id"], "session_operation_digest": None,
                       "artifact_digest": None, "budget_config_digest": None, "reason": reason}
            digest = wire.sha(b"zeta.mesh.mismatch-set.v1\0" + wire.canonical([finding]))[7:]
            assert diagnostic.receiving == "invalid" and diagnostic.effect_mismatch == {"count": 1, "digest": digest}
            return
        assert await h.wire.next("ack") == {"cursor": 1}
        [record] = (await asyncio.to_thread(h.inbox.list, h.project))["new"]
        assert record["id"] == mid and record["authority"] == "trusted_assignment"
        assert record["created_at"] == "2026-01-01T00:00:00Z"
        assert record["mesh_receipt_id"] == row["receipt_id"]
        candidates = await asyncio.to_thread(_scan_new_trusted_assignments_sync, h.inbox, h.project, session)
        assert [candidate.message_id for candidate in candidates] == [mid]
        assert "to" not in record and "authority_envelope" not in record
        assert len(trust.stored()["receipts"]) == 2 and h.wakes.qsize() == 1
        assert carrier not in caplog.text and "throwaway message" not in caplog.text
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(registry._storage_lease.close)


@pytest.mark.platform
@pytest.mark.parametrize("operator_originated", [False, True])
async def test_control_ack_has_exact_durable_custody(tmp_path, monkeypatch, operator_originated):
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    from tests.test_authority_policy import NOW, make_trust
    from tests.test_authority_session import PAYLOAD, bootstrap_signed, prepare
    from zeta.authority import AdmissionFacts, AuthorityPolicy, AuthorityTarget, wire
    from zeta.authority.session import SessionPreparation
    from zeta.core.session import SessionManager
    from zeta.orchestrator_launcher.custody import FILE
    from zeta.orchestrator_launcher.projection import render_control
    from zeta.orchestrator_launcher.recovery import recover
    from zeta.relay.authority import receive

    home = tmp_path / ".zeta"
    trust = await asyncio.to_thread(make_trust, home, epoch=30)
    _, registry, _, project = await asyncio.to_thread(_projects, tmp_path)
    registry._storage_lease.close()
    await asyncio.to_thread(bootstrap_signed, trust, device="runner", project=project.project_id)
    registry = await asyncio.to_thread(type(registry), home / "projects")
    h = _Harness(home, registry, project.project_id)
    manager = await asyncio.to_thread(SessionManager, home)
    trust.policy = AuthorityPolicy(home, sessions=manager, clock=trust.clock)
    current = NOW
    # test-contract: seam share one clock across authority, recovery, and projection
    monkeypatch.setattr(AuthorityPolicy, "_now", lambda _: current)
    target = AuthorityTarget("runner", h.project)
    creation = trust.envelope("session.create", PAYLOAD, operation="control-target", target=asdict(target),
                              one_shot=False, certificate_id=trust.session_certificate)
    facts = AdmissionFacts(session=SessionPreparation(lambda _: replace(prepare(home), project_id=h.project)))
    try:
        admitted = await asyncio.to_thread(trust.policy.admit, creation, PAYLOAD, target, facts)
        session = admitted.effect["id"]
        opened = await asyncio.to_thread(manager.open, session)
        try:
            await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, (h.address,))
        finally:
            await asyncio.to_thread(opened.store.close)
        h.bridge = h.make_bridge(home, session=session)
        h.wire.fake.authority = True
        await _enroll(h, home)
        await h.join()
        mid = "4" * 32
        body = wire.canonical({"version": 1, "action": "child.cancel", "parent_session_id": session,
                               "run_id": session + ":1", "reason": "user_cancelled"}).decode()
        title = "cancel request"
        payload = wire.canonical({"version": 1, "relay_message_id": mid, "from": h.address, "to": h.address,
                                  "from_session_id": session, "to_session_id": session, "kind": "change_request",
                                  "title": title, "body": body, "in_reply_to": None})
        source = {"authority": "operator_originated", "source": {"class": "imessage", "event_id": "event"}}
        envelope = trust.envelope(
            "work.request", payload, operation="relay:" + mid, target=asdict(replace(target, session_id=session)),
            one_shot=False, certificate_id=trust.session_certificate, **(source if operator_originated else {}),
        )
        observed = []

        async def capture_ack(request):
            path = home / "mesh" / FILE
            observed.append(json.loads(path.read_bytes()) if path.is_file() else None)
            return await h.wire.fake.handle(request)

        h.wire.faults["ack"].append(capture_ack)
        await h.bridge.send(h.address, "change_request", title, body, message_id=mid,
                            authority_envelope=wire.canonical(envelope).decode())
        await h.wire.next("ack")
        projection = await asyncio.to_thread(render_control, home, session)
        assert not (await h.records())
        if operator_originated:
            assert observed == [None]
            assert projection == "mesh control: none"
            assert len(trust.stored()["replay"]) == 1
        else:
            [owner] = observed
            [entry] = owner["rows"].values()
            assert entry["dispatch"]["canonical_request"] == body
            [row] = [row for row in trust.stored()["replay"] if row["operation_id"] == "relay:" + mid]
            assert row["state"] == "accepted" and row["effect"]["kind"] == "control"
            assert entry["join"]["receipt_id"] == row["receipt_id"]
            assert projection == "mesh control:\n  child.cancel: accepted, delivery pending"
            # A launcher without a downstream owner must not acquire custody.
            launcher_id = "5" * 32
            stop = wire.canonical({"version": 1, "action": "stop", "operation_id": "stop-test",
                                   "spawn_operation_id": "spawn-test", "project_id": h.project,
                                   "expected_revision": 1, "reason": "policy_requested"}).decode()
            stop_payload = wire.decode(payload)
            stop_payload.update(relay_message_id=launcher_id, title="zeta orchestrator request v1", body=stop)
            stop_envelope = trust.envelope(
                "work.request", wire.canonical(stop_payload), operation="relay:" + launcher_id,
                target=asdict(replace(target, session_id=session)), one_shot=False,
                certificate_id=trust.session_certificate,
            )
            stop_row = {k: v for k, v in stop_payload.items() if k not in {"version", "relay_message_id"}}
            stop_row.update(id=launcher_id, created_at=wire.ts(NOW), expires_at=wire.ts(NOW.replace(day=NOW.day + 1)))
            before = trust.stored()
            with pytest.raises(wire.AuthorityRefusal, match="launcher_unavailable"):
                await asyncio.to_thread(receive, h.bridge._inbox, stop_row, wire.canonical(stop_envelope).decode(),
                                        address=h.address, device="runner", project=h.project, session=session,
                                        expired=False)
            assert trust.stored() == before
            assert json.loads((home / "mesh" / FILE).read_bytes()) == owner
            changed = {key: value for key, value in wire.decode(payload).items()
                       if key not in {"version", "relay_message_id"}}
            changed.update(id=mid, created_at=wire.ts(NOW), expires_at=wire.ts(NOW.replace(day=NOW.day + 1)))
            with pytest.raises(wire.AuthorityRefusal, match="effect_conflict"):
                await asyncio.to_thread(receive, h.bridge._inbox, changed, None, address=h.address,
                                        device="runner", project=h.project, session=session, expired=False)

            # The transport is gone. Recovery still goes through the real
            # cancellation owner and proves the exact parent's missing run.
            await h.bridge.aclose()
            reopened = await asyncio.to_thread(manager.open, session)
            try:
                loop = SimpleNamespace(store=reopened.store, agent_depth=0,
                                       tool_registry=SimpleNamespace(project_id="wrong-project"))
                await recover(home, loop)
                path = home / "mesh" / FILE
                assert json.loads(path.read_bytes()) == owner
                loop.tool_registry.project_id = h.project
                await recover(home, loop)
                after = json.loads(path.read_bytes())
                [result] = after["rows"].values()
                assert (result["custody"], result["state"]) == ("handed_off", "child_run_not_found")
                assert "dispatch" not in result
                snapshot = path.read_bytes()
                await recover(home, loop)
                assert path.read_bytes() == snapshot

                # Losing a different accepted row quarantines the owner before
                # recovery can dispatch otherwise valid work.
                second_id = "6" * 32
                second = dict(changed, id=second_id)
                second_payload = wire.canonical(dict(wire.decode(payload), relay_message_id=second_id))
                second_envelope = trust.envelope(
                    "work.request", second_payload, operation="relay:" + second_id,
                    target=asdict(replace(target, session_id=session)), one_shot=False,
                    certificate_id=trust.session_certificate,
                )
                authority_before = trust.record.read_bytes()
                await asyncio.to_thread(receive, h.bridge._inbox, second, wire.canonical(second_envelope).decode(),
                                        address=h.address, device="runner", project=h.project, session=session,
                                        expired=False)
                complete = path.read_bytes()
                authority_after = trust.record.read_bytes()
                try:
                    # The other custody row is unbacked. Even exact redelivery
                    # of a healthy row cannot acknowledge this inconsistent store.
                    trust.record.write_bytes(authority_before)
                    with pytest.raises(wire.AuthorityRefusal, match="effect_conflict"):
                        await asyncio.to_thread(receive, h.bridge._inbox, changed, wire.canonical(envelope).decode(),
                                                address=h.address, device="runner", project=h.project,
                                                session=session, expired=False)
                    assert path.read_bytes() == complete
                finally:
                    trust.record.write_bytes(authority_after)
                damaged = wire.decode(complete)
                del damaged["rows"][row["receipt_id"]]
                damaged_bytes = wire.canonical(damaged)
                path.write_bytes(damaged_bytes)
                await recover(home, loop)
                assert path.read_bytes() == damaged_bytes
                path.write_bytes(complete)

                # If the effect never made it to disk, exact redelivery may
                # repair the receipt join but must not resurrect expired bytes.
                missing = wire.decode(complete)
                [second_receipt] = set(missing["rows"]) - {row["receipt_id"]}
                del missing["rows"][second_receipt]
                path.write_bytes(wire.canonical(missing))
                current = NOW + timedelta(days=7)
                await asyncio.to_thread(receive, h.bridge._inbox, second, wire.canonical(second_envelope).decode(),
                                        address=h.address, device="runner", project=h.project, session=session,
                                        expired=True)
                expired_entry = wire.decode(path.read_bytes())["rows"][second_receipt]
                assert expired_entry["custody"] == "expired"
                assert expired_entry["state"] == "state_unavailable"
                assert "dispatch" not in expired_entry
                snapshot = path.read_bytes()
                await recover(home, loop)
                assert path.read_bytes() == snapshot

                altered = trust.stored()
                [receipt] = [item for item in altered["receipts"] if item["receipt_id"] == row["receipt_id"]]
                receipt["authority"] = "operator_originated"
                trust.record.write_bytes(wire.canonical(altered))
                assert await asyncio.to_thread(render_control, home, session) == "mesh control: state_unavailable"
            finally:
                await asyncio.to_thread(reopened.store.close)
    finally:
        await h.bridge.aclose()
        manager._storage_lease.close()
        registry._storage_lease.close()


@pytest.mark.platform
async def test_refused_control_rows_are_acked_and_do_not_block_signed_work(tmp_path, monkeypatch):
    from dataclasses import asdict, replace

    from tests.test_authority_policy import NOW, make_trust
    from tests.test_authority_session import PAYLOAD, bootstrap_signed, prepare
    from zeta.authority import AdmissionFacts, AuthorityPolicy, AuthorityTarget, wire
    from zeta.authority.session import SessionPreparation
    from zeta.core.session import SessionManager
    from zeta.orchestrator_launcher.custody import FILE

    home = tmp_path / ".zeta"
    trust = await asyncio.to_thread(make_trust, home, epoch=30)
    _, registry, _, project = await asyncio.to_thread(_projects, tmp_path)
    registry._storage_lease.close()
    await asyncio.to_thread(bootstrap_signed, trust, device="runner", project=project.project_id)
    registry = await asyncio.to_thread(type(registry), home / "projects")
    h = _Harness(home, registry, project.project_id)
    manager = await asyncio.to_thread(SessionManager, home)
    trust.policy = AuthorityPolicy(home, sessions=manager, clock=trust.clock)
    # test-contract: seam hold authority time fixed for throwaway signed objects
    monkeypatch.setattr(AuthorityPolicy, "_now", lambda _: NOW)
    target = AuthorityTarget("runner", h.project)
    creation = trust.envelope("session.create", PAYLOAD, operation="refusal-target", target=asdict(target),
                              one_shot=False, certificate_id=trust.session_certificate)
    facts = AdmissionFacts(session=SessionPreparation(lambda _: replace(prepare(home), project_id=h.project)))
    try:
        admitted = await asyncio.to_thread(trust.policy.admit, creation, PAYLOAD, target, facts)
        session = admitted.effect["id"]
        target = replace(target, session_id=session)
        opened = await asyncio.to_thread(manager.open, session)
        try:
            await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, (h.address,))
        finally:
            await asyncio.to_thread(opened.store.close)
        h.bridge = h.make_bridge(home, session=session)
        h.wire.fake.authority = True
        await _enroll(h, home)
        await h.join()

        def carrier(mid, title, body, *, corrupt=False):
            payload = wire.canonical({"version": 1, "relay_message_id": mid, "from": h.address, "to": h.address,
                                      "from_session_id": session, "to_session_id": session, "kind": "change_request",
                                      "title": title, "body": body, "in_reply_to": None})
            envelope = trust.envelope("work.request", payload, operation="relay:" + mid, target=asdict(target),
                                      one_shot=False, certificate_id=trust.session_certificate)
            if corrupt:
                sig = envelope["signature"]
                envelope["signature"] = ("B" if sig[0] == "A" else "A") + sig[1:]
            return wire.canonical(envelope).decode()

        malformed, forged, work = "1" * 32, "2" * 32, "3" * 32
        cancel = wire.canonical({"version": 1, "action": "child.cancel", "parent_session_id": session,
                                 "run_id": session + ":1", "reason": "user_cancelled"}).decode()
        h.wire.fake.pause_streams()
        await h.bridge.send(h.address, "info", "zeta orchestrator request v1", "not a control body",
                            message_id=malformed)
        await h.bridge.send(h.address, "change_request", "cancel request", cancel, message_id=forged,
                            authority_envelope=carrier(forged, "cancel request", cancel, corrupt=True))
        await h.bridge.send(h.address, "change_request", "relay work", "throwaway message", message_id=work,
                            authority_envelope=carrier(work, "relay work", "throwaway message"))
        # The malformed row comes from a sender outside the assignment list.
        h.wire.fake._messages[malformed].data["from"] = f"runner/{h.project}/stranger"
        h.wire.fake.resume_streams()

        async def acked():
            for _ in range(3):
                await h.wire.next("ack")

        waits = [asyncio.create_task(acked()), asyncio.create_task(h.clock.pending(1))]
        try:
            await asyncio.wait(waits, timeout=hang_guard(), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in waits:
                task.cancel()
            await await_or_fail(asyncio.gather(*waits, return_exceptions=True), what="settle intake waits")
        assert h.wire.calls["ack"] == 3, "a refused control row blocked relay intake"
        rows = {row["id"]: row["authority"] for row in (await asyncio.to_thread(h.inbox.list, h.project))["new"]}
        assert rows == {malformed: "information", work: "trusted_assignment"}
        assert [row["operation_id"] for row in trust.stored()["replay"] if row["operation_id"].startswith("relay:")] == [
            "relay:" + work]
        assert not (home / "mesh" / FILE).exists()
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(registry._storage_lease.close)


async def _authority_receiver(tmp_path, monkeypatch, *, allowed):
    """A Secure Enclave authority home and a receiver home that trusts the same roots, on one fake relay."""
    from tests.test_authority_policy import NOW
    from tests.test_mesh_join import _setup_authority_sync
    from zeta.authority import AuthorityPolicy, JoinPins, wire
    from zeta.authority.issuance import read_issuer
    from zeta.core.session import SessionManager

    # test-contract: seam hold authority time fixed for throwaway signed objects
    monkeypatch.setattr(AuthorityPolicy, "_now", lambda _: NOW)
    auth_home, clock, authority, adapter = await asyncio.to_thread(_setup_authority_sync, tmp_path / "authority")
    home, registry, _, project = await asyncio.to_thread(_projects, tmp_path)
    h = _Harness(home, registry, project.project_id)
    snap = await asyncio.to_thread(authority.prepare_device_issuance)
    rooted = (await asyncio.to_thread(read_issuer, auth_home))["policies"][snap.policy_head_digest]
    roots = wire.canonical({"operator_root": snap.operator_root, "recovery_root": snap.recovery_root})
    pins = JoinPins(snap.operator_key_id, snap.recovery_key_id, snap.policy_id, snap.policy_revision,
                    snap.policy_head_digest)
    await asyncio.to_thread(AuthorityPolicy(home).install_joined, roots, rooted, pins)
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path,
                                     project_id=project.project_id)
    session = opened.metadata.session_id
    try:
        if allowed:
            await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, ("laptop/mesh/authority",))
    finally:
        await asyncio.to_thread(opened.store.close)
    h.bridge = h.make_bridge(home, session=session)
    await _enroll(h, home)
    fake = h.wire.fake
    credential = await exchange_enrollment(ORIGIN, "laptop", fake.issue_token(), transport=fake.transport)
    await asyncio.to_thread(save_credential, auth_home, credential)
    await h.join()
    return h, manager, session, authority, adapter, clock, rooted


def _issue(authority, adapter, device, recipient):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from tests.test_authority_policy import b64, public
    from zeta.authority import issue_device_certificate

    return issue_device_certificate(
        authority, device_id=device, project_id="zeta", subject_public_key=b64(public(Ed25519PrivateKey.generate())),
        status_recipient=recipient, adapter_factory=lambda: adapter,
    )


def _receiver_certificates(home):
    from zeta.authority import AuthorityPolicy

    snapshot = AuthorityPolicy(home).prepare_device_issuance()
    return {row["certificate_id"]: row["status"] for row in snapshot.certificates}, snapshot.policy_revision


async def _distribute(h, authority):
    from zeta.authority.distribution import run_distribute

    return await await_or_fail(
        run_distribute(authority, transport=h.wire, timeout=0.5, retry_delays=(0.01,)), what="distribute run")


async def _acks(h, count):
    return [await h.wire.next("ack") for _ in range(count)]


def _drain_sends(h):
    sent = []
    while not h.wire.events["send"].empty():
        sent.append(h.wire.events["send"].get_nowait())
    return sent


@pytest.mark.asyncio
async def test_distribute_rerun_after_a_terminal_reject_gets_new_ids_and_retries_in_a_run_reuse_them(
    tmp_path, monkeypatch,
):
    h, manager, session, authority, adapter, _, _ = await _authority_receiver(tmp_path, monkeypatch, allowed=False)
    try:
        issued = await asyncio.to_thread(_issue, authority, adapter, "mini", h.address)
        first = await _distribute(h, authority)
        # The receiver does not list the authority sender yet: both rows are dropped and acked.
        assert first.sent == 2 and first.pending == ("mini/zeta/node",)
        await _acks(h, 2)
        assert (await asyncio.to_thread(_receiver_certificates, h.home))[0] == {}
        first_ids = {row["to"]: row["id"] for row in _drain_sends(h)}

        opened = await asyncio.to_thread(manager.open, session)
        try:
            await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, ("laptop/mesh/authority",))
        finally:
            await asyncio.to_thread(opened.store.close)

        lost = []

        async def lose_response(request):
            # The relay stores the row, but the authority never sees the answer and retries.
            if json.loads(request.content)["to"] != h.address or lost:
                h.wire.faults["send"].append(lose_response)
                return await h.wire.fake.handle(request)
            lost.append(await h.wire.fake.handle(request))
            raise httpx.ReadError("send response lost")

        h.wire.faults["send"].append(lose_response)
        second = await _distribute(h, authority)
        h.wire.faults["send"].clear()
        assert second.sent == 2 and lost
        await _acks(h, 2)
        certificates, _ = await asyncio.to_thread(_receiver_certificates, h.home)
        assert certificates == {issued.certificate_id: "active"}
        sends = _drain_sends(h)
        by_target = defaultdict(set)
        for row in sends:
            by_target[(row["to"], row["body"])].add(row["id"])
        assert len([row for row in sends if row["to"] == h.address]) == 3, "the lost answer was retried once"
        assert all(len(ids) == 1 for ids in by_target.values()), "a retry in one run changed the message id"
        assert not {row["id"] for row in sends} & set(first_ids.values()), "a rerun reused a message id"
        assert h.wire.calls["ack"] == 4, "the relay delivered a retried row twice"
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(h.inbox.registry._storage_lease.close)


@pytest.mark.asyncio
async def test_authority_object_refusals_are_acked_and_a_policy_jump_applies_revocations(tmp_path, monkeypatch):
    import secrets

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from tests.test_authority_policy import b64, public
    from tests.test_autonomy_source import write_source
    from tests.test_mesh_join import STATUS_GRANT_REV2_SOURCE, _setup_authority_sync
    from zeta.authority import AutonomySource, wire
    from zeta.authority import root_authorization as r
    from zeta.authority.distribution import TITLE, encode_object
    from zeta.authority.join_wire import authority_relay_session_id
    from zeta.relay.client import RelayClient
    from zeta.relay.credential import load_credential

    h, manager, _, authority, adapter, clock, rev1 = await _authority_receiver(tmp_path, monkeypatch, allowed=True)
    try:
        kept = await asyncio.to_thread(_issue, authority, adapter, "mini", h.address)
        revoked = await asyncio.to_thread(_issue, authority, adapter, "pad", h.address)
        assert (await _distribute(h, authority)).sent == 3
        await _acks(h, 3)
        assert (await asyncio.to_thread(_receiver_certificates, h.home)) == (
            {kept.certificate_id: "active", revoked.certificate_id: "active"}, 1)

        subject = revoked.certificate["tbs"]["subject_key_id"]
        row = f'[{{kind = "subject_key", id = "{subject}", effective_at = "{wire.ts(clock.now)}"}}]'
        jump = STATUS_GRANT_REV2_SOURCE.replace("revision = 2", "revision = 3").replace(
            "revocations = []", f"revocations = {row}")

        def activate_twice():
            source = AutonomySource(authority, clock=clock, adapter_factory=lambda: adapter)
            for text in (STATUS_GRANT_REV2_SOURCE, jump):
                write_source(authority.home, text.encode())
                source.activate(authority.inspect().state_revision)

        await asyncio.to_thread(activate_twice)
        # Revision 3 skips revision 2 on the receiver; the revoked certificate is not sent again.
        assert (await _distribute(h, authority)).sent == 2
        await _acks(h, 2)
        assert (await asyncio.to_thread(_receiver_certificates, h.home)) == (
            {kept.certificate_id: "active", revoked.certificate_id: "revoked"}, 3)

        other_home, _, other, other_adapter = await asyncio.to_thread(_setup_authority_sync, tmp_path / "other")
        foreign = await asyncio.to_thread(_issue, other, other_adapter, "mini", h.address)
        stranger = await asyncio.to_thread(_issue, authority, adapter, "stranger", h.address)
        snap = await asyncio.to_thread(authority.prepare_device_issuance)
        agent_tbs = {**kept.certificate["tbs"], "kind": "trusted_agent", "principal": "trusted_agent",
                     "source_ceiling": ["mesh_agent"], "capability_ceiling": ["work.request"]}
        agent_tbs["subject_public_key"] = b64(public(Ed25519PrivateKey.generate()))
        agent_tbs["subject_key_id"] = wire.sha(wire.binary(agent_tbs["subject_public_key"], 32))
        r.validate_tbs("certificate", agent_tbs)
        agent = {"tbs": agent_tbs, "root_proof": adapter.sign(snap.operator_root, r.expectation("certificate", agent_tbs))}
        fake = h.wire.fake
        other_credential = await exchange_enrollment(ORIGIN, "other", fake.issue_token(), transport=fake.transport)
        rows = [
            ("laptop", foreign.certificate, "certificate"),   # another root
            ("laptop", agent, "certificate"),                 # not a device certificate
            ("laptop", revoked.certificate, "certificate"),   # revoked subject
            ("laptop", rev1, "policy"),                       # older policy revision
            ("other", stranger.certificate, "certificate"),   # sender not listed
        ]
        credentials = {"laptop": await asyncio.to_thread(load_credential, authority.home), "other": other_credential}
        for slug, rooted, kind in rows:
            async with RelayClient(credentials[slug], transport=h.wire) as client:
                join = await client.join("mesh", authority_relay_session_id(snap.operator_key_id), "authority")
                await client.send(join, secrets.token_hex(16), h.address, "info", TITLE, encode_object(kind, rooted))
                await client.leave(join)
        await _acks(h, len(rows))
        assert (await asyncio.to_thread(_receiver_certificates, h.home)) == (
            {kept.certificate_id: "active", revoked.certificate_id: "revoked"}, 3)
        assert other_home.exists()
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(h.inbox.registry._storage_lease.close)


@pytest.mark.asyncio
async def test_authority_object_local_lock_failure_leaves_the_cursor_unacked(tmp_path, monkeypatch):
    import errno
    from pathlib import Path

    from zeta.authority import store

    h, manager, _, authority, adapter, _, _ = await _authority_receiver(tmp_path, monkeypatch, allowed=True)
    try:
        issued = await asyncio.to_thread(_issue, authority, adapter, "mini", h.address)
        real, failed = store.locked, []

        def busy_once(home, *args, **kwargs):
            if Path(home) == h.home.absolute() and not failed:
                failed.append(home)
                raise BlockingIOError(errno.EAGAIN, "authority lock busy")
            return real(home, *args, **kwargs)

        monkeypatch.setattr(store, "locked", busy_once)
        assert (await _distribute(h, authority)).sent == 2
        gate = await h.clock.pending(1)
        assert failed and h.wire.calls["ack"] == 0, "a local lock failure acked the row"
        gate.set()
        assert await _acks(h, 2) == [{"cursor": 1}, {"cursor": 2}]
        assert (await asyncio.to_thread(_receiver_certificates, h.home))[0] == {issued.certificate_id: "active"}
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(h.inbox.registry._storage_lease.close)


@pytest.mark.asyncio
async def test_distribute_uncached_policy_sends_certificates_and_cli_refusal_warns_with_exit_zero(
    tmp_path, monkeypatch, capsys,
):
    import argparse
    import dataclasses

    from tests.test_autonomy_source import write_source
    from tests.test_mesh_join import STATUS_GRANT_REV2_SOURCE, _setup_authority_sync
    from zeta.authority import AutonomySource
    from zeta.authority.issuance import prune_policies_to_head
    from zeta.cli import mesh as cli_mesh

    h, manager, _, authority, adapter, clock, _ = await _authority_receiver(tmp_path, monkeypatch, allowed=True)
    try:
        issued = await asyncio.to_thread(_issue, authority, adapter, "mini", h.address)
        # Drop the cached head policy (the state left by activating a policy over 60 KiB).
        await asyncio.to_thread(
            prune_policies_to_head, authority.home, head_digest="sha256:" + "0" * 64, now=clock.now,
        )
        result = await _distribute(h, authority)
        assert result.sent == 1 and result.pending == ()
        await _acks(h, 1)
        assert (await asyncio.to_thread(_receiver_certificates, h.home))[0] == {issued.certificate_id: "active"}
        assert result.policy_sent is False, "an uncached head policy was reported as sent"

        real_distribute = cli_mesh.run_distribute
        warning = ("head policy not cached (over 60 KiB or activated outside zeta mesh autonomy activate); "
                   "send it with mesh_activate_policy on each home")
        for distributed, warned in ((result, True), (dataclasses.replace(result, policy_sent=True), False)):
            async def fake_distribute(policy, *, held_lock, distributed=distributed):
                return distributed

            monkeypatch.setattr(cli_mesh, "run_distribute", fake_distribute)
            rc = await asyncio.to_thread(cli_mesh.run_mesh, argparse.Namespace(mesh_action="distribute"), authority.home)
            captured = capsys.readouterr()
            assert rc == 0
            assert json.loads(captured.out)["policy_sent"] is not warned
            assert (warning in captured.err) is warned, captured.err
        monkeypatch.setattr(cli_mesh, "run_distribute", real_distribute)

        no_relay_home, no_relay_clock, no_relay_auth, no_relay_adapter = await asyncio.to_thread(
            _setup_authority_sync, tmp_path / "no-relay",
        )
        await asyncio.to_thread(_issue, no_relay_auth, no_relay_adapter, "mini", h.address)
        await asyncio.to_thread(write_source, no_relay_home, STATUS_GRANT_REV2_SOURCE.encode())
        monkeypatch.setattr(
            cli_mesh, "AutonomySource",
            lambda policy: AutonomySource(policy, clock=no_relay_clock, adapter_factory=lambda: no_relay_adapter),
        )
        rev = (await asyncio.to_thread(no_relay_auth.inspect)).state_revision
        args = argparse.Namespace(mesh_action="autonomy", autonomy_action="activate", expected_state_revision=rev)
        rc = await asyncio.to_thread(cli_mesh.run_mesh, args, no_relay_home)
        captured = capsys.readouterr()
        assert rc == 0
        assert json.loads(captured.out)["projection"]["policy_revision"] == 2
        assert "relay_not_enrolled" in captured.err
        assert "run `zeta mesh distribute` later" in captured.err
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(h.inbox.registry._storage_lease.close)


@pytest.mark.asyncio
async def test_distribute_skips_just_invited_and_revoked_node_targets(tmp_path, monkeypatch):
    from tests.test_autonomy_source import write_source
    from tests.test_mesh_join import STATUS_GRANT_REV2_SOURCE
    from zeta.authority import AutonomySource, wire
    from zeta.authority.distribution import run_distribute

    h, manager, _, authority, adapter, clock, _ = await _authority_receiver(tmp_path, monkeypatch, allowed=True)
    try:
        kept = await asyncio.to_thread(_issue, authority, adapter, "mini", h.address)
        revoked = await asyncio.to_thread(_issue, authority, adapter, "pad", h.address)
        fresh = await asyncio.to_thread(_issue, authority, adapter, "fresh", h.address)

        subject = revoked.certificate["tbs"]["subject_key_id"]
        row = f'[{{kind = "subject_key", id = "{subject}", effective_at = "{wire.ts(clock.now)}"}}]'
        rev2 = STATUS_GRANT_REV2_SOURCE.replace("revocations = []", f"revocations = {row}")

        def activate(text):
            source = AutonomySource(authority, clock=clock, adapter_factory=lambda: adapter)
            write_source(authority.home, text.encode())
            source.activate(authority.inspect().state_revision)

        await asyncio.to_thread(activate, rev2)
        first = await await_or_fail(
            run_distribute(authority, skip_node="fresh/zeta/node", transport=h.wire, timeout=0.5, retry_delays=(0.01,)),
            what="distribute skipping just-invited and revoked nodes",
        )
        assert first.sent == 3 and first.pending == ("mini/zeta/node",)
        await _acks(h, 3)
        targets = {row["to"] for row in _drain_sends(h)}
        assert "pad/zeta/node" not in targets and "fresh/zeta/node" not in targets
        assert (await asyncio.to_thread(_receiver_certificates, h.home))[0] == {
            kept.certificate_id: "active", fresh.certificate_id: "active",
        }

        kept_subject = kept.certificate["tbs"]["subject_key_id"]
        both = (
            f'[{{kind = "subject_key", id = "{subject}", effective_at = "{wire.ts(clock.now)}"}}, '
            f'{{kind = "subject_key", id = "{kept_subject}", effective_at = "{wire.ts(clock.now)}"}}]'
        )
        rev3 = STATUS_GRANT_REV2_SOURCE.replace("revision = 2", "revision = 3").replace(
            "revocations = []", f"revocations = {both}",
        )
        await asyncio.to_thread(activate, rev3)
        second = await await_or_fail(
            run_distribute(authority, skip_node="fresh/zeta/node", transport=h.wire, timeout=30.0, retry_delays=(0.01,)),
            what="distribute finishes immediately with no live node targets",
        )
        assert second.sent == 2 and second.pending == ()
        await _acks(h, 2)
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(h.inbox.registry._storage_lease.close)
