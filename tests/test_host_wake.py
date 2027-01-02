"""The per-host wake channel through its public interface (ZETA-625, S1)."""

from __future__ import annotations

import asyncio
import errno
import gc
import os
import shutil
import socket
import sys
import tempfile
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path

import pytest
import pytest_asyncio

from tests.support.owned import await_or_fail, hang_guard
from zeta import host_wake
from zeta._unix_permissions import private_temp_parent
from zeta.host_wake import PollPace, WakeTopic
from zeta.locking._lease_release import drain_releases

pytestmark = pytest.mark.platform

_HOST = """
import asyncio, sys
from zeta import host_wake

async def main():
    home = sys.argv[1]
    subs = [
        await host_wake.subscribe(home, topic, lambda t=topic: print(int(t), flush=True))
        for topic in host_wake.WakeTopic
    ]
    print("ready", int(subs[0].live), flush=True)
    await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)
    for sub in subs:
        await sub.aclose()

asyncio.run(main())
"""

_WRITER = "import sys; from zeta import host_wake; host_wake.wake_hosts(sys.argv[1], host_wake.WakeTopic(int(sys.argv[2])))"


@pytest.fixture
def short_home() -> Iterator[Path]:
    """A home whose socket path fits sun_path on macOS and Linux."""
    parent = Path(tempfile.mkdtemp(prefix="zw", dir=private_temp_parent()))
    try:
        home = parent / "h"
        home.mkdir(mode=0o700)
        yield home
    finally:
        shutil.rmtree(parent, ignore_errors=True)


class _Calls:
    """Count one callback and let a test await its next call."""

    def __init__(self) -> None:
        self.count = 0
        self._changed = asyncio.Event()

    def __call__(self) -> None:
        self.count += 1
        self._changed.set()

    async def reach(self, count: int, what: str) -> None:
        async def wait() -> None:
            while self.count < count:
                self._changed.clear()
                await asyncio.wait_for(self._changed.wait(), hang_guard())

        await await_or_fail(wait(), what=what)


@pytest_asyncio.fixture
async def subscriptions() -> AsyncIterator[Callable[..., object]]:
    opened: list[host_wake.WakeSubscription] = []

    async def open_one(home: Path | str, topics: WakeTopic, callback: Callable[[], None]):
        sub = await host_wake.subscribe(home, topics, callback)
        opened.append(sub)
        return sub

    try:
        yield open_one
    finally:
        for sub in opened:
            await sub.aclose()


async def _run_writer(home: Path, topics: WakeTopic) -> None:
    process = await asyncio.create_subprocess_exec(sys.executable, "-c", _WRITER, str(home), str(int(topics)))
    assert await await_or_fail(process.wait(), what="writer process") == 0


class _HostProcess:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process

    async def line(self, what: str) -> str:
        assert self.process.stdout is not None
        return (await await_or_fail(self.process.stdout.readline(), what=what)).decode().strip()

    async def stop(self) -> None:
        if self.process.returncode is None:
            assert self.process.stdin is not None
            self.process.stdin.close()
            await await_or_fail(self.process.wait(), what="host process exit")


async def _start_host(home: Path) -> _HostProcess:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _HOST, str(home),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    host = _HostProcess(process)
    assert await host.line("host ready") == "ready 1"
    return host


def _sockets(home: Path) -> list[str]:
    return sorted(name for name in os.listdir(home / "run" / "wake") if name.endswith(".sock"))


def _own_socket(home: Path) -> Path:
    return home / "run" / "wake" / f"{os.getpid()}.sock"


def _flood(path: Path, payload: bytes) -> int:
    """Fill the receiver's queue without yielding to the loop.

    One sender can stop on its own send buffer first (Linux), so each round
    uses a fresh sender until a fresh sender's first datagram is refused: then
    the receiver queue itself is full.
    """
    senders: list[socket.socket] = []
    sent = 0
    try:
        while len(senders) < 200:
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sender.setblocking(False)
            senders.append(sender)
            round_sent = 0
            while round_sent < 10_000:
                try:
                    sender.sendto(payload, os.fspath(path))
                except OSError as exc:
                    assert exc.errno in {errno.EAGAIN, errno.ENOBUFS}, exc
                    break
                round_sent += 1
            if round_sent == 0:
                return sent
            sent += round_sent
    finally:
        for sender in senders:
            sender.close()
    raise AssertionError("the receiver queue never filled")


# -- channel ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cross_process_wake_calls_only_the_matching_topic(short_home, subscriptions) -> None:
    fleet, attention = _Calls(), _Calls()
    sub = await subscriptions(short_home, WakeTopic.FLEET, fleet)
    await subscriptions(short_home, WakeTopic.ATTENTION, attention)
    assert sub.live

    await _run_writer(short_home, WakeTopic.FLEET)

    await fleet.reach(1, "fleet wake")
    # One readable callback dispatches every matching topic at once.
    assert attention.count == 0


@pytest.mark.asyncio
async def test_local_dispatch_works_without_a_socket_and_any_home_spelling(tmp_path, subscriptions) -> None:
    home = tmp_path / ("long-" * 24) / "home"
    home.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(home.parent)
    inbox, barrier = _Calls(), _Calls()
    sub = await subscriptions(home, WakeTopic.INBOX, inbox)
    await subscriptions(home, WakeTopic.FLEET, barrier)
    assert not sub.live

    await asyncio.to_thread(host_wake.wake_hosts, alias / "home", WakeTopic.INBOX)
    await inbox.reach(1, "local inbox wake")
    await asyncio.to_thread(host_wake.wake_hosts, alias / "home", WakeTopic.FLEET)
    await barrier.reach(1, "barrier wake")
    assert inbox.count == 1


@pytest.mark.asyncio
async def test_batch_flushes_once_at_the_outermost_exit_of_its_own_thread(tmp_path, subscriptions) -> None:
    inbox, attention, barrier = _Calls(), _Calls(), _Calls()
    await subscriptions(tmp_path, WakeTopic.INBOX, inbox)
    await subscriptions(tmp_path, WakeTopic.ATTENTION, attention)
    barrier_seen = threading.Event()

    def on_barrier() -> None:
        barrier()
        barrier_seen.set()

    await subscriptions(tmp_path, WakeTopic.FLEET, on_barrier)
    inside: list[int] = []

    def other_thread() -> None:
        host_wake.mark(tmp_path, WakeTopic.ATTENTION)  # no batch on this thread: sends at once

    def writer() -> None:
        with host_wake.batch():
            host_wake.mark(tmp_path, WakeTopic.INBOX)
            with host_wake.batch():
                host_wake.mark(tmp_path, WakeTopic.INBOX)
            worker = threading.Thread(target=other_thread)
            worker.start()
            worker.join(hang_guard())
            # Local dispatch is FIFO on the loop: once the barrier ran, no INBOX call is queued.
            host_wake.wake_hosts(tmp_path, WakeTopic.FLEET)
            assert barrier_seen.wait(hang_guard()), "barrier wake never ran"
            inside.append(inbox.count)

    await asyncio.to_thread(writer)
    assert inside == [0]
    await inbox.reach(1, "batch flush")
    await attention.reach(1, "other thread's mark")
    barrier_seen.clear()
    await asyncio.to_thread(host_wake.wake_hosts, tmp_path, WakeTopic.FLEET)
    await barrier.reach(2, "second barrier")
    assert inbox.count == 1


@pytest.mark.asyncio
async def test_batch_flushes_marks_on_an_exception(tmp_path, subscriptions) -> None:
    inbox = _Calls()
    await subscriptions(tmp_path, WakeTopic.INBOX, inbox)

    def writer() -> None:
        with host_wake.batch():
            host_wake.mark(tmp_path, WakeTopic.INBOX)
            raise RuntimeError("after the write landed")

    with pytest.raises(RuntimeError, match="after the write landed"):
        await asyncio.to_thread(writer)
    await inbox.reach(1, "flush on error")


@pytest.mark.asyncio
async def test_a_failed_generation_write_wakes_nobody(short_home, subscriptions, monkeypatch) -> None:
    from zeta.project_inbox import InboxError, ProjectInbox
    from zeta.project_inbox_sent import generation
    from zeta.project_registry import ProjectRegistry

    registry = await asyncio.to_thread(ProjectRegistry, short_home / "projects")
    try:
        project = await asyncio.to_thread(registry.create_project, "wake", "wake")
        inbox = ProjectInbox(registry, sessions_root=short_home / "sessions")
        assert inbox.generation.enabled
        calls, barrier = _Calls(), _Calls()
        await subscriptions(short_home, WakeTopic.INBOX, calls)
        await subscriptions(short_home, WakeTopic.FLEET, barrier)
        real_publish = generation.atomic_publish_file

        def failing_publish(fd: int, name: str, *args, **kwargs) -> None:
            if name == "generation":
                raise OSError(errno.ENOSPC, "disk full")
            real_publish(fd, name, *args, **kwargs)

        message_id = await asyncio.to_thread(
            inbox.send_user,
            from_project=project.project_id, from_session="a" * 32,
            to_project=project.project_id, kind="info", title="t", body="b",
        )
        await calls.reach(1, "the send's wake")
        # test-contract: seam fail only the generation write of a real claim
        monkeypatch.setattr(generation, "atomic_publish_file", failing_publish)

        def claim_then_barrier() -> None:
            try:
                with pytest.raises((InboxError, OSError)):
                    inbox.claim(project.project_id, message_id, "c" * 32)
            finally:
                host_wake.wake_hosts(short_home, WakeTopic.FLEET)

        await asyncio.to_thread(claim_then_barrier)
        await barrier.reach(1, "barrier wake")
        assert calls.count == 1, "a failed generation write sent an INBOX wake"
    finally:
        await asyncio.to_thread(registry._storage_lease.close)


@pytest.mark.asyncio
async def test_a_wake_before_the_subscription_is_not_delivered(short_home, subscriptions) -> None:
    await asyncio.to_thread(host_wake.wake_hosts, short_home, WakeTopic.INBOX)
    inbox, barrier = _Calls(), _Calls()
    await subscriptions(short_home, WakeTopic.INBOX, inbox)
    await subscriptions(short_home, WakeTopic.FLEET, barrier)
    await _run_writer(short_home, WakeTopic.FLEET)
    await barrier.reach(1, "barrier wake")
    assert inbox.count == 0


@pytest.mark.asyncio
async def test_a_dead_host_costs_nothing_and_its_socket_is_pruned(short_home, subscriptions) -> None:
    dead, live = await _start_host(short_home), await _start_host(short_home)
    try:
        dead.process.kill()
        await await_or_fail(dead.process.wait(), what="killed host")
        stale = f"{dead.process.pid}.sock"
        assert stale in _sockets(short_home)

        await await_or_fail(
            asyncio.to_thread(host_wake.wake_hosts, short_home, WakeTopic.INBOX), what="wake past a dead host"
        )
        assert await live.line("live host wake") == str(int(WakeTopic.INBOX))

        sub = await subscriptions(short_home, WakeTopic.INBOX, _Calls())
        assert sub.live
        names = _sockets(short_home)
        assert stale not in names
        assert f"{live.process.pid}.sock" in names
        assert f"{os.getpid()}.sock" in names
    finally:
        await live.stop()


@pytest.mark.asyncio
async def test_a_stale_socket_with_our_pid_is_replaced(short_home, subscriptions) -> None:
    path = _own_socket(short_home)
    path.parent.mkdir(parents=True, mode=0o700)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    stale.bind(os.fspath(path))
    stale.close()

    inbox = _Calls()
    sub = await subscriptions(short_home, WakeTopic.INBOX, inbox)

    assert sub.live
    # Linux can reuse the freed inode number, so prove the replacement by delivery:
    # the stale file refused every datagram, the new socket delivers one.
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sender.sendto(bytes((int(WakeTopic.INBOX),)), os.fspath(path))
    finally:
        sender.close()
    await inbox.reach(1, "wake through the replaced socket")


@pytest.mark.asyncio
async def test_two_host_processes_each_get_one_callback_per_wake(short_home) -> None:
    hosts = [await _start_host(short_home), await _start_host(short_home)]
    try:
        await asyncio.to_thread(host_wake.wake_hosts, short_home, WakeTopic.FLEET)
        await asyncio.to_thread(host_wake.wake_hosts, short_home, WakeTopic.UPGRADE)
        for host in hosts:
            # A duplicate FLEET call would come before the UPGRADE line.
            assert await host.line("first wake") == str(int(WakeTopic.FLEET))
            assert await host.line("second wake") == str(int(WakeTopic.UPGRADE))
    finally:
        for host in hosts:
            await host.stop()


@pytest.mark.asyncio
async def test_two_loops_share_one_socket_and_the_reader_moves_on_close(short_home) -> None:
    here = _Calls()
    other_calls: list[int] = []
    other_called = threading.Event()
    ready = threading.Event()
    stop = threading.Event()
    other_error: list[BaseException] = []

    def on_other() -> None:
        other_calls.append(1)
        other_called.set()

    def run_other() -> None:
        async def main() -> None:
            sub = await host_wake.subscribe(short_home, WakeTopic.INBOX, on_other)
            ready.set()
            await asyncio.get_running_loop().run_in_executor(None, stop.wait)
            await sub.aclose()

        try:
            asyncio.run(main())
        except BaseException as exc:  # noqa: BLE001 - reported by the test thread
            other_error.append(exc)
            ready.set()

    first = await host_wake.subscribe(short_home, WakeTopic.INBOX, here)
    thread = threading.Thread(target=run_other)
    thread.start()
    try:
        assert await await_or_fail(asyncio.to_thread(ready.wait, hang_guard()), what="second loop subscribed")
        assert not other_error
        assert _sockets(short_home) == [f"{os.getpid()}.sock"]

        await _run_writer(short_home, WakeTopic.INBOX)
        await here.reach(1, "reader loop callback")
        assert await asyncio.to_thread(other_called.wait, hang_guard()), "other loop was not called"

        await first.aclose()  # the reader loop's subscription: the reader moves
        other_called.clear()
        await _run_writer(short_home, WakeTopic.INBOX)
        assert await asyncio.to_thread(other_called.wait, hang_guard()), "reader did not move"
        assert here.count == 1
        assert len(other_calls) == 2
    finally:
        stop.set()
        await asyncio.to_thread(thread.join, hang_guard())
        await first.aclose()
    assert not other_error


@pytest.mark.asyncio
async def test_a_full_queue_that_dropped_a_topic_dispatches_every_topic(short_home, subscriptions) -> None:
    inbox = _Calls()
    sub = await subscriptions(short_home, WakeTopic.INBOX, inbox)
    assert sub.live
    # No await between the flood and the dropped byte, so the reader cannot drain.
    sent = _flood(_own_socket(short_home), bytes((int(WakeTopic.FLEET),)))
    assert sent >= 8
    dropped = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    dropped.setblocking(False)
    try:
        with pytest.raises(OSError):
            dropped.sendto(bytes((int(WakeTopic.INBOX),)), os.fspath(_own_socket(short_home)))
    finally:
        dropped.close()

    await inbox.reach(1, "all-topics dispatch after a drop")


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"", b"\xff\xff", b"\x00", b"\x40"])
async def test_an_unknown_datagram_means_every_topic(short_home, subscriptions, payload) -> None:
    inbox = _Calls()
    await subscriptions(short_home, WakeTopic.INBOX, inbox)
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sender.sendto(payload, os.fspath(_own_socket(short_home)))
    finally:
        sender.close()
    await inbox.reach(1, "all-topics dispatch")


@pytest.mark.asyncio
async def test_a_flood_coalesces_into_few_callbacks(short_home, subscriptions) -> None:
    inbox = _Calls()
    await subscriptions(short_home, WakeTopic.INBOX, inbox)
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sender.setblocking(False)
    delivered = 0
    try:
        for _ in range(1_000):
            try:
                sender.sendto(bytes((int(WakeTopic.INBOX),)), os.fspath(_own_socket(short_home)))
            except OSError:
                continue
            delivered += 1
    finally:
        sender.close()
    await inbox.reach(1, "flood callback")
    barrier = _Calls()
    await subscriptions(short_home, WakeTopic.FLEET, barrier)
    await _run_writer(short_home, WakeTopic.FLEET)
    await barrier.reach(1, "barrier after the flood")
    assert inbox.count <= delivered // 64 + 2


@pytest.mark.asyncio
async def test_an_unsafe_wake_directory_is_neither_bound_nor_written(short_home, subscriptions) -> None:
    directory = short_home / "run" / "wake"
    directory.mkdir(parents=True, mode=0o700)
    directory.chmod(0o755)
    # A socket some other owner left in the open directory.
    planted = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    planted.setblocking(False)
    planted.bind(os.fspath(directory / "1.sock"))
    try:
        sub = await subscriptions(short_home, WakeTopic.INBOX, _Calls())
        assert not sub.live
        await asyncio.to_thread(host_wake.wake_hosts, short_home, WakeTopic.INBOX)
        with pytest.raises(BlockingIOError):
            planted.recv(16)
    finally:
        planted.close()


@pytest.mark.asyncio
async def test_a_symlinked_wake_directory_is_not_bound(short_home, subscriptions) -> None:
    target = short_home / "elsewhere"
    target.mkdir(mode=0o700)
    (short_home / "run").mkdir(mode=0o700)
    (short_home / "run" / "wake").symlink_to(target)
    sub = await subscriptions(short_home, WakeTopic.INBOX, _Calls())
    assert not sub.live
    assert os.listdir(target) == []


@pytest.mark.asyncio
async def test_a_home_too_long_for_sun_path_is_not_live(tmp_path, subscriptions) -> None:
    home = tmp_path / ("x" * 120)
    home.mkdir()
    sub = await subscriptions(home, WakeTopic.INBOX, _Calls())
    assert not sub.live


@pytest.mark.asyncio
async def test_verify_rebinds_a_removed_socket(short_home, subscriptions) -> None:
    inbox = _Calls()
    sub = await subscriptions(short_home, WakeTopic.INBOX, inbox)
    _own_socket(short_home).unlink()
    await sub.verify()
    assert sub.live
    assert _own_socket(short_home).exists()
    await _run_writer(short_home, WakeTopic.INBOX)
    await inbox.reach(1, "wake after rebind")


@pytest.mark.asyncio
async def test_a_subscribe_racing_the_last_close_joins_the_registered_host(short_home, subscriptions, monkeypatch) -> None:
    old = await subscriptions(short_home, WakeTopic.INBOX, _Calls())
    attached, proceed = threading.Event(), threading.Event()
    real_attach = host_wake._attach
    calls = 0

    def attach(home: Path | str) -> object:
        nonlocal calls
        calls += 1
        host = real_attach(home)
        if calls == 1:
            attached.set()
            assert proceed.wait(hang_guard()), "the test never released the first attach"
        return host

    # test-contract: seam park the new subscribe between its attach and the registry lock
    monkeypatch.setattr(host_wake, "_attach", attach)
    inbox = _Calls()
    opening = asyncio.ensure_future(subscriptions(short_home, WakeTopic.INBOX, inbox))
    try:
        assert await await_or_fail(asyncio.to_thread(attached.wait, hang_guard()), what="first attach")
        await old.aclose()  # the last other subscriber detaches the host just joined
    finally:
        proceed.set()
    sub = await await_or_fail(opening, what="subscribe after the race")

    assert sub.live, "the new subscription joined the detached, closed host"
    host_wake.wake_hosts(short_home, WakeTopic.INBOX)
    await inbox.reach(1, "same-process wake of the raced subscription")


@pytest.mark.asyncio
async def test_a_queued_release_after_a_rebind_of_the_same_path_keeps_the_live_socket(short_home, subscriptions) -> None:
    first = await host_wake.subscribe(short_home, WakeTopic.INBOX, _Calls())
    await first.aclose()
    inbox = _Calls()
    sub = await subscriptions(short_home, WakeTopic.INBOX, inbox)
    path = _own_socket(short_home)
    info = os.lstat(path)
    # The old release runs late and Linux reused the freed inode number: its
    # identity now matches the live socket's.
    await asyncio.to_thread(host_wake._release, path, (info.st_dev, info.st_ino))

    assert path.exists(), "a queued release unlinked the live socket"
    assert sub.live
    await _run_writer(short_home, WakeTopic.INBOX)
    await inbox.reach(1, "cross-process wake after the late release")


@pytest.mark.asyncio
async def test_subscribe_and_aclose_do_their_filesystem_work_off_the_loop(short_home, monkeypatch) -> None:
    loop_thread = threading.get_ident()
    seen: dict[str, int] = {}
    real_prepare, real_unlink = host_wake.prepare_socket_directory, host_wake._unlink_if_owned

    def prepare(path: Path) -> None:
        seen["prepare"] = threading.get_ident()
        real_prepare(path)

    def unlink(path: Path, identity: tuple[int, int]) -> None:
        seen["unlink"] = threading.get_ident()
        real_unlink(path, identity)

    # test-contract: seam record the thread of the directory proof and the identity unlink
    monkeypatch.setattr(host_wake, "prepare_socket_directory", prepare)
    # test-contract: seam record the thread of the identity unlink
    monkeypatch.setattr(host_wake, "_unlink_if_owned", unlink)
    sub = await host_wake.subscribe(short_home, WakeTopic.INBOX, _Calls())
    assert sub.live
    await sub.aclose()
    assert not _own_socket(short_home).exists()
    assert seen["prepare"] != loop_thread
    assert seen["unlink"] != loop_thread


def test_a_leaked_subscription_is_released_at_a_safe_point_not_in_its_finalizer(short_home) -> None:
    async def leak() -> None:
        sub = await host_wake.subscribe(short_home, WakeTopic.INBOX, lambda: None)
        assert sub.live

    asyncio.run(leak())  # the loop closes with the subscription never closed
    gc.collect()
    # The finalizer only queued the release: the socket is still bound.
    assert _own_socket(short_home).exists()
    drain_releases()
    assert not _own_socket(short_home).exists()


# -- pace ------------------------------------------------------------------------


class _Sub:
    def __init__(self, live: bool = True) -> None:
        self.live = live
        self.verified = 0

    async def verify(self) -> None:
        self.verified += 1


def _gate_cool(pace: PollPace) -> list[int]:
    entries: list[int] = []

    async def cool() -> None:
        entries.append(1)

    # test-contract: seam the cooldown sleep runs through one private coroutine
    pace._cool = cool  # type: ignore[method-assign]
    return entries


@pytest.mark.asyncio
async def test_pace_first_period_is_fast_and_does_not_cool() -> None:
    pace = PollPace(2)
    cooled = _gate_cool(pace)
    event = asyncio.Event()
    event.set()
    assert pace.period(_Sub()) == 2
    assert await await_or_fail(pace.wait(event, _Sub()), what="woken wait") is True
    assert cooled == []


def test_pace_holds_after_an_unannounced_find(monkeypatch) -> None:
    pace = PollPace(2)
    pace.passed(found=True, retry=False)
    pace.passed(found=False, retry=False)
    assert pace.period(_Sub()) == 2
    # test-contract: seam an expired hold without waiting 10 minutes
    monkeypatch.setattr(host_wake, "HOLD_SECONDS", 0)
    pace.passed(found=True, retry=False)
    pace.passed(found=False, retry=False)
    assert pace.period(_Sub()) == 30


@pytest.mark.asyncio
async def test_pace_announced_find_starts_no_hold() -> None:
    pace = PollPace(2)
    event = asyncio.Event()
    event.set()
    await await_or_fail(pace.wait(event, _Sub()), what="woken wait")
    pace.passed(found=True, retry=False)
    pace.passed(found=False, retry=False)
    assert pace.hold_until == 0
    assert pace.period(_Sub()) == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["retry", "failed", "found", "not-live"])
async def test_pace_busy_or_not_live_stays_fast_and_failures_cool(outcome: str) -> None:
    pace = PollPace(2)
    cooled = _gate_cool(pace)
    sub = _Sub(live=outcome != "not-live")
    pace.passed(
        found=outcome == "found", retry=outcome == "retry", failed=outcome == "failed"
    )
    assert pace.period(sub) == 2
    event = asyncio.Event()
    if outcome in {"retry", "failed"}:
        # A wake during the cooldown is kept for the next pass, never acted on early.
        event.set()
        assert await await_or_fail(pace.wait(event, sub), what="cooldown wait") is True
        assert cooled == [1]
        assert not event.is_set()
        # Without a wake the cooldown returns unwoken, still without waiting on the event.
        pace.passed(found=False, retry=outcome == "retry", failed=outcome == "failed")
        assert await await_or_fail(pace.wait(event, sub), what="cooldown wait") is False
        assert cooled == [1, 1]
    else:
        assert cooled == []


@pytest.mark.parametrize(("fast", "backstop"), [(0.01, 0.3), (1, 30), (2, 30), (3600, 3600)])
def test_pace_backstop_formula(fast: float, backstop: float) -> None:
    pace = PollPace(fast)
    pace.passed(found=False, retry=False)
    assert pace.period(_Sub()) == pytest.approx(backstop)
