"""Serve re-hosts roles with live lanes: crash, takeover, grace and the upgrade fence.

Hosts are real processes or real serve and TUI opens; the lease, the claim and
the role document are real. Ticks are injected (`REOPEN_INTERVAL`), never slept.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import threading
from contextlib import AsyncExitStack
from types import SimpleNamespace

import pytest

from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.processes import child_handshake
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import AccountId
from zeta.cli.main import build_parser
from zeta.core.child_spawn_operation import RepositoryIdentity, WorktreeReservation
from zeta.core.session import SessionManager
from zeta.durable_roles import claim_role, host, lane_control, read_roles
from zeta.durable_roles.host import root_owned
from zeta.durable_roles.lane_commands import CreateLane
from zeta.durable_roles.lane_control import commit_lane
from zeta.durable_roles.lanes import LaneState, LaneWorktree
from zeta.durable_roles.recovery import RoleHost
from zeta.durable_roles.serve_reopen import RoleReopen
from zeta.server import role_hosting
from zeta.server.server import ZetaServer
from zeta.tui.bootstrap import create_app

pytest_plugins = ("tests.support.socket_fixtures",)
pytestmark = [pytest.mark.platform, pytest.mark.asyncio]
ROLE, OTHER = "a" * 32, "d" * 32
MODEL = "gpt-5.6-sol"
FEATURES = ("durable_roles_v1",)
TICK = 0.02


def backend(*args, **kwargs):
    fake = FakeBackend([])
    fake.model, fake.provider = MODEL, "codex"
    return fake, MODEL


def _lane(lane_id: str, role_id: str) -> LaneState:
    # The worktree does not exist: the re-hosted supervisor holds the lane, which keeps the role live.
    return LaneState(
        lane_id, "lane", ("ZETA-1",), role_id,
        LaneWorktree(
            RepositoryIdentity("/private/repo", "/private/repo/.git", 1, 2),
            WorktreeReservation(lane_id[:8], f"/private/repo/.worktrees/{lane_id[:8]}", "topic", "main", "4" * 40),
            "5" * 64,
        ),
        "lead", "profile", "default",
    )


@pytest.fixture
async def role_home(tmp_path, monkeypatch):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (await asyncio.to_thread(registry.create_project, "role fixture", "runtime", tmp_path)).project_id
    # test-contract: seam no network provider; keep the real open, claim and runtime lifecycle.
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)
    monkeypatch.setattr("zeta.durable_roles.serve_reopen.REOPEN_INTERVAL", TICK)
    opens: list[str] = []
    real_open = role_hosting.ServeRoleHosting.open_root

    async def counted_open(self, root_id):
        opens.append(root_id)
        return await real_open(self, root_id)

    # test-contract: seam count the tick's opens; the open itself is the production path.
    monkeypatch.setattr(role_hosting.ServeRoleHosting, "open_root", counted_open)

    async def create():
        opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project)
        opened.store.close()
        return opened.metadata.session_id

    def adopt(role_id, root, lane_id):
        with claim_role(registry, project, role_id) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=root, refs=(), permit=host.host_permit)
        record = read_roles(registry, project)[role_id]
        commit_lane(
            registry, project, record, lane_id, CreateLane(_lane(lane_id, role_id)),
            sessions_dir=manager.sessions_dir, retries=0,
        )

    root = await create()
    await asyncio.to_thread(adopt, ROLE, root, "e" * 32)
    return SimpleNamespace(
        home=home, manager=manager, project=project, root=root, create=create, adopt=adopt, opens=opens,
        tmp_path=tmp_path,
    )


async def _serve(stack, env):
    socket_path = short_socket_path(env.home)
    server = await asyncio.to_thread(
        ZetaServer, home=env.home, cwd=env.tmp_path, socket_path=socket_path, backend_factory=backend,
        provider="codex", model=MODEL,
    )
    stack.push_async_callback(server.close)
    await server.start()
    run = env.home / "run"
    run.mkdir(mode=0o700, exist_ok=True)
    (run / "serve.sock").symlink_to(socket_path)
    return server


async def _client(stack, server):
    client = await connect_replay(server, "unix")
    stack.push_async_callback(client.close)
    await negotiate(client, extra=FEATURES, protocol_version="1.2")
    return client


async def _ticks(server, count: int) -> None:
    reopen = server.role_hosting.reopen
    target = reopen.ticks + count
    while reopen.ticks < target:
        reopen.ticked.clear()
        await await_or_fail(reopen.ticked.wait(), what="reopen tick")


async def _until_hosted(server, root) -> int:
    """Ticks until serve hosts `root`."""
    reopen = server.role_hosting.reopen
    start = reopen.ticks
    while server.controllers.resident(root) is None:
        await _ticks(server, 1)
        assert reopen.ticks - start < 200, "serve never re-hosted the role"
    return reopen.ticks - start


_HOLDER = """
import os, signal, sys
from pathlib import Path
from zeta.core.session_execution import OwnerHint, SessionExecutionLease
from zeta.core.session_files import session_directory

home, root, surface = sys.argv[1:]
with session_directory(Path(home) / 'sessions', root, lifetime=True) as (_, fd):
    lease = SessionExecutionLease.acquire(fd, session_id=root, owner=OwnerHint(surface))
    os.write(int(os.environ['ZETA_TEST_READY_FD']), b'ZETA_TEST_READY\\n')
    signal.pause()
"""


def _hold(handshake, home, root, surface="tui"):
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(home), root, surface],
        env={**os.environ, **handshake.child_env(), "ZETA_HOME": str(home)}, pass_fds=handshake.pass_fds,
    )
    handshake.wait_sync(process=child, timeout=hang_guard())
    return child


async def _sigkill(child) -> None:
    child.send_signal(signal.SIGKILL)
    assert await asyncio.to_thread(child.wait, hang_guard()) == -signal.SIGKILL


def _assert_role_host(server, root) -> None:
    record = server.controllers.resident(root)
    assert record is not None and record.runtime.opened.record.role_id == ROLE
    assert record.runtime.loop._lane_supervisor is not None


async def test_serve_start_reopens_a_root_whose_host_was_sigkilled_mid_lead(role_home):
    env = role_home
    with child_handshake() as handshake:
        child = await asyncio.to_thread(_hold, handshake, env.home, env.root)
        await _sigkill(child)
    async with AsyncExitStack() as stack:
        server = await _serve(stack, env)
        ticks = await _until_hosted(server, env.root)
        # Never on the first tick at start: two free ticks, then one open.
        assert ticks >= 1
        _assert_role_host(server, env.root)
        await _ticks(server, 3)
        assert env.opens == [env.root]


async def test_tui_host_sigkilled_while_serve_runs_is_reopened_once_within_two_ticks(role_home):
    env = role_home
    with child_handshake() as handshake:
        child = await asyncio.to_thread(_hold, handshake, env.home, env.root)
        try:
            async with AsyncExitStack() as stack:
                server = await _serve(stack, env)
                await _ticks(server, 4)
                assert env.opens == [] and server.controllers.resident(env.root) is None
                await _sigkill(child)
                # The tick running at the kill may still see the lease; then two free ticks.
                assert await _until_hosted(server, env.root) <= 3
                _assert_role_host(server, env.root)
                await _ticks(server, 3)
                assert env.opens == [env.root]
        finally:
            if child.poll() is None:
                child.kill()
                await asyncio.to_thread(child.wait, hang_guard())


async def test_released_root_is_not_rehosted_in_the_grace_and_the_tui_takeover_wins(role_home, monkeypatch):
    env = role_home
    async with AsyncExitStack() as stack:
        server = await _serve(stack, env)
        await _until_hosted(server, env.root)
        # test-contract: seam the serve host runs in this process; name it as the external serve it stands for.
        monkeypatch.setattr(host, "_holder", lambda _sessions, _root: ("serve", os.getpid()))
        client = await _client(stack, server)
        reply = await await_or_fail(
            client.request(2, "role_release", {"role_id": ROLE, "root_id": env.root}), what="release",
        )
        assert reply["result"] == {"released": True}, reply
        # The window between the release and the opener's claim: forced ticks open nothing.
        for _ in range(3):
            await server.role_hosting.reopen.tick()
        assert server.controllers.resident(env.root) is None and env.opens == [env.root]
        args = build_parser().parse_args(["--resume", env.root, "--provider", "codex"])
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        assert app.loop._role_opened.record.role_id == ROLE
        await _ticks(server, 3)
        assert server.controllers.resident(env.root) is None and env.opens == [env.root]


async def test_serve_role_open_takes_over_a_resident_while_ticks_run(role_home, monkeypatch):
    env = role_home
    proving = threading.Event()

    def proved(_home, _root, pid):
        proving.set()
        return pid == child.pid

    # test-contract: seam the resident health record; the signal and lease wait are real.
    monkeypatch.setattr(host, "_resident_proved", proved)
    with child_handshake() as handshake:
        child = await asyncio.to_thread(_hold, handshake, env.home, env.root, "headless")
        try:
            async with AsyncExitStack() as stack:
                server = await _serve(stack, env)
                client = await _client(stack, server)
                request = asyncio.create_task(client.request(2, "role_open", {"role_id": ROLE}))
                await await_or_fail(asyncio.to_thread(proving.wait, hang_guard()), what="takeover started")
                # Ticks forced while the takeover waits for the resident to exit.
                for _ in range(3):
                    await server.role_hosting.reopen.tick()
                reply = await await_or_fail(request, what="role_open")
                assert reply.get("result", {}).get("took_over") == {"surface": "headless", "pid": child.pid}, reply
                await _ticks(server, 3)
                assert env.opens == []
            assert await asyncio.to_thread(child.wait, hang_guard()) == -signal.SIGTERM
        finally:
            if child.poll() is None:
                child.kill()
                await asyncio.to_thread(child.wait, hang_guard())


async def test_another_roles_takeover_does_not_stop_the_tick(role_home, monkeypatch):
    env = role_home
    other_root = await env.create()
    await asyncio.to_thread(env.adopt, OTHER, other_root, "f" * 32)
    async with AsyncExitStack() as stack:
        server = await _serve(stack, env)
        await _until_hosted(server, env.root)
        await _until_hosted(server, other_root)
        # test-contract: seam the serve host runs in this process; name it as the external serve it stands for.
        monkeypatch.setattr(host, "_holder", lambda _sessions, _root: ("serve", os.getpid()))
        client = await _client(stack, server)
        reply = await await_or_fail(
            client.request(2, "role_release", {"role_id": OTHER, "root_id": other_root}), what="release",
        )
        assert reply["result"] == {"released": True}, reply
        reopen = server.role_hosting.reopen
        await _ticks(server, 3)
        assert not server.role_hosting.host.paused and not reopen._task.done()
        _assert_role_host(server, env.root)
        assert server.controllers.resident(other_root) is None
        assert sorted(env.opens) == sorted([env.root, other_root])


async def test_a_root_that_cannot_open_is_a_hello_notice(role_home):
    env = role_home
    missing = await env.create()
    await asyncio.to_thread(env.adopt, OTHER, missing, "f" * 32)
    # The root's session is gone: its lease reads free, and its open fails.
    sessions = env.manager.sessions_dir
    (sessions / missing).rename(sessions.parent / "moved-away")
    async with AsyncExitStack() as stack:
        server = await _serve(stack, env)
        await _until_hosted(server, env.root)
        for _ in range(200):
            if server.role_hosting.notices():
                break
            await _ticks(server, 1)
        assert server.role_hosting.notices(), "the failed open never became a notice"
        client = await connect_replay(server, "unix")
        stack.push_async_callback(client.close)
        hello = await negotiate(client, extra=FEATURES, protocol_version="1.2")
        notices = hello["result"]["notices"]
        assert any(notice.startswith(f"role {OTHER} could not reopen: ") for notice in notices), notices


async def test_tui_start_names_the_unhosted_role_and_hosts_nothing(role_home):
    env = role_home
    other = await env.create()
    args = build_parser().parse_args(["--resume", other, "--provider", "codex"])
    async with AsyncExitStack() as stack:
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        assert f"role {ROLE[:8]} has live lanes and no host: zeta --role {ROLE}" in app._startup_notices
        assert app.loop._lane_supervisor is None
        assert not await asyncio.to_thread(root_owned, env.manager.sessions_dir, env.root)


class _FencedHost:
    """A re-host target whose open the test releases, to close the fence while it is in flight."""

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.admitted: list[object] = []
        self.closed: list[object] = []

    def hosted_roots(self):
        return frozenset()

    async def open_root(self, root_id):
        self.started.set()
        await await_or_fail(self.release.wait(), what="open released by the test")
        return root_id

    def admit(self, opened):
        self.admitted.append(opened)

    async def close_unadmitted(self, opened):
        self.closed.append(opened)


async def test_fence_closing_while_an_open_is_in_flight_closes_it_unadmitted(role_home):
    env = role_home
    target = _FencedHost()
    fence = RoleHost(lambda: ())
    reopen = RoleReopen(target, env.manager.project_registry, env.manager.sessions_dir, paused=lambda: fence.paused)
    fence.reopen = reopen
    await reopen.tick()
    assert target.started.is_set() is False and fence.inventory() == ()
    tick = asyncio.create_task(reopen.tick())
    try:
        await await_or_fail(target.started.wait(), what="open in flight")
        fence.pause()
        assert fence.inventory() is None, "the drain proof waits for the open in flight"
        target.release.set()
        await await_or_fail(tick, what="tick returns")
    finally:
        tick.cancel()
        await await_or_fail(asyncio.gather(tick, return_exceptions=True), what="tick drained")
    assert target.closed == [env.root] and target.admitted == []
    assert fence.inventory() == ()


async def test_a_paused_tick_opens_nothing_and_resume_reuses_the_one_worker(role_home):
    env = role_home
    target = _FencedHost()
    target.release.set()
    fence = RoleHost(lambda: ())
    reopen = RoleReopen(target, env.manager.project_registry, env.manager.sessions_dir, paused=lambda: fence.paused)
    reopen.interval = TICK
    fence.reopen = reopen
    fence.pause()
    reopen.start()
    try:
        for _ in range(5):
            if reopen.ticks >= 5:
                break
            reopen.ticked.clear()
            await await_or_fail(reopen.ticked.wait(), what="paused tick")
        assert reopen.ticks >= 5
        # A host that drains for an upgrade keeps its role: the paused tick never opened it.
        assert target.admitted == [] and not target.started.is_set()
        worker = reopen._task
        fence.resume()
        for _ in range(200):
            if target.admitted:
                break
            reopen.ticked.clear()
            await await_or_fail(reopen.ticked.wait(), what="resumed tick")
        assert reopen._task is worker and target.admitted == [env.root]
    finally:
        await reopen.close()


async def _until_lane_held(server, env):
    """Rescans until the re-hosted supervisor holds the lead: the fixture's lane worktree does not exist."""
    supervisor = server.controllers.resident(env.root).runtime.loop._lane_supervisor
    registry = env.manager.project_registry
    for _ in range(200):
        supervisor.settled.clear()
        record = (await asyncio.to_thread(read_roles, registry, env.project))[ROLE]
        if record.lanes[0].lead is not None and record.lanes[0].lead.hold_reason is not None:
            return record
        await await_or_fail(supervisor.settled.wait(), what="the supervisor settles the lane")
    raise AssertionError(f"the supervisor never held the lead: {record.lanes[0]}")


async def test_serve_state_lanes_and_lane_mutate_over_the_unix_socket(role_home):
    env = role_home
    lane_id = "e" * 32
    async with AsyncExitStack() as stack:
        server = await _serve(stack, env)
        await _until_hosted(server, env.root)
        # The supervisor reserves and holds the lead on hosting; a queue edit is never retried past it.
        await _until_lane_held(server, env)
        client = await _client(stack, server)
        rows = (await await_or_fail(client.request(2, "state_lanes", {}), what="state_lanes"))["result"]["lanes"]
        assert [(row["lane_id"], row["role_id"], row["queue"]) for row in rows] == [(lane_id, ROLE, ["ZETA-1"])]
        reply = await await_or_fail(client.request(3, "lane_mutate", {
            "action": "queue", "lane_id": lane_id, "tickets": ["ZETA-1", "ZETA-2"],
        }), what="lane_mutate queue")
        assert reply["result"]["lane"]["queue"] == ["ZETA-1", "ZETA-2"], reply
        bad = await await_or_fail(client.request(4, "lane_mutate", {"action": "explode", "lane_id": lane_id}), what="bad")
        assert bad["error"]["code"] == -32602, bad
        rows = (await await_or_fail(client.request(5, "state_lanes", {}), what="state_lanes"))["result"]["lanes"]
        assert rows[0]["queue"] == ["ZETA-1", "ZETA-2"]


async def test_serve_lane_mutate_queue_from_a_stale_read_returns_role_conflict_with_the_fresh_queue(role_home, monkeypatch):
    env = role_home
    lane_id = "e" * 32
    registry = env.manager.project_registry
    stale = await asyncio.to_thread(read_roles, registry, env.project)
    async with AsyncExitStack() as stack:
        server = await _serve(stack, env)
        await _until_hosted(server, env.root)
        fresh = await _until_lane_held(server, env)
        assert fresh.revision > stale[ROLE].revision
        reads = []

        def stale_once(*args):
            reads.append(args)
            return stale if len(reads) == 1 else read_roles(*args)

        # test-contract: seam the handler reads the role before the supervisor's commits, as in a lost race.
        monkeypatch.setattr(lane_control, "read_roles", stale_once)
        client = await _client(stack, server)
        reply = await await_or_fail(client.request(2, "lane_mutate", {
            "action": "queue", "lane_id": lane_id, "tickets": ["ZETA-1", "ZETA-2"],
        }), what="stale lane_mutate queue")
        assert reply["error"]["code"] == -32005 and reply["error"]["data"]["queue"] == ["ZETA-1"], reply
        assert reply["error"]["data"]["revision"] == fresh.revision, reply
        after = (await asyncio.to_thread(read_roles, registry, env.project))[ROLE]
        assert after.revision == fresh.revision and after.lanes[0].queue == ("ZETA-1",)
