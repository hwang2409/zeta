"""`zeta upgrade` coordinator on disposable homes and Git checkouts; never ~/.zeta.

The storage transaction is the real slice-1 worker in a subprocess; only its
failure points are injected. Hosts take part through `upgrade.watch` in this
process, with the real receipts the parked waiter and the relaunch read.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import pytest

from tests.support.owned import await_or_fail, hang_guard, owned_app
from zeta import storage_format
from zeta.upgrade import _launch, coordinator, watch
from zeta.upgrade import lifecycle as life
from zeta.upgrade._install import Install
from zeta.upgrade.report import render_plan, render_status

pytestmark = pytest.mark.platform

OLD_EPOCH, TARGET_EPOCH = 18, 19
FAST = coordinator.Timing(drain=hang_guard(10), outcome=hang_guard(30), reopen=0.2, settle=0.2)
FAIL_BEFORE_BACKUP = '''
from types import SimpleNamespace
backup.os.fstatvfs = lambda fd: SimpleNamespace(f_frsize=4096, f_bavail=(20 << 30) // 4096)
'''
FAIL_AFTER_BACKUP = '''
from zeta import storage_format as storage
def fail(*args, **kwargs):
    raise OSError('injected migration failure')
storage._advance_locked = fail
'''


@dataclass(frozen=True)
class FixtureInstall(Install):
    """The disposable checkout; its build runs the real worker with an optional injected failure."""

    setup: str = ""

    def fetch(self) -> None:
        pass  # the fixture's origin/main is a local ref

    def worker(self, home, *, expected_epoch, target_epoch):
        entry = f"from zeta.upgrade import _backup as backup\n{self.setup}\nraise SystemExit(backup.main(__import__('sys').argv[1:]))"
        return [sys.executable, "-c", entry, "--home", str(home), "--expected-epoch", str(expected_epoch),
                "--target-epoch", str(target_epoch)]


class Repo:
    def __init__(self, root: Path, *, target_epoch: int = TARGET_EPOCH):
        self.root = root
        package = root / "src" / "zeta"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        self.git("init", "--quiet", "--object-format=sha1", "--initial-branch=main")
        self.old = self.commit(OLD_EPOCH, "old")
        self.target = self.commit(target_epoch, "target")
        self.git("update-ref", "refs/remotes/origin/main", self.target)
        self.git("reset", "--quiet", "--hard", self.old)

    def git(self, *args: str) -> str:
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.root), "GIT_CONFIG_NOSYSTEM": "1",
               "GIT_CONFIG_GLOBAL": os.devnull}
        return subprocess.check_output(["git", "-C", str(self.root), *args], env=env, text=True,
                                       timeout=hang_guard(10)).strip()

    def commit(self, epoch: int, message: str) -> str:
        (self.root / "src" / "zeta" / "storage_format.py").write_text(
            f"WRITER_EPOCH: Final = {epoch}\n", encoding="utf-8")
        self.git("add", "src")
        self.git("-c", "user.name=fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false",
                 "commit", "--quiet", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def world(tmp_path):
    root = tmp_path.resolve()
    home = root / "home"
    storage_format.advance(home, expected_epoch=0, target_epoch=OLD_EPOCH)
    session = home / "sessions" / "lead"
    session.mkdir(parents=True, mode=0o700)
    (session / ".session-incarnation").write_text("1" * 32 + "\n", encoding="utf-8")
    (session / ".session-incarnation").chmod(0o600)
    return home, Repo(root / "install")


def backups(home: Path) -> list[Path]:
    sibling = home.with_name(home.name + ".backups")
    return sorted(sibling.iterdir()) if sibling.exists() else []


def epoch(home: Path) -> int:
    return storage_format.verify(home).writer_epoch


@pytest.mark.parametrize("target_epoch", [TARGET_EPOCH, OLD_EPOCH], ids=["epoch", "code-only"])
def test_offline_upgrade_backs_up_before_advancing_and_moves_the_install(world, target_epoch, tmp_path):
    home, _ = world
    repo = Repo(tmp_path.resolve() / f"install-{target_epoch}", target_epoch=target_epoch)
    install = FixtureInstall(repo.root)
    plan = coordinator.plan(home, install=install)
    assert not plan.blockers and (plan.from_sha, plan.to_sha) == (repo.old, repo.target)
    journal = coordinator.apply(home, install=install, target=repo.target, timing=FAST)
    assert journal is not None and journal.state == "done", journal
    (backup,) = backups(home)
    assert journal.backup == str(backup) and (backup / "inventory.json").is_file()
    assert epoch(backup / "home") == OLD_EPOCH and epoch(home) == target_epoch
    assert repo.head() == repo.target
    assert coordinator.status(home)["state"] == "done" and not coordinator.recovery_required(home)
    assert coordinator.apply(home, install=install, target=repo.target, timing=FAST) is None  # up to date


def test_failure_before_backup_restores_the_old_install(world):
    home, repo = world
    journal = coordinator.apply(home, install=FixtureInstall(repo.root, setup=FAIL_BEFORE_BACKUP),
                                target=repo.target, timing=FAST)
    assert journal.state == "aborted" and "20 GiB" in journal.error
    assert repo.head() == repo.old and epoch(home) == OLD_EPOCH and backups(home) == []
    assert not coordinator.recovery_required(home)


def test_failure_after_backup_fences_launch_until_the_restore_is_verified(world, monkeypatch):
    home, repo = world
    (home / "scratch").mkdir()
    journal = coordinator.apply(home, install=FixtureInstall(repo.root, setup=FAIL_AFTER_BACKUP),
                                target=repo.target, timing=FAST)
    (backup,) = backups(home)
    assert journal.state == "recovery_required" and journal.backup == str(backup)
    assert coordinator.recovery_required(home)
    status = coordinator.status(home)
    assert status["state"] == "recovery_required"
    assert any(str(backup) in step for step in status["steps"])
    assert any(f"reset --keep {repo.old}" in step for step in status["steps"])
    failed = f"{home}.failed-{journal.attempt_id[:8]}"
    assert f"mv {failed}/scratch {home}/scratch" in status["steps"], "a restore moves the work area back"
    monkeypatch.setenv("ZETA_HOME", str(home))
    with pytest.raises(SystemExit, match="needs recovery"):
        _launch.enter(["--resume", "lead"])
    with pytest.raises(coordinator.UpgradeError, match="needs recovery"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)

    # The recovery steps: put the backup's home back and the install at the old commit.
    restored = home.with_name("restored")
    subprocess.run(["cp", "-c" if sys.platform == "darwin" else "-a", "-R", str(backup / "home"), str(restored)],
                   check=True, timeout=hang_guard(30))
    run = home / "run"
    run.rename(restored / "run")  # keeps the journal; the backup excludes run/
    home.rename(home.with_name("failed"))
    restored.rename(home)
    repo.git("reset", "--quiet", "--keep", repo.old)

    journal = coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    assert journal.state == "done" and epoch(home) == TARGET_EPOCH and repo.head() == repo.target
    assert not coordinator.recovery_required(home)


class _Crash(BaseException):
    pass


@dataclass(frozen=True)
class CrashingInstall(FixtureInstall):
    def worker(self, home, *, expected_epoch, target_epoch):
        raise _Crash  # the coordinator dies after its commit intent moved the install


def test_coordinator_crash_after_commit_intent_stays_fenced(world):
    home, repo = world
    with pytest.raises(_Crash):
        coordinator.apply(home, install=CrashingInstall(repo.root), target=repo.target, timing=FAST)
    assert repo.head() == repo.target and epoch(home) == OLD_EPOCH
    assert coordinator.recovery_required(home)
    assert coordinator.status(home)["state"] == "interrupted"
    with pytest.raises(coordinator.UpgradeError, match="needs recovery"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    repo.git("reset", "--quiet", "--keep", repo.old)
    journal = coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    assert journal.state == "done" and epoch(home) == TARGET_EPOCH


def test_coordinator_crash_before_commit_is_not_a_recovery(world, monkeypatch):
    home, repo = world

    def crash(*_args):
        raise _Crash

    # test-contract: seam the coordinator process dies while it drains, before any change.
    monkeypatch.setattr(coordinator, "_drain_telemetry", crash)
    with pytest.raises(_Crash):
        coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    assert not coordinator.recovery_required(home)
    status = coordinator.status(home)
    assert status["state"] == "interrupted" and "before changing anything" in status["steps"][0]
    monkeypatch.undo()
    journal = coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    assert journal.state == "done"


def test_wrong_target_or_older_epoch_refuses_without_writing(world, tmp_path):
    home, repo = world
    with pytest.raises(coordinator.UpgradeError, match="plan changed"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target="f" * 40, timing=FAST)
    assert coordinator.status(home)["state"] == "none" and repo.head() == repo.old
    older = Repo(tmp_path.resolve() / "older", target_epoch=OLD_EPOCH - 1)
    plan = coordinator.plan(home, install=FixtureInstall(older.root))
    assert any("older than the home's epoch" in item for item in plan.blockers)
    with pytest.raises(coordinator.UpgradeError, match="older than"):
        coordinator.apply(home, install=FixtureInstall(older.root), target=older.target, timing=FAST)
    assert older.head() == older.old and epoch(home) == OLD_EPOCH


class Host:
    """This process as one serve host: presence, request intake, finish, and parked proof."""

    def __init__(self, home: Path, repo: Repo, monkeypatch, *, drains: bool = True, declined: str | None = None):
        self.home = home
        self.drains = drains
        self.declined_by = declined
        self.root = life.Root("lead", "1" * 32)
        self.old = life.Build(repo.old, str(repo.root / "src/zeta/__init__.py"), "/fixture/bin/python")
        self.handoffs: list[life.Handoff] = []
        self.monkeypatch = monkeypatch
        # test-contract: seam pin a launch build without a real console entry; relaunch has its own test.
        monkeypatch.setattr(life, "_launch", life._Launch(self.old, life.process_identity()))
        # test-contract: seam reset the process-local activation ledger for this fake launch.
        monkeypatch.setattr(life, "_activated", set())

    async def refresh(self):
        pass

    def close_admission(self):
        pass

    def reopen_admission(self):
        pass

    def declined(self):
        return self.declined_by

    def session_ids(self):
        return (self.root.session_id,)

    def inventory(self):
        return (life.RootDrain(self.root, True, True, True, ()),)

    async def drain(self, request: watch.Request) -> bool:
        if not self.drains:
            return False
        handoff = life.Handoff(request.attempt.attempt_id, "serve", *life.process_identity(), uuid4().hex)
        proof = await life.prove_finish(home=self.home, attempt=request.attempt, handoff=handoff,
                                        roots=self.inventory(), deadline=request.drain_deadline)
        assert proof is not None
        await asyncio.to_thread(life.publish_finish, home=self.home, proof=proof)
        await asyncio.to_thread(life.publish_parked, home=self.home, attempt=request.attempt, handoff=handoff,
                                clean_teardown=True, writers_released=True)
        self.handoffs.append(handoff)
        return True

    def relaunch(self, build: life.Build, handoff: life.Handoff):
        # test-contract: seam the waiter's relaunch pins this build and inherits this handoff.
        self.monkeypatch.setattr(life, "_launch", life._Launch(build, life.process_identity()))
        # test-contract: seam the relaunch inherits this handoff without a real exec.
        self.monkeypatch.setattr(life, "_handoff", handoff)
        return life.pending_reopens(home=self.home, surface="serve")


@pytest.mark.asyncio
async def test_a_watch_started_after_its_announce_waits_a_poll_before_it_announces_again(world, monkeypatch):
    home, repo = world
    host = Host(home, repo, monkeypatch)
    published = await watch.announce(home, "serve", host)
    calls = []

    async def announce(*args):
        calls.append(args)
        return published

    # test-contract: seam count later announces; a busy start (a request in flight) must not republish at once.
    monkeypatch.setattr(watch, "announce", announce)
    monkeypatch.setattr(watch, "POLL_SECONDS", 10.0**9)
    watcher = asyncio.create_task(watch.watch(home=home, surface="serve", fence=host, drain_host=host.drain,
                                              published=published))
    try:
        for _ in range(20):
            await asyncio.sleep(0)
        assert calls == []
    finally:
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), hang_guard(10))


async def run_with_host(host: Host, apply, before=lambda: None):
    """Run `before` once the host is present, then `apply` while it watches."""
    watcher = asyncio.create_task(watch.watch(home=host.home, surface="serve", fence=host, drain_host=host.drain))
    try:
        async with asyncio.timeout(hang_guard(10)):
            while not await asyncio.to_thread(coordinator._hosts, host.home):
                await asyncio.sleep(0)
        seen = await asyncio.to_thread(before)
        return seen, await await_or_fail(asyncio.to_thread(apply), timeout=hang_guard(60), what="upgrade apply")
    finally:
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), hang_guard(10))


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["done", "aborted"])
async def test_drained_host_relaunches_its_same_root_on_the_outcome_build(world, monkeypatch, outcome):
    home, repo = world
    host = Host(home, repo, monkeypatch)
    install = FixtureInstall(repo.root, setup="" if outcome == "done" else FAIL_BEFORE_BACKUP)
    plan, journal = await run_with_host(
        host, lambda: coordinator.apply(home, install=install, target=repo.target, timing=FAST),
        before=lambda: coordinator.plan(home, install=install))
    assert [(item.pid, item.roots, item.idle) for item in plan.hosts] == [(os.getpid(), ("lead",), True)]
    assert journal.state == outcome and len(host.handoffs) == 1
    (handoff,) = host.handoffs
    expected = life.Build(repo.target, host.old.origin, host.old.executable) if outcome == "done" else host.old
    assert repo.head() == expected.sha
    assert epoch(home) == (TARGET_EPOCH if outcome == "done" else OLD_EPOCH)
    (claim,) = host.relaunch(expected, handoff)
    assert claim.root == host.root
    # Not the outcome's build: the relaunch must not reopen anything.
    other = host.old if outcome == "done" else life.Build(repo.target, host.old.origin, host.old.executable)
    with pytest.raises(life.RecoveryRequired):
        host.relaunch(other, handoff)
    # A stale handoff, one that this attempt's receipt does not name.
    stale = life.Handoff(handoff.attempt_id, "serve", handoff.pid, handoff.birth, uuid4().hex)
    with pytest.raises(life.RecoveryRequired):
        host.relaunch(expected, stale)


@pytest.mark.asyncio
@pytest.mark.parametrize("declined", [None, "new input arrived"])
async def test_a_host_that_cannot_drain_aborts_without_waiting_or_changing(world, monkeypatch, declined):
    home, repo = world
    host = Host(home, repo, monkeypatch, drains=False, declined=declined)
    install = FixtureInstall(repo.root)
    slow = coordinator.Timing(drain=hang_guard(60), outcome=hang_guard(60), reopen=0.2, settle=0.2)
    _, journal = await run_with_host(host, lambda: coordinator.apply(home, install=install, target=repo.target,
                                                                     timing=slow))
    # New work that won over the drain is named, so the user sees why the upgrade stopped.
    assert journal.state == "aborted"
    assert ("declined: new input arrived" if declined else "could not drain") in journal.error, journal.error
    assert repo.head() == repo.old and epoch(home) == OLD_EPOCH and backups(home) == []


class _TickFence:
    """A fence that runs one table step per watch tick, after the announce and before the request check."""

    def __init__(self, steps):
        self.steps = steps
        self.roots = ("lead",)
        self.ticks = 0
        self.refreshed: set[int] = set()
        self.done = asyncio.Event()

    async def refresh(self):
        self.refreshed.add(self.ticks)

    def session_ids(self):
        return self.roots

    def close_admission(self):
        pass

    def reopen_admission(self):
        pass

    def declined(self):
        return None

    def inventory(self):
        if self.ticks < len(self.steps):
            self.steps[self.ticks](self)
        elif self.ticks == len(self.steps):
            self.done.set()
        self.ticks += 1
        return ()


@pytest.mark.asyncio
async def test_an_idle_watch_reads_owners_only_on_root_changes_and_sees_each_request_in_its_tick(world, monkeypatch):
    home, _ = world
    build = life.Build("0" * 40, "/fixture/src/zeta/__init__.py", "/fixture/bin/python")
    records = home / "run" / "upgrade"

    def write(attempt_id, *, keep_mtime=False):
        def step(fence):
            before = os.stat(records)
            attempt = life.Attempt(attempt_id * 32, life.identify_home(home), build, build, OLD_EPOCH, OLD_EPOCH)
            with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd) as directory:
                life._receipt.publish(directory, watch.request_name(attempt.attempt_id), {
                    "attempt": asdict(attempt), "drain_until": 4e9, "park_until": 4e9})
            if keep_mtime:  # a coarse clock: the new name shares the directory mtime of the last look
                os.utime(records, ns=(before.st_atime_ns, before.st_mtime_ns))
                assert os.stat(records).st_mtime_ns == before.st_mtime_ns
        return step

    def remove(attempt_id):
        return lambda fence: os.unlink(records / watch.request_name(attempt_id * 32))

    def roots(*names):
        return lambda fence: setattr(fence, "roots", names)

    def both(*steps):
        return lambda fence: [step(fence) for step in steps]

    def nothing(fence):
        pass

    # (step during the tick, owners read this tick, requests handed to the drain this tick)
    table = [
        (nothing, True, ""),                          # first look: no presence yet
        (write("a"), False, "a"),                     # idle, unchanged roots: no owner read; a new request
        (write("b", keep_mtime=True), True, "b"),     # the decline republishes; same-mtime request still seen
        (roots("lead", "second"), True, ""),          # a root added during a tick ...
        (nothing, True, ""),                          # ... is read on the next
        (roots("lead"), False, ""),                   # a root removed ...
        (both(write("c"), remove("c")), True, ""),    # ... is read on the next; a request gone before the look
        (remove("a"), False, ""),                     # a seen request removed: nothing new
        (write("d"), False, "d"),
    ]
    fence = _TickFence([step for step, _, _ in table])
    delivered: dict[int, str] = {}

    async def drain(request: watch.Request) -> bool:
        delivered[fence.ticks - 1] = delivered.get(fence.ticks - 1, "") + request.attempt.attempt_id[0]
        return False

    monkeypatch.setattr(watch, "POLL_SECONDS", 0)
    watcher = asyncio.create_task(watch.watch(home=home, surface="serve", fence=fence, drain_host=drain))
    try:
        await await_or_fail(fence.done.wait(), timeout=hang_guard(10), what="watch ticks")
    finally:
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), hang_guard(10))
    observed = [(tick in fence.refreshed, delivered.get(tick, "")) for tick in range(len(table))]
    assert observed == [(refresh, ids) for _, refresh, ids in table]


def test_a_request_for_another_home_is_not_taken(world, tmp_path, monkeypatch):
    home, repo = world
    other = tmp_path.resolve() / "other"
    storage_format.advance(other, expected_epoch=0, target_epoch=OLD_EPOCH)
    host = Host(home, repo, monkeypatch)
    attempt = life.Attempt("a" * 32, life.identify_home(other), host.old, host.old, OLD_EPOCH, OLD_EPOCH)
    with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd, create=True) as records:
        life._receipt.publish(records, watch.request_name(attempt.attempt_id), {
            "attempt": asdict(attempt), "drain_until": 4e9, "park_until": 4e9})
    assert watch._requests(home, set()) is None


def test_a_group_writable_run_dir_is_accepted_and_kept(tmp_path):
    # A umask 002 home: other zeta parts made run/ 0o775. Upgrades must still work, and run/ keeps its mode.
    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700)
    (home / "run").mkdir()
    os.chmod(home / "run", 0o775)
    with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd, create=True) as records, \
            life._receipt.directory(records, watch.HOSTS, create=True):
        pass
    assert (home / "run").stat().st_mode & 0o777 == 0o775
    assert (home / "run" / "upgrade").stat().st_mode & 0o777 == 0o700
    assert (home / "run" / "upgrade" / watch.HOSTS).stat().st_mode & 0o777 == 0o700
    os.chmod(home / "run", 0o777)
    with pytest.raises(ValueError, match="unsafe upgrade directory"), life._receipt.home_dir(home) as (fd, _), \
            life._receipt.records(fd):
        pass


@pytest.mark.asyncio
async def test_serve_maps_plan_status_and_a_confirmed_apply_over_the_real_handshake(tmp_path, monkeypatch):
    from websockets.asyncio.client import connect

    from tests.support.serve_contract import ServeClient
    from tests.support.sockets import short_socket_path
    from zeta.server import ZetaServer

    home = tmp_path.resolve() / "serve-home"
    await asyncio.to_thread(storage_format.advance, home, expected_epoch=0)
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    server = ZetaServer(home=home, cwd=tmp_path, socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=home.parent / "ws.json", provider="codex")
    fetches, plan_now = [], coordinator.plan

    def recorded_plan(*args, fetch=True, **kwargs):
        fetches.append(fetch)
        return plan_now(*args, fetch=fetch, **kwargs)

    # test-contract: seam record which callers may fetch with the user's Git credentials.
    monkeypatch.setattr(coordinator, "plan", recorded_plan)
    try:
        await await_or_fail(server.start(), what="serve start")
        ws = server._websocket
        async with connect(f"ws://127.0.0.1:{ws.port}/",
                           subprotocols=["zeta.v1", f"zeta.bearer.{ws.controller_token}"]) as wire:
            client = ServeClient(websocket=wire)
            hello = await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["upgrade_v1"]})
            assert {"upgrade_plan", "upgrade_status", "upgrade_apply"} <= set(hello["result"]["capabilities"]["requests"])
            status = (await client.request("status", "upgrade_status", {}))["result"]
            assert status == {"state": "none", "running": False, "attempt": None, "steps": []}
            plan = (await client.request("plan", "upgrade_plan", {}))["result"]
            # This serve was not started by a console entry, so it cannot prove its build: a blocker on any
            # checkout. up_to_date depends on whether the checkout's head is the fetched target (true on a
            # main push in CI), so only its type is fixed here.
            assert plan["blockers"] and isinstance(plan["up_to_date"], bool)
            refused = (await client.request("apply", "upgrade_apply", {"target": "a" * 40}))["result"]
            assert refused["state"] == "refused" and refused["reason"]
            bad = await client.request("bad", "upgrade_apply", {"target": "not-a-sha"})
            assert bad["error"]["code"] == -32602
        async with connect(f"ws://127.0.0.1:{ws.port}/",
                           subprotocols=["zeta.v1", f"zeta.bearer.{ws.observer_token}"]) as wire:
            observer = ServeClient(websocket=wire)
            hello = await observer.request("hello", "hello", {"protocol_version": "1.2", "role": "observer",
                                                              "features": ["upgrade_v1", "serve_observers"]})
            assert "result" in hello, hello
            assert "blockers" in (await observer.request("plan", "upgrade_plan", {}))["result"]
        # The controller's plan fetches; apply plans against the fetched ref; an observer never fetches.
        assert fetches == [True, False, False], fetches
        assert coordinator.status(home)["state"] == "none", "a refused apply must not start an attempt"
    finally:
        await await_or_fail(server.close(), what="serve close")


@pytest.mark.asyncio
async def test_tui_slash_upgrade_renders_status_and_refuses_an_unconfirmed_apply(tmp_path, monkeypatch):
    from io import StringIO

    from rich.console import Console

    from tests.support.fake_backend import FakeBackend
    from zeta.core.store import ConversationStore
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp

    home = tmp_path.resolve() / "tui-home"
    storage_format.advance(home, expected_epoch=0)
    monkeypatch.setenv("ZETA_HOME", str(home))
    output = StringIO()
    backend = FakeBackend([])
    with ConversationStore(tmp_path / "sessions") as store:
        app = TUIApp(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()), provider="codex",
                     model="offline", console=Console(file=output, force_terminal=False, width=200))
        async with owned_app(app):
            app._submissions.wake()
            for text in ("/upgrade status", "/upgrade apply 0123456789ab"):
                app._submissions.submit(text, steer=False)
                async with asyncio.timeout(hang_guard(10)):
                    while app._submissions.active:
                        await asyncio.sleep(0)
    rendered = output.getvalue()
    assert "no upgrade has run on this home" in rendered
    assert "upgrade unavailable" in rendered or "upgrade unchanged" in rendered
    assert backend.calls == []
    assert coordinator.status(home)["state"] == "none"


@pytest.mark.asyncio
async def test_tui_approval_answers_and_read_commands_pass_a_drain_but_a_prompt_declines_it(tmp_path, monkeypatch):
    from io import StringIO

    from rich.console import Console

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import TextContent
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp
    from zeta.upgrade import hooks

    home = tmp_path.resolve() / "tui-home"
    storage_format.advance(home, expected_epoch=0)
    monkeypatch.setenv("ZETA_HOME", str(home))
    output = StringIO()
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])

    async def settle():
        async with asyncio.timeout(hang_guard(10)):
            while app._submissions.active:
                await asyncio.sleep(0)

    with ConversationStore(tmp_path / "sessions") as store:
        app = TUIApp(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()), provider="codex",
                     model="offline", console=Console(file=output, force_terminal=False, width=200))
        try:
            async with owned_app(app):
                app._submissions.wake()
                hooks.close_admission()  # as an upgrade drain does
                # The y/n shortcut's answer, then the read form the apply reply suggests.
                for value, internal in (("/approve 1", True), ("/upgrade status", False)):
                    assert app._submit_input(value, internal=internal)
                    await settle()
                    assert hooks.drain_declined() is None and hooks.admission_closed(), value
                assert app._submit_input("hello")
                await settle()
                assert hooks.drain_declined() == "new input arrived" and not hooks.admission_closed()
        finally:
            hooks.reopen_admission()
    assert "no upgrade has run on this home" in output.getvalue()


KILLED_WHILE_STAGING = '''
import os
from pathlib import Path
home = Path(__import__('sys').argv[__import__('sys').argv.index('--home') + 1])
sibling = home.with_name(home.name + '.backups')
sibling.mkdir(mode=0o700, exist_ok=True)
(sibling / '.epoch-18-0123456789abcdef0123456789abcdef.tmp').mkdir(mode=0o700)
os._exit(137)  # killed by the coordinator's timeout: the staging copy stays
'''


def test_a_killed_worker_staging_copy_is_not_named_as_the_backup(world):
    home, repo = world
    journal = coordinator.apply(home, install=FixtureInstall(repo.root, setup=KILLED_WHILE_STAGING),
                                target=repo.target, timing=FAST)
    assert journal.backup is None, "a partial staging copy must never be the restore source"
    assert journal.state == "aborted" and repo.head() == repo.old and epoch(home) == OLD_EPOCH


@dataclass(frozen=True)
class CrashAfterBackupInstall(FixtureInstall):
    def worker(self, home, *, expected_epoch, target_epoch):
        subprocess.run(super().worker(home, expected_epoch=expected_epoch, target_epoch=target_epoch),
                       capture_output=True, check=False, timeout=hang_guard(60))
        raise _Crash  # the coordinator dies after the backup was published, before recording it


def test_a_crash_after_the_backup_names_it_in_status_and_settle(world):
    home, repo = world
    with pytest.raises(_Crash):
        coordinator.apply(home, install=CrashAfterBackupInstall(repo.root, setup=FAIL_AFTER_BACKUP),
                          target=repo.target, timing=FAST)
    (backup,) = backups(home)
    status = coordinator.status(home)
    assert status["attempt"]["backup"] == str(backup)
    assert any(f"{backup}/home" in step for step in status["steps"]), status["steps"]
    with pytest.raises(coordinator.UpgradeError, match="needs recovery"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    assert coordinator._read_journal(home).backup == str(backup)


@dataclass(frozen=True)
class CrashBeforeReinstallInstall(FixtureInstall):
    def dependencies_changed(self, old, target):
        return True

    def tool_problem(self):
        return None

    def reinstall_tool(self):
        raise _Crash  # the coordinator dies after the fast-forward, before the tool reinstall


def test_a_code_only_crash_before_the_tool_reinstall_is_a_recovery(world, tmp_path):
    home, _ = world
    repo = Repo(tmp_path.resolve() / "code-only", target_epoch=OLD_EPOCH)
    with pytest.raises(_Crash):
        coordinator.apply(home, install=CrashBeforeReinstallInstall(repo.root), target=repo.target, timing=FAST)
    assert repo.head() == repo.target and epoch(home) == OLD_EPOCH  # looks like the target, but no tool
    with pytest.raises(coordinator.UpgradeError, match="needs recovery"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    status = coordinator.status(home)
    assert status["state"] == "recovery_required"
    assert any("uv tool install" in step for step in status["steps"])


@pytest.mark.asyncio
async def test_a_host_that_finishes_after_the_last_read_reopens_on_the_old_build(world, monkeypatch):
    home, repo = world
    host = Host(home, repo, monkeypatch)
    aborted = threading.Event()

    async def finish_then_park_late(request):
        # Finish inside the deadline, but park only once the coordinator has given up on this host.
        handoff = life.Handoff(request.attempt.attempt_id, "serve", *life.process_identity(), uuid4().hex)
        proof = await life.prove_finish(home=home, attempt=request.attempt, handoff=handoff,
                                        roots=host.inventory(), deadline=request.drain_deadline)
        await asyncio.to_thread(life.publish_finish, home=home, proof=proof)
        assert await asyncio.to_thread(aborted.wait, hang_guard(60))
        await asyncio.to_thread(life.publish_parked, home=home, attempt=request.attempt, handoff=handoff,
                                clean_teardown=True, writers_released=True)
        host.handoffs.append(handoff)
        return True

    # test-contract: seam this host's drain is split around the coordinator's abort.
    monkeypatch.setattr(host, "drain", finish_then_park_late)
    # test-contract: seam the host sees the request at once instead of on its next second.
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.01)
    quick = coordinator.Timing(drain=1.0, outcome=hang_guard(30), reopen=0.2, settle=0.0)

    def say(step):
        if step.startswith("aborted"):
            aborted.set()

    _, journal = await run_with_host(host, lambda: coordinator.apply(
        home, install=FixtureInstall(repo.root), target=repo.target, say=say, timing=quick))
    assert journal.state == "aborted" and "still busy" in journal.error
    (handoff,) = host.handoffs
    # The parked waiter's read: the abort receipt releases it on the old build with its own proof.
    _, outcome, proof = life._terminal_outcome(home, handoff)
    assert outcome == "aborted" and proof.handoff == handoff
    (claim,) = host.relaunch(host.old, handoff)
    assert claim.root == host.root
    assert journal.parked == [os.getpid()]


def test_plan_names_a_process_that_runs_the_install_but_cannot_drain(world, monkeypatch):
    home, repo = world
    lock = _launch.install_lock(repo.root)
    holder = subprocess.Popen([sys.executable, "-c", f"import sys; f = open({str(lock)!r}, 'a'); print(1, flush=True); sys.stdin.read()"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "1"
        host = Host(home, repo, monkeypatch)

        async def plan_with_host():
            seen, _ = await run_with_host(host, lambda: None, before=lambda: coordinator.plan(
                home, install=FixtureInstall(repo.root)))
            return seen

        plan = asyncio.run(plan_with_host())
        assert [item.pid for item in plan.hosts] == [os.getpid()]
        assert any(f"pid {holder.pid} runs this install" in item for item in plan.blockers), plan.blockers
    finally:
        holder.stdin.close()
        holder.wait(hang_guard(10))


@pytest.mark.asyncio
async def test_status_counts_only_hosts_that_closed(world, monkeypatch):
    home, repo = world
    host = Host(home, repo, monkeypatch, drains=False)
    slow = coordinator.Timing(drain=hang_guard(60), outcome=hang_guard(60), reopen=0.2, settle=0.2)
    _, journal = await run_with_host(host, lambda: coordinator.apply(
        home, install=FixtureInstall(repo.root), target=repo.target, timing=slow))
    assert journal.state == "aborted"
    assert coordinator.status(home)["steps"] == [], "a host that never closed still runs; nothing to resume"
    assert journal.parked == []


# A serve host in its own process: it parks through the real waiter; its relaunch writes a marker.
_PARKING_HOST = """
import asyncio, json, os, sys, time
from pathlib import Path
from uuid import uuid4
from zeta.upgrade import _waiter, watch
from zeta.upgrade import lifecycle as life

home, build, marker = Path(sys.argv[1]), life.Build(**json.loads(sys.argv[2])), Path(sys.argv[3])
life._launch = life._Launch(build, life.process_identity())
if len(sys.argv) > 4:  # the relaunched command
    watch._presence(home, "serve", ("lead",), True)
    marker.write_text(json.dumps({"pid": os.getpid(), "handoff": _waiter._INHERITED in os.environ}))
    time.sleep(600)
watch._presence(home, "serve", ("lead",), True)
while (request := watch._requests(home, set())) is None:
    time.sleep(0.05)
handoff = life.Handoff(request.attempt.attempt_id, "serve", *life.process_identity(), uuid4().hex)
root = life.RootDrain(life.Root("lead", "1" * 32), True, True, True, ())
proof = asyncio.run(life.prove_finish(home=home, attempt=request.attempt, handoff=handoff, roots=(root,),
                                      deadline=request.drain_deadline))
life.publish_finish(home=home, proof=proof)
_waiter.exec_waiter(home=home, handoff=handoff, command=(sys.executable, *sys.argv, "relaunched"),
                    deadline=request.park_deadline)
"""


def test_a_parked_host_whose_relaunch_fails_at_the_waiter_starts_its_ordinary_command(world, monkeypatch, tmp_path):
    home, repo = world
    build = life.Build(repo.old, str(repo.root / "src/zeta/__init__.py"), "/fixture/bin/python")
    program, marker = tmp_path / "host.py", tmp_path / "relaunched.json"
    program.write_text(_PARKING_HOST, encoding="utf-8")

    def unreadable_receipt(*, home, attempt, outcome, parked):
        # test-contract: seam the terminal receipt the waiter reads is invalid, so its relaunch fails.
        _publish_record(home, f"{attempt.attempt_id}.json", {"version": 1})

    monkeypatch.setattr(life, "publish_outcome", unreadable_receipt)
    with subprocess.Popen([sys.executable, str(program), str(home), json.dumps(asdict(build)), str(marker)],
                          stdin=subprocess.DEVNULL) as host:
        try:
            deadline = time.monotonic() + hang_guard(30)
            while not coordinator._hosts(home) and host.poll() is None and time.monotonic() < deadline:
                # test-contract: latency the host is another process with no readiness signal
                time.sleep(0.05)
            timing = coordinator.Timing(drain=hang_guard(30), outcome=hang_guard(30), reopen=hang_guard(30),
                                        settle=0.2)
            journal = coordinator.apply(home, install=FixtureInstall(repo.root, setup=FAIL_BEFORE_BACKUP),
                                        target=repo.target, timing=timing)
            assert marker.exists(), "the parked host ended instead of starting its ordinary command"
            assert json.loads(marker.read_text(encoding="utf-8")) == {"pid": host.pid, "handoff": False}
            assert journal.state == "aborted" and journal.parked == journal.reopened == [host.pid]
            (failed,) = (home / "run" / "upgrade").glob(f"{journal.attempt_id}.*.failed.json")
            record = json.loads(failed.read_text(encoding="utf-8"))
            assert (record["pid"], record["stage"], record["error"]) == (host.pid, "waiter", "ValueError")
            text = render_status(coordinator.status(home))
            assert "reopened 1 of 1 closed hosts" in text and f"pid {host.pid} reopened as an ordinary launch" in text
        finally:
            host.kill()


# A TUI stand-in: its first run records its pane in presence, then exits when told;
# the run the coordinator starts again records where it runs.
_PANE_HOST = """
import json, os, sys, time
from pathlib import Path
from zeta.upgrade import watch
from zeta.upgrade import lifecycle as life

home, build, marker = Path(sys.argv[1]), life.Build(**json.loads(sys.argv[2])), Path(sys.argv[3])
life._launch = life._Launch(build, life.process_identity())
watch._presence(home, "tui", ("lead",), True)
if "--resume" in sys.argv:
    marker.with_name("again.json").write_text(json.dumps({"cwd": os.getcwd(), "argv": sys.argv[1:]}))
    time.sleep(600)
while not marker.exists():
    time.sleep(0.05)
"""


@pytest.mark.parametrize("alone", [False, True], ids=["beside-a-window", "only-window-of-its-session"])
def test_a_closed_host_that_exited_is_started_again_in_its_tmux_window(world, tmp_path, alone):
    import shutil

    if shutil.which("tmux") is None:
        pytest.skip("tmux is not installed")

    home, repo = world
    build = life.Build(repo.old, str(repo.root / "src/zeta/__init__.py"), "/fixture/bin/python")
    program, marker, work = tmp_path / "host.py", tmp_path / "exit", tmp_path / "work"
    program.write_text(f"#!{sys.executable}\n{_PANE_HOST}", encoding="utf-8")
    program.chmod(0o755)
    work.mkdir()
    socket = Path(os.environ.get("TMUX_TMPDIR", "/tmp")) / f"reopen-{uuid4().hex[:8]}"

    def tmux(*args):
        return subprocess.run(["tmux", "-S", str(socket), *args], check=True, capture_output=True, text=True,
                              timeout=hang_guard(10)).stdout

    def windows():
        # tmux ends the session with its only window: then it has none.
        listed = subprocess.run(["tmux", "-S", str(socket), "list-windows", "-t", "=work", "-F", "#{window_index}"],
                                capture_output=True, text=True, check=False, timeout=hang_guard(10))
        return listed.stdout.split()

    host_argv = [str(program), str(home), json.dumps(asdict(build)), str(marker)]
    try:
        tmux("new-session", "-d", "-s", "keep", "sleep 600")  # keeps the server up when `work` ends
        if alone:
            first = tmux("new-session", "-d", "-P", "-F", "#{window_index}", "-s", "work", "-c", str(work),
                         *host_argv).strip()
            tmux("move-window", "-s", f"=work:{first}", "-t", "=work:3")
        else:
            tmux("new-session", "-d", "-s", "work", "sleep 600")
            tmux("new-window", "-d", "-t", "=work:3", "-c", str(work), *host_argv)
        deadline = time.monotonic() + hang_guard(30)
        while not (hosts := coordinator._hosts(home)) and time.monotonic() < deadline:
            # test-contract: latency the host runs in a tmux pane with no readiness signal
            time.sleep(0.05)
        (host,) = hosts
        raw = json.loads((home / "run" / "upgrade" / watch.HOSTS / f"{host.pid}.json").read_text(encoding="utf-8"))
        parked = (life.Handoff("d" * 32, "tui", host.pid, host.birth, "e" * 32),)
        journal = coordinator.Journal(
            "d" * 32, "aborted", str(repo.root), repo.old, repo.target, OLD_EPOCH, TARGET_EPOCH, False,
            [{**host.to_json(), "pane": raw.get("pane")}], step="aborted")
        marker.touch()  # the host exits, and tmux closes its window
        while "3" in windows() and time.monotonic() < deadline:
            # test-contract: latency tmux closes the window on its own schedule
            time.sleep(0.05)
        assert "3" not in windows()
        coordinator._finish(home, journal, parked, lambda _: None, coordinator.Timing(reopen=hang_guard(30)))
        assert journal.reopened == [host.pid], "the exited host was not started again"
        assert "3" in windows()
        again = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
        assert again == {"cwd": str(work.resolve()), "argv": [str(home), json.dumps(asdict(build)), str(marker),
                                                               "--resume", "lead"]}
        assert tmux("display", "-p", "-t", "=work:3", "#{pane_current_path}").strip() == str(work.resolve())
        assert "reopened 1 of 1 closed hosts (1 in a new pane)" in render_status(coordinator.status(home))
    finally:
        subprocess.run(["tmux", "-S", str(socket), "kill-server"], capture_output=True, check=False,
                       timeout=hang_guard(10))
        socket.unlink(missing_ok=True)


def test_spawned_apply_writes_its_output_to_the_upgrade_log(world):
    home, _ = world
    coordinator.spawn_apply(home, "f" * 40)  # this worktree is no upgradable install: apply refuses
    log = home / "run" / "upgrade" / coordinator.APPLY_LOG
    text = ""
    with open(log, encoding="utf-8") as stream:
        deadline = time.monotonic() + hang_guard(60)
        while "zeta upgrade: " not in text and time.monotonic() < deadline:
            text += stream.read()
            # test-contract: latency the detached coordinator is another process with no readiness signal
            time.sleep(0.05)
    assert "zeta upgrade: the plan changed" in text, text
    assert log.stat().st_mode & 0o777 == 0o600


def _publish_record(home: Path, name: str, value: dict) -> None:
    with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd, create=True) as records:
        life._receipt.publish(records, name, value)


def _record_names(home: Path) -> list[str]:
    with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd) as records:
        return sorted(os.listdir(records))


@pytest.mark.asyncio
async def test_a_host_that_parks_while_the_install_lock_waits_is_named_in_the_done_receipt(world, monkeypatch):
    home, repo = world
    host = Host(home, repo, monkeypatch)
    # A host started during the drain window: not in the coordinator's host list. Another
    # process, so its identity differs from this process's in-process host.
    late_process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import sys; sys.stdin.read()",
                                                        stdin=subprocess.PIPE)
    late: list[life.Handoff] = []
    drain_telemetry, take_install = coordinator._drain_telemetry, coordinator._take_install

    def attempt_now() -> life.Attempt:
        return life._decode_attempt(coordinator._read_journal(home).attempt)

    def finish_after_the_drain_read(*args):
        attempt = attempt_now()
        handoff = life.Handoff(attempt.attempt_id, "tui", late_process.pid, coordinator.birth_of(late_process.pid),
                               uuid4().hex)
        proof = life.FinishProof(attempt, handoff, (life.RootProof(life.Root("late", "2" * 32), "finished"),))
        _publish_record(home, f"{handoff.key}.finish.json", life._encode_finish(proof))
        late.append(handoff)
        return drain_telemetry(*args)

    def park_while_the_lock_waits(*args):
        _publish_record(home, f"{late[0].key}.parked.json", asdict(life.ParkedProof(late[0])))
        return take_install(*args)

    # test-contract: seam the late host finishes after `_drain` returned its parked set.
    monkeypatch.setattr(coordinator, "_drain_telemetry", finish_after_the_drain_read)
    # test-contract: seam the late host parks once its close released the install lock.
    monkeypatch.setattr(coordinator, "_take_install", park_while_the_lock_waits)
    try:
        _, journal = await run_with_host(host, lambda: coordinator.apply(
            home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST))
    finally:
        late_process.stdin.close()
        await await_or_fail(late_process.wait(), what="late host exit")
    assert journal.state == "done", journal
    (handoff,) = late
    with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd) as records:
        receipt = life._receipt.read(records, f"{journal.attempt_id}.json")
    named = {entry["parked"]["handoff"]["generation"] for entry in receipt["hosts"]}
    assert handoff.generation in named, "the done receipt must name a host that parked after the drain read"
    assert {item["pid"] for item in journal.hosts} == {os.getpid(), late_process.pid}
    assert sorted(journal.parked) == sorted([os.getpid(), late_process.pid])
    assert {item["pid"]: item["roots"] for item in coordinator.status(home)["attempt"]["hosts"]}[
        late_process.pid] == ["late"]


def test_settling_a_crashed_attempt_withdraws_its_drain_request(world, monkeypatch):
    home, repo = world
    host = Host(home, repo, monkeypatch)

    def crash(*_args):
        raise _Crash

    # test-contract: seam the coordinator process dies after its hosts drained, before any change.
    monkeypatch.setattr(coordinator, "_drain_telemetry", crash)

    async def crash_with_host():
        with pytest.raises(_Crash):
            await run_with_host(host, lambda: coordinator.apply(
                home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST))

    asyncio.run(crash_with_host())
    (attempt_id,) = [name.removesuffix(watch.REQUEST) for name in _record_names(home) if name.endswith(watch.REQUEST)]
    monkeypatch.undo()
    with pytest.raises(coordinator.UpgradeError, match="plan changed"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target="f" * 40, timing=FAST)
    assert coordinator.status(home)["state"] == "aborted"
    assert watch._requests(home, set()) is None, "a new host must not drain into the settled attempt"
    assert watch.request_name(attempt_id) not in _record_names(home)


def test_a_host_that_appears_after_the_plan_without_a_build_refuses_apply(world, monkeypatch):
    home, repo = world
    plan_now = coordinator._plan
    pid, birth = life.process_identity()

    def a_host_appears(*args, **kwargs):
        found = plan_now(*args, **kwargs)
        with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd, create=True) as records, \
                life._receipt.directory(records, watch.HOSTS, create=True) as hosts:
            life._receipt.replace(hosts, f"{pid}.json", {"pid": pid, "birth": birth, "surface": "tui",
                                                          "build": None, "roots": ["lead"], "idle": True})
        return found

    # test-contract: seam a host publishes presence between the plan and the attempt.
    monkeypatch.setattr(coordinator, "_plan", a_host_appears)
    with pytest.raises(coordinator.UpgradeError, match="hosts changed since the plan"):
        coordinator.apply(home, install=FixtureInstall(repo.root), target=repo.target, timing=FAST)
    assert coordinator.status(home)["state"] == "none" and repo.head() == repo.old and epoch(home) == OLD_EPOCH


def test_plan_fetch_failure_names_only_the_exit_code(world):
    home, repo = world
    # A refused local port: git fails at once and its stderr names the remote URL.
    secret = "fixture-remote-path-x9"
    repo.git("remote", "add", "origin", f"https://127.0.0.1:9/{secret}.git")
    plan = coordinator.plan(home, install=Install(repo.root))
    assert secret not in " ".join(plan.notes), plan.notes
    assert any("fetch failed (exit" in note for note in plan.notes), plan.notes
    unfetched = coordinator.plan(home, install=FixtureInstall(repo.root), fetch=False)
    assert any("not fetched" in note for note in unfetched.notes), unfetched.notes


def test_an_install_checkout_off_main_is_refused(world):
    home, repo = world
    repo.git("checkout", "--quiet", "-b", "feature/x")
    plan = coordinator.plan(home, install=FixtureInstall(repo.root))
    assert any("not main" in item for item in plan.blockers), plan.blockers


@pytest.mark.asyncio
async def test_plan_and_apply_block_on_backup_disk_need_before_draining_hosts(world, monkeypatch):
    from types import SimpleNamespace

    home, repo = world
    host = Host(home, repo, monkeypatch)
    drain_calls = []
    drain_now = host.drain

    async def record_drain(request):
        drain_calls.append(request)
        return await drain_now(request)

    # test-contract: seam observe whether the host was asked to drain.
    monkeypatch.setattr(host, "drain", record_drain)
    # Free space is above the 20 GiB floor (+ logical file sizes) but below floor + backup need.
    tight = SimpleNamespace(f_frsize=4096, f_bavail=((20 << 30) // 4096) + 4)
    # test-contract: seam simulate a filesystem with tight free space above the 20 GiB floor.
    monkeypatch.setattr(os, "statvfs", lambda _path: tight)
    monkeypatch.setattr(os, "fstatvfs", lambda _fd: tight)
    install = FixtureInstall(repo.root)

    def check_plan():
        found = coordinator.plan(home, install=install)
        assert any("not enough disk" in item for item in found.blockers), found.blockers
        return found

    def apply_expecting_refusal():
        with pytest.raises(coordinator.UpgradeError, match="not enough disk"):
            coordinator.apply(home, install=install, target=repo.target, timing=FAST)

    await run_with_host(host, apply_expecting_refusal, before=check_plan)
    assert drain_calls == [] and host.handoffs == []
    assert not [name for name in _record_names(home) if name.endswith(watch.REQUEST)]
    assert coordinator.status(home)["state"] == "none" and backups(home) == []
    assert repo.head() == repo.old and epoch(home) == OLD_EPOCH


def test_plan_refuses_what_the_backup_would_refuse_before_any_drain(world):
    home, repo = world
    install = FixtureInstall(repo.root)
    scratch = home / "scratch"
    scratch.mkdir()
    os.mkfifo(scratch / "stdin-blocked.fifo")
    (scratch / "venv").symlink_to("/usr")
    (scratch / "large").write_bytes(b"x" * 65536)
    plan = coordinator.plan(home, install=install)
    assert not plan.blockers, plan.blockers
    assert 0 < plan.backup_bytes < 65536, "the plan sizes the store, not the agent work area"
    os.mkfifo(home / "sessions" / "lead" / "stray.fifo")
    plan = coordinator.plan(home, install=install)
    assert [b for b in plan.blockers if "backup would refuse" in b and "stray.fifo" in b], plan.blockers
    with pytest.raises(coordinator.UpgradeError, match="stray.fifo"):
        coordinator.apply(home, install=install, target=repo.target, timing=FAST)
    assert coordinator.status(home)["state"] == "none" and backups(home) == []
    assert repo.head() == repo.old and epoch(home) == OLD_EPOCH


def test_a_home_that_is_not_private_is_a_plan_blocker_not_a_traceback(world):
    home, repo = world
    install = FixtureInstall(repo.root)
    home.chmod(0o755)
    try:
        plan = coordinator.plan(home, install=install)
        assert len(plan.blockers) == 1 and "mode 0700" in plan.blockers[0], plan.blockers
        assert "mode 0700" in render_plan(plan.to_json())
        for call in (lambda: coordinator.apply(home, install=install, target=repo.target, timing=FAST),
                     lambda: coordinator.status(home)):
            with pytest.raises(coordinator.UpgradeError, match="mode 0700"):
                call()
        assert not (home / coordinator.UPGRADE_LOCK).exists() and repo.head() == repo.old
    finally:
        home.chmod(0o700)


def test_a_plan_with_unknown_sides_is_not_up_to_date_and_names_only_the_install_problem(tmp_path, monkeypatch):
    from zeta.upgrade.report import render_plan

    blocked = FixtureInstall(tmp_path / "not-a-checkout")  # no editable checkout: every SHA is unknown
    fresh = tmp_path.resolve() / "fresh"
    fresh.mkdir(mode=0o700)  # never initialized: no epoch either
    plan = coordinator.plan(fresh, install=blocked, fetch=False)
    assert plan.to_json()["up_to_date"] is False, "unknown == unknown is not up to date"
    text = render_plan(plan.to_json())
    assert "None" not in text and "epoch   unknown -> unknown" in text, text
    from zeta.upgrade.report import target_moved

    assert target_moved(plan.to_sha, plan.blockers).startswith("the target is unknown (zeta does not run")

    home = tmp_path.resolve() / "home"
    storage_format.advance(home, expected_epoch=0, target_epoch=OLD_EPOCH)
    build = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
    # test-contract: seam a live host on some build; the install's own SHA is unknown.
    monkeypatch.setattr(life, "_launch", life._Launch(build, life.process_identity()))
    watch._presence(home, "tui", ("lead",), True)
    plan = coordinator.plan(home, install=blocked, fetch=False)
    # The host is not "not the checkout": nobody knows the checkout's build, and the install blocker says why.
    assert plan.blockers == (blocked.problem(),), plan.blockers
    assert "None" not in render_plan(plan.to_json())


@pytest.mark.asyncio
async def test_serve_plan_and_status_show_only_hosts_and_roots_in_the_read_scope(tmp_path):
    from tests.support.serve_close import close_serve
    from tests.support.serve_contract import ServeClient
    from tests.test_server_session_read import Harness
    from zeta.upgrade._provenance import birth_of

    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)  # this serve reads project alpha
    mine = await asyncio.to_thread(harness.session, harness.project)
    other = await asyncio.to_thread(harness.session, harness.other_project)
    hidden = await asyncio.to_thread(harness.session, harness.other_project)
    home = harness.server.home
    # Two live TUI hosts: one holds an alpha root and a beta root, one only a beta root.
    hosts = [await asyncio.create_subprocess_exec(sys.executable, "-c", "import sys; sys.stdin.read()",
                                                  stdin=asyncio.subprocess.PIPE) for _ in range(2)]
    partial, foreign = (host.pid for host in hosts)
    try:
        with life._receipt.home_dir(home) as (fd, _), life._receipt.records(fd, create=True) as records, \
                life._receipt.directory(records, watch.HOSTS, create=True) as directory:
            for pid, roots in ((partial, [mine, other]), (foreign, [hidden])):
                life._receipt.replace(directory, f"{pid}.json", {
                    "pid": pid, "birth": birth_of(pid), "surface": "tui", "build": None, "roots": roots, "idle": True})
        coordinator._write_journal(home, coordinator.Journal(
            "b" * 32, "aborted", str(tmp_path), "1" * 40, "2" * 40, OLD_EPOCH, TARGET_EPOCH, False,
            [{"pid": partial, "surface": "tui", "roots": [mine, other], "idle": True, "sha": "1" * 40},
             {"pid": foreign, "surface": "tui", "roots": [hidden], "idle": True, "sha": "1" * 40, "recreated": True}],
            step="aborted", parked=[partial, foreign], reopened=[foreign],
            error=f"tui pid {partial} ({mine}, {other}) was still busy; tui pid {foreign} ({hidden}) could not drain"))
        for pid, message in ((partial, mine), (foreign, "x")):
            _publish_record(home, f"{'b' * 32}.unknown-{pid}.failed.json",
                            {"pid": pid, "stage": "waiter", "error": "ValueError", "message": message})
        await harness.server.start()
        reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path))
        harness.writers.append(writer)
        client = ServeClient(reader, writer)
        hello = await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["upgrade_v1"]})
        assert "result" in hello, hello
        plan = (await client.request("plan", "upgrade_plan", {}))["result"]
        status = (await client.request("status", "upgrade_status", {}))["result"]

        shown = {host["pid"]: host["roots"] for host in plan["hosts"]}
        assert shown[partial] == [mine] and foreign not in shown, shown
        from zeta.upgrade.report import OUT_OF_SCOPE

        attempt = status["attempt"]
        assert [(host["pid"], host["roots"]) for host in attempt["hosts"]] == [(partial, [mine])]
        assert attempt["parked"] == [partial] and attempt["error"] == OUT_OF_SCOPE, attempt
        assert attempt["recreated"] == attempt["reopened"] == [] and len(attempt["failed"]) == 1, attempt
        assert OUT_OF_SCOPE in plan["blockers"]
        for text in (json.dumps(plan), json.dumps(status)):
            assert other not in text and hidden not in text and f"pid {foreign}" not in text, text
        assert any(mine in step for step in status["steps"]), "an in-scope root keeps its resume step"
        # `/upgrade` over slash_run renders the same scoped views as text.
        session_id = (await client.request("new", "new_session", {"provider": "codex"}))["result"]["session"]["session_id"]
        for text in ("/upgrade", "/upgrade status", "/upgrade apply"):
            reply = await client.request(text, "slash_run", {"session_id": session_id, "text": text})
            rendered = reply["result"]["text"]
            assert other not in rendered and hidden not in rendered and f"pid {foreign}" not in rendered, rendered
            assert f"pid {partial}" in rendered or mine in rendered, rendered
        # The home's owner (the CLI and TUI) still sees every host.
        assert {host.pid for host in coordinator.plan(home, fetch=False).hosts} >= {partial, foreign}
    finally:
        for host in hosts:
            host.stdin.close()
            await await_or_fail(host.wait(), what="fake host exit")
        await close_serve(harness.server, *harness.writers)
