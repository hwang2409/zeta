"""`zeta upgrade` coordinator on disposable homes and Git checkouts; never ~/.zeta.

The storage transaction is the real slice-1 worker in a subprocess; only its
failure points are injected. Hosts take part through `upgrade.watch` in this
process, with the real receipts the parked waiter and the relaunch read.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import pytest

from tests.support.owned import await_or_fail, hang_guard, owned_app
from zeta import storage_format
from zeta.upgrade import _launch, coordinator, watch
from zeta.upgrade import lifecycle as life
from zeta.upgrade._install import Install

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
        entry = f"from zeta import _upgrade_backup as backup\n{self.setup}\nraise SystemExit(backup.main(__import__('sys').argv[1:]))"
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
    journal = coordinator.apply(home, install=FixtureInstall(repo.root, setup=FAIL_AFTER_BACKUP),
                                target=repo.target, timing=FAST)
    (backup,) = backups(home)
    assert journal.state == "recovery_required" and journal.backup == str(backup)
    assert coordinator.recovery_required(home)
    status = coordinator.status(home)
    assert status["state"] == "recovery_required"
    assert any(str(backup) in step for step in status["steps"])
    assert any(f"reset --keep {repo.old}" in step for step in status["steps"])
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

    def __init__(self, home: Path, repo: Repo, monkeypatch, *, drains: bool = True):
        self.home = home
        self.drains = drains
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
async def test_a_host_that_cannot_drain_aborts_without_waiting_or_changing(world, monkeypatch):
    home, repo = world
    host = Host(home, repo, monkeypatch, drains=False)
    install = FixtureInstall(repo.root)
    slow = coordinator.Timing(drain=hang_guard(60), outcome=hang_guard(60), reopen=0.2, settle=0.2)
    _, journal = await run_with_host(host, lambda: coordinator.apply(home, install=install, target=repo.target,
                                                                     timing=slow))
    assert journal.state == "aborted" and "could not drain" in journal.error
    assert repo.head() == repo.old and epoch(home) == OLD_EPOCH and backups(home) == []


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
            # This test runs from a worktree, which is not an upgradable install.
            assert plan["blockers"] and plan["up_to_date"] is False
            refused = (await client.request("apply", "upgrade_apply", {"target": "a" * 40}))["result"]
            assert refused["state"] == "refused" and refused["reason"]
            bad = await client.request("bad", "upgrade_apply", {"target": "not-a-sha"})
            assert bad["error"]["code"] == -32602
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
