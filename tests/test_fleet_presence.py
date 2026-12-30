"""Focused tests for ZETA-628 slice 1: fleet presence, lease liveness, fleet.list, and /fleet."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import pty
import stat
import subprocess
import sys
import threading
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import read_pty_until, reap_process
from tests.support.serve_contract import ServeContract
from tests.support.submissions import await_submission_pipeline
from zeta.core.session import SessionManager
from zeta.core.session_execution import (
    RUNTIME_LEASE_NAME,
    OwnerHint,
    SessionExecutionLease,
    probe_runtime_execution_lease,
)
from zeta.core.store import ConversationStore
from zeta.fleet import (
    FleetMachineIdError,
    FleetPresenceError,
    activate_root_presence,
    deactivate_root_presence,
    display_hostname,
    ensure_machine_id,
    fleet_presence_path,
    fleet_root_lock,
    format_fleet_list,
    list_active_fleet_roots,
    read_verified_presence_locked,
)
from zeta.project_registry import ProjectRegistry
from zeta.runtime.loop import AgentLoop
from zeta.session_incarnation import SIDECAR, create_incarnation
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH, advance
from zeta.tools.registry import ToolRegistry
from zeta.tui.app import TUIApp

pytestmark = pytest.mark.platform

_PROMPT = b" \xe2\x80\xba "


def _pty_env(home: Path) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("COLORTERM", "NO_COLOR", "TERM"):
        env.pop(name, None)
    env.update(
        ZETA_HOME=str(home),
        TERM="xterm-256color",
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(Path(__file__).parents[1]), env.get("PYTHONPATH")))
        ),
    )
    return env


def _start_tui_pty(home: Path, cwd: Path, *extra_args: str) -> tuple[subprocess.Popen[bytes], int, int]:
    master_fd, slave_fd = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.support.scripted_cli", "--provider", "codex", *extra_args],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        cwd=str(cwd),
        env=_pty_env(home),
        close_fds=True,
    )
    return process, master_fd, slave_fd


async def _wait_for_fleet_list(
    client,
    predicate,
    *,
    what: str,
    timeout: float | None = None,
) -> dict:
    seq = 0
    last: dict | None = None
    try:
        async with asyncio.timeout(hang_guard(30) if timeout is None else timeout):
            while True:
                seq += 1
                reply = await client.request(f"fleet-wait-{seq}", "fleet.list", {})
                assert "result" in reply, f"fleet.list failed while waiting for {what}: {reply}"
                last = reply["result"]
                if predicate(last):
                    return last
                await asyncio.sleep(0)
    except TimeoutError as exc:
        raise AssertionError(f"timed out waiting for {what}; last result={last}") from exc


def test_stable_machine_id_and_display_only_hostname(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)

    monkeypatch.setattr("socket.gethostname", lambda: "alpha-host")
    first = ensure_machine_id(home)
    assert len(first) == 32
    assert display_hostname() == "alpha-host"
    info = (home / ".machine-id").stat()
    assert stat.S_IMODE(info.st_mode) == 0o600

    # Changing hostname never alters machine_id; hostname is display-only.
    monkeypatch.setattr("socket.gethostname", lambda: "beta-host")
    assert ensure_machine_id(home) == first
    assert display_hostname() == "beta-host"

    # Existing valid installed .machine-id is reused unchanged.
    installed = "a" * 32
    other = tmp_path / "installed-home"
    other.mkdir(mode=0o700)
    id_file = other / ".machine-id"
    id_file.write_text(installed + "\n", encoding="ascii")
    id_file.chmod(0o600)
    assert ensure_machine_id(other) == installed

    # Unsafe permissions or symlink fail closed.
    bad_home = tmp_path / "bad-home"
    bad_home.mkdir(mode=0o700)
    bad_file = bad_home / ".machine-id"
    bad_file.write_text("b" * 32 + "\n", encoding="ascii")
    bad_file.chmod(0o644)
    with pytest.raises(FleetMachineIdError):
        ensure_machine_id(bad_home)

    link_home = tmp_path / "link-home"
    link_home.mkdir(mode=0o700)
    (link_home / ".machine-id").symlink_to(id_file)
    with pytest.raises(FleetMachineIdError):
        ensure_machine_id(link_home)


@pytest.mark.asyncio
async def test_shared_root_activation_exclusions_lease_liveness_and_incarnation(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    repo = tmp_path / "repo"
    repo.mkdir()
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = await asyncio.to_thread(registry.create_project, "demo", "local", repo)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")

    opened_plain = await asyncio.to_thread(
        manager.create,
        provider="codex",
        model="offline",
        cwd=tmp_path,
        auto_project=False,
    )
    opened_proj = await asyncio.to_thread(
        manager.create,
        provider="codex",
        model="offline",
        cwd=repo,
        project_id=project.project_id,
        project_role="orchestrator",
        name="lead-session",
        auto_project=False,
    )

    loop_plain = AgentLoop(
        FakeBackend([]),
        opened_plain.store,
        skill_catalog=SkillCatalog.empty(),
        budget_home=home,
    )
    loop_plain.session_metadata = opened_plain.metadata

    loop_proj = AgentLoop(
        FakeBackend([]),
        opened_proj.store,
        registry=ToolRegistry(
            repo,
            skill_catalog=SkillCatalog.empty(),
            project_id=project.project_id,
            project_registry=registry,
        ),
        skill_catalog=SkillCatalog.empty(),
        budget_home=home,
        root_project_id=project.project_id,
        project_registry=registry,
    )
    loop_proj.session_metadata = opened_proj.metadata

    # Child loop, read-only/observer store, and recovery store must NEVER join.
    child_store = await asyncio.to_thread(
        ConversationStore,
        opened_plain.store.session_dir / "agents",
        session_id="1",
        cwd=tmp_path,
        _owner_surface="child",
    )
    await asyncio.to_thread(child_store.activate_runtime_lease)
    child_loop = AgentLoop(
        FakeBackend([]),
        child_store,
        skill_catalog=SkillCatalog.empty(),
        agent_depth=1,
        parent_session_id=opened_plain.metadata.session_id,
        agent_instance_id=f"{opened_plain.metadata.session_id}:1",
    )

    ro_opened = await asyncio.to_thread(manager.open, opened_proj.metadata.session_id, _read_only=True)
    ro_loop = AgentLoop(
        FakeBackend([]),
        ro_opened.store,
        skill_catalog=SkillCatalog.empty(),
        budget_home=home,
    )
    ro_loop.session_metadata = ro_opened.metadata

    # Recovery session (separate session, opened with recovery lease) must not join.
    offline_opened = await asyncio.to_thread(
        manager.create,
        provider="codex",
        model="offline",
        cwd=tmp_path,
        auto_project=False,
    )
    offline_sid = offline_opened.metadata.session_id
    await asyncio.to_thread(offline_opened.store.close)
    recovery_store = await asyncio.to_thread(
        ConversationStore,
        home / "sessions",
        session_id=offline_sid,
        _must_exist=True,
        _owner_surface="recovery",
        _recovery_owner=True,
    )
    recovery_loop = AgentLoop(
        FakeBackend([]),
        recovery_store,
        skill_catalog=SkillCatalog.empty(),
        budget_home=home,
    )

    try:
        await loop_plain.activate()
        await loop_proj.activate()
        await child_loop.activate()
        await ro_loop._activate_fleet_presence()
        await recovery_loop._activate_fleet_presence()

        assert child_loop.fleet_presence is None
        assert ro_loop.fleet_presence is None
        assert recovery_loop.fleet_presence is None
        assert loop_plain.fleet_presence is not None
        assert loop_proj.fleet_presence is not None

        # Corrupt conversation.jsonl AFTER activation to prove fleet.list does no transcript reads.
        (opened_plain.store.session_dir / "conversation.jsonl").write_bytes(b"{not-json\n")

        snap = await asyncio.to_thread(list_active_fleet_roots, home)
        by_id = {item.session_id: item for item in snap.items}
        assert set(by_id) == {
            opened_plain.metadata.session_id,
            opened_proj.metadata.session_id,
        }
        plain_item = by_id[opened_plain.metadata.session_id]
        proj_item = by_id[opened_proj.metadata.session_id]
        assert plain_item.project_id is None
        assert plain_item.role == "root"
        assert plain_item.surface == "tui"
        assert plain_item.machine_id == snap.machine_id
        assert plain_item.address.activation_id == plain_item.activation_id
        assert plain_item.address.execution_epoch == opened_plain.store.execution_lease.epoch

        assert proj_item.project_id == project.project_id
        assert proj_item.role == "orchestrator"
        assert proj_item.name == "lead-session"

        # Incarnation mismatch makes an otherwise live root offline immediately.
        inc_path = opened_plain.store.session_dir / SIDECAR
        inc_path.unlink()
        await asyncio.to_thread(create_incarnation, opened_plain.store.session_dir)
        after_inc = await asyncio.to_thread(list_active_fleet_roots, home)
        assert [item.session_id for item in after_inc.items] == [
            opened_proj.metadata.session_id
        ]

        # Graceful close marks accepting=False under fleet_root_lock BEFORE lease drop.
        proj_activation_id = proj_item.activation_id
        await loop_proj.close()
        raw_closed = json.loads(
            fleet_presence_path(home, opened_proj.metadata.session_id).read_text(encoding="utf-8")
        )
        assert raw_closed["accepting"] is False
        assert raw_closed["activation_id"] == proj_activation_id
        assert "deactivated_at" in raw_closed
        # Even while store.close() has not yet dropped runtime.lease, root is already offline!
        assert opened_proj.store.execution_lease.is_active_owned
        with fleet_root_lock(home, opened_proj.metadata.session_id) as lock:
            assert read_verified_presence_locked(lock) is None
        after_close = await asyncio.to_thread(list_active_fleet_roots, home)
        assert after_close.items == ()
    finally:
        await loop_plain.close()
        await loop_proj.close()
        await child_loop.close()
        await ro_loop.close()
        await recovery_loop.close()
        await asyncio.to_thread(opened_plain.store.close)
        await asyncio.to_thread(opened_proj.store.close)
        await asyncio.to_thread(child_store.close)
        await asyncio.to_thread(ro_opened.store.close)
        await asyncio.to_thread(recovery_store.close)
        await asyncio.to_thread(manager._storage_lease.close)
        if manager.project_registry is not None:
            await asyncio.to_thread(manager.project_registry._storage_lease.close)
        await asyncio.to_thread(registry._storage_lease.close)


def test_liveness_ignores_directory_flock_and_pid_hint_and_lock_seam_serializes(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = SessionManager(home, owner_surface="headless")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path, auto_project=False)
    sid = opened.metadata.session_id
    session_dir = opened.store.session_dir
    epoch = opened.store.execution_lease.epoch

    try:
        # Activate and verify lock-ready seam returns verified presence for exact activation.
        record = activate_root_presence(
            home,
            sid,
            execution_epoch=epoch,
            surface="headless",
            project_id=None,
            role=None,
            cwd=str(tmp_path),
        )
        with fleet_root_lock(home, sid) as lock:
            assert read_verified_presence_locked(
                lock,
                expected_activation_id=record.activation_id,
                expected_execution_epoch=epoch,
            ) == record
            assert read_verified_presence_locked(
                lock, expected_activation_id="0" * 32
            ) is None
            assert read_verified_presence_locked(
                lock, expected_execution_epoch="0" * 32
            ) is None

        # Per-root publication lock serializes deactivation behind a concurrent holder (future send).
        entered = threading.Event()
        release = threading.Event()
        deactivate_finished = threading.Event()

        def hold_lock() -> None:
            with fleet_root_lock(home, sid):
                entered.set()
                release.wait(timeout=hang_guard())

        def run_deactivate() -> None:
            deactivate_root_presence(home, sid, activation_id=record.activation_id)
            deactivate_finished.set()

        holder = threading.Thread(target=hold_lock)
        deactivator = threading.Thread(target=run_deactivate)
        holder.start()
        assert entered.wait(timeout=hang_guard())
        deactivator.start()
        # While lock is held, record is still accepting.
        raw = json.loads(fleet_presence_path(home, sid).read_text(encoding="utf-8"))
        assert raw["accepting"] is True
        release.set()
        holder.join(timeout=hang_guard())
        deactivator.join(timeout=hang_guard())
        assert deactivate_finished.is_set()
        raw_after = json.loads(fleet_presence_path(home, sid).read_text(encoding="utf-8"))
        assert raw_after["accepting"] is False

        # Re-activate, then drop runtime.lease (simulating crash without deactivate).
        record2 = activate_root_presence(
            home,
            sid,
            execution_epoch=epoch,
            surface="headless",
            cwd=str(tmp_path),
        )
        opened.store.close()

        # Holding directory .lock flock + writing live PID into runtime.lease WITHOUT holding
        # runtime.lease flock must NOT count as live.
        dir_lock_fd = os.open(session_dir / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(dir_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (session_dir / RUNTIME_LEASE_NAME).write_text(
                json.dumps({
                    "execution_epoch": record2.execution_epoch,
                    "pid": os.getpid(),
                    "process_start": None,
                    "surface": "headless",
                }),
                encoding="utf-8",
            )
            dir_fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                assert not probe_runtime_execution_lease(
                    dir_fd, expected_epoch=record2.execution_epoch
                ).live
            finally:
                os.close(dir_fd)
            assert list_active_fleet_roots(home).items == ()
            with pytest.raises(FleetPresenceError):
                activate_root_presence(
                    home,
                    sid,
                    execution_epoch=record2.execution_epoch,
                    surface="headless",
                    cwd=str(tmp_path),
                )
        finally:
            fcntl.flock(dir_lock_fd, fcntl.LOCK_UN)
            os.close(dir_lock_fd)

        # Unactivated lease (active_runtimes == 0) is also not live for fleet presence.
        dir_fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            unactivated = SessionExecutionLease.acquire(
                dir_fd, session_id=sid, owner=OwnerHint("headless"), home=home
            )
            try:
                assert not unactivated.is_active_owned
                assert not probe_runtime_execution_lease(
                    dir_fd, expected_epoch=unactivated.epoch
                ).live
            finally:
                unactivated.close()
        finally:
            os.close(dir_fd)
    finally:
        opened.store.close()
        manager._storage_lease.close()
        if manager.project_registry is not None:
            manager.project_registry._storage_lease.close()


@pytest.mark.asyncio
async def test_tui_slash_fleet_real_render_and_child_view_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="tui")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path, name="tui-root", auto_project=False
    )
    loop = AgentLoop(
        FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty(), budget_home=home
    )
    loop.session_metadata = opened.metadata
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True, width=200),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    try:
        await loop.activate()
        expected = format_fleet_list(
            await asyncio.to_thread(list_active_fleet_roots, home),
            current_session_id=opened.metadata.session_id,
        )
        assert "(this)" in expected
        assert "name=tui-root" in expected

        app._submit_input("/fleet")
        await await_submission_pipeline(app)
        rendered = "\n".join(app._transcript.lines(200))
        for line in expected.splitlines():
            assert line in rendered

        assert await app.slash_fleet("list") == expected
        assert await app.slash_fleet("unknown-subcmd") == (
            "usage: /fleet [list|send <session-id>[@<activation-id>] <text>]"
        )

        # Child view must not mislabel the parent root as "(this)".
        child_dir = opened.store.session_dir / "agents" / "1"
        # test-contract: seam switch viewed session to a child while keeping live parent root loop.
        monkeypatch.setattr(app, "_viewed_session_path", lambda: child_dir)
        child_output = await app.slash_fleet("")
        assert "(this)" not in child_output
        assert opened.metadata.session_id in child_output
    finally:
        await app.close()
        await asyncio.to_thread(manager._storage_lease.close)
        if manager.project_registry is not None:
            await asyncio.to_thread(manager.project_registry._storage_lease.close)


@pytest.mark.asyncio
async def test_real_serve_socket_separate_tui_pty_crash_restart_and_fleet_controller(
    tmp_path: Path,
) -> None:
    root = tmp_path / "serve"
    root.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    work = tmp_path / "work"
    work.mkdir()
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)

    contract = await ServeContract.start(root, "unix")
    tui_proc: subprocess.Popen[bytes] | None = None
    master_fd = slave_fd = -1
    try:
        # 1. Unnegotiated controller does not see fleet.list and /fleet is client_only.
        plain = await contract.connect("controller")
        plain_hello = await plain.request("h-plain", "hello", {"protocol_version": "1.2"})
        assert "fleet.list" not in plain_hello["result"]["capabilities"]["requests"]
        assert (await plain.request("u-list", "fleet.list", {}))["error"]["code"] == -32601
        created = await plain.request("new", "new_session", {})
        serve_sid = created["result"]["session"]["session_id"]
        assert (
            await plain.request("u-slash", "slash_run", {"session_id": serve_sid, "text": "/fleet"})
        )["result"] == {"kind": "client_only", "name": "fleet"}
        await plain.close()

        # 2. Negotiated controller owns serve's root; advertises ONLY implemented fleet method.
        ctrl = await contract.connect("controller")
        ctrl_hello = await ctrl.request(
            "h-ctrl", "hello", {"protocol_version": "1.2", "features": ["fleet_read_v1"]}
        )
        ctrl_reqs = ctrl_hello["result"]["capabilities"]["requests"]
        assert "fleet.list" in ctrl_reqs
        assert "fleet.brief" not in ctrl_reqs
        assert "fleet.send" not in ctrl_reqs
        resumed = await ctrl.request("resume", "resume", {"session_id": serve_sid})
        assert resumed["result"]["session"]["session_id"] == serve_sid

        # 3. Separate sessionless fleet_controller connection over the SAME Unix socket
        #    coexists alongside the active legacy controller with no slot or attach.
        bad_fc = await contract.connect("controller")
        assert (
            await bad_fc.request(
                "fc-no-feat", "hello", {"protocol_version": "1.2", "role": "fleet_controller"}
            )
        )["error"]["code"] == -32602
        await bad_fc.close()

        bad_fc_sid = await contract.connect("controller")
        assert (
            await bad_fc_sid.request(
                "fc-sid",
                "hello",
                {
                    "protocol_version": "1.2",
                    "role": "fleet_controller",
                    "features": ["fleet_read_v1"],
                    "session_id": serve_sid,
                },
            )
        )["error"]["code"] == -32602
        await bad_fc_sid.close()

        fc = await contract.connect("controller")
        fc_hello = await fc.request(
            "h-fc",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1", "ping"],
            },
        )
        assert fc_hello["result"]["capabilities"]["requests"] == ["fleet.list", "ping"]
        assert "result" in await fc.request("fc-ping", "ping", {})
        for disallowed in ("send", "steer", "new_session", "resume", "list_sessions", "status"):
            denied = await fc.request(f"fc-{disallowed}", disallowed, {})
            assert denied["error"]["code"] == -32601

        # Serve's own root is live immediately via fleet.list.
        initial = await _wait_for_fleet_list(
            fc,
            lambda res: any(item["session_id"] == serve_sid for item in res["items"]),
            what="serve own root in fleet.list",
        )
        machine_id = initial["machine_id"]
        assert len(machine_id) == 32
        assert [item["session_id"] for item in initial["items"]] == [serve_sid]
        assert initial["items"][0]["surface"] == "serve"

        # 4. Observer with fleet_read_v1 reads the same home metadata.
        obs = await contract.connect("observer")
        obs_hello = await obs.request(
            "h-obs",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers", "fleet_read_v1"],
            },
        )
        assert "fleet.list" in obs_hello["result"]["capabilities"]["requests"]
        obs_list = await obs.request("obs-list", "fleet.list", {})
        assert obs_list["result"]["items"] == initial["items"]
        await obs.close()

        # 5. Start a separate real TUI process in a PTY (no model calls).
        tui_proc, master_fd, slave_fd = _start_tui_pty(home, work)
        pty_output = bytearray()
        await asyncio.to_thread(
            read_pty_until, master_fd, _PROMPT, process=tui_proc, output=pty_output, timeout=hang_guard(60)
        )
        both = await _wait_for_fleet_list(
            fc,
            lambda res: len(res["items"]) == 2,
            what="serve + TUI PTY roots in fleet.list",
        )
        by_id = {item["session_id"]: item for item in both["items"]}
        assert serve_sid in by_id
        tui_sid = next(sid for sid in by_id if sid != serve_sid)
        tui_first = by_id[tui_sid]
        assert tui_first["machine_id"] == machine_id
        assert tui_first["surface"] == "tui"
        assert tui_first["role"] == "root"
        assert tui_first["address"] == {
            "machine_id": machine_id,
            "session_id": tui_sid,
            "activation_id": tui_first["activation_id"],
            "execution_epoch": tui_first["execution_epoch"],
        }

        # Paging returns deterministic (machine_id, session_id) slices.
        page1 = (await fc.request("p1", "fleet.list", {"limit": 1}))["result"]
        assert len(page1["items"]) == 1
        assert isinstance(page1["next_cursor"], str)
        page2 = (
            await fc.request("p2", "fleet.list", {"limit": 1, "cursor": page1["next_cursor"]})
        )["result"]
        assert len(page2["items"]) == 1
        assert page2["next_cursor"] is None
        assert [page1["items"][0]["session_id"], page2["items"][0]["session_id"]] == sorted(
            [serve_sid, tui_sid]
        )

        # Real serve /fleet render path shows both roots via shared formatter.
        slash_res = await ctrl.request(
            "s-fleet", "slash_run", {"session_id": serve_sid, "text": "/fleet"}
        )
        expected_serve_slash = format_fleet_list(
            await asyncio.to_thread(list_active_fleet_roots, home),
            current_session_id=serve_sid,
        )
        assert slash_res["result"] == {"kind": "output", "text": expected_serve_slash}
        assert serve_sid in expected_serve_slash and tui_sid in expected_serve_slash

        # Real TUI PTY /fleet render path shows both roots (no model calls).
        start = len(pty_output)
        os.write(master_fd, b"/fleet\r")
        await asyncio.to_thread(
            read_pty_until,
            master_fd,
            tui_sid.encode("ascii"),
            process=tui_proc,
            output=pty_output,
            start=start,
            timeout=hang_guard(30),
        )
        assert serve_sid.encode("ascii") in pty_output[start:]

        # 6. Crash TUI PTY with SIGKILL -> presence file still says accepting=true,
        #    but real runtime.lease flock dropped, so fleet.list marks it offline immediately.
        tui_proc.kill()
        await asyncio.to_thread(reap_process, tui_proc, timeout=hang_guard())
        tui_proc = None
        os.close(slave_fd)
        os.close(master_fd)
        master_fd = slave_fd = -1

        crashed_raw = json.loads(fleet_presence_path(home, tui_sid).read_text(encoding="utf-8"))
        assert crashed_raw["accepting"] is True
        after_crash = (await fc.request("after-crash", "fleet.list", {}))["result"]
        assert [item["session_id"] for item in after_crash["items"]] == [serve_sid]

        # 7. Restart the same TUI root via --resume -> stable (machine_id, session_id),
        #    fresh activation_id and execution_epoch.
        tui_proc, master_fd, slave_fd = _start_tui_pty(home, work, "--resume", tui_sid)
        pty_output2 = bytearray()
        await asyncio.to_thread(
            read_pty_until, master_fd, _PROMPT, process=tui_proc, output=pty_output2, timeout=hang_guard(60)
        )
        restarted = await _wait_for_fleet_list(
            fc,
            lambda res: any(item["session_id"] == tui_sid for item in res["items"]),
            what="resumed TUI PTY root in fleet.list",
        )
        tui_second = next(item for item in restarted["items"] if item["session_id"] == tui_sid)
        assert tui_second["machine_id"] == machine_id
        assert tui_second["session_id"] == tui_sid
        assert tui_second["activation_id"] != tui_first["activation_id"]
        assert tui_second["execution_epoch"] != tui_first["execution_epoch"]

        # 8. Graceful TUI PTY exit (Ctrl-D) deactivates cleanly under lock.
        start2 = len(pty_output2)
        os.write(master_fd, b"\x04")
        await asyncio.to_thread(
            read_pty_until,
            master_fd,
            b"resume with:",
            process=tui_proc,
            output=pty_output2,
            start=start2,
            timeout=hang_guard(30),
        )
        assert await asyncio.to_thread(reap_process, tui_proc, timeout=hang_guard()) == 0
        tui_proc = None
        after_exit = (await fc.request("after-exit", "fleet.list", {}))["result"]
        assert [item["session_id"] for item in after_exit["items"]] == [serve_sid]
        graceful_raw = json.loads(fleet_presence_path(home, tui_sid).read_text(encoding="utf-8"))
        assert graceful_raw["accepting"] is False

        await fc.close()
        await ctrl.close()
    finally:
        if tui_proc is not None and tui_proc.poll() is None:
            tui_proc.kill()
            await asyncio.to_thread(reap_process, tui_proc, timeout=hang_guard())
        if slave_fd >= 0:
            os.close(slave_fd)
        if master_fd >= 0:
            os.close(master_fd)
        await await_or_fail(contract.close(), what="close serve contract", timeout=hang_guard())


@pytest.mark.asyncio
async def test_fleet_controller_rejects_observer_bearer_over_loopback_transport(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(advance, root / "home", expected_epoch=0, target_epoch=WRITER_EPOCH)
    contract = await ServeContract.start(root, "websocket")
    try:
        obs = await contract.connect("observer")
        denied = await obs.request(
            "fc-obs-token",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1"],
            },
        )
        assert denied["error"]["code"] == -32602
        assert denied["error"]["message"] == "credential permits observer role only"
        await obs.close()

        fc = await contract.connect("controller")
        ok = await fc.request(
            "fc-ctrl-token",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1"],
            },
        )
        assert ok["result"]["capabilities"]["requests"] == ["fleet.list"]
        listed = await fc.request("fc-list", "fleet.list", {})
        assert listed["result"]["items"] == []
        await fc.close()
    finally:
        await await_or_fail(contract.close(), what="close websocket serve contract", timeout=hang_guard())
