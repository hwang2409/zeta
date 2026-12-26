"""Tests for ZETA-560 slice 4: resident health schema, private I/O, lease stale detection, and CLI/TUI/serve surfaces."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from threading import Event
from typing import Any

import httpx
import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_contract import ServeContract
from tests.support.submissions import await_submission_pipeline
from zeta.cli.main import main
from zeta.core.session import SessionManager
from zeta.core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_TOKEN_LIMIT,
    RESIDENT_WINDOW_POLICY,
    SessionTreeBudget,
)
from zeta.project_registry import ProjectRegistry
from zeta.relay.client import exchange_enrollment
from zeta.relay.credential import save_credential
from zeta.resident import (
    EXIT_OK,
    EXIT_POLICY_INVALID,
    EXIT_SESSION_INVALID,
    EXIT_STORAGE_OR_RUNTIME_ERROR,
    EXIT_USAGE,
    RESIDENT_HEALTH_REASONS,
    RESIDENT_HEALTH_SCHEMA,
    ResidentHealth,
    ResidentHealthInvalidError,
    ResidentHealthNotFoundError,
    ResidentSession,
    ResidentStartupError,
    format_resident_health,
    read_resident_health,
    resident_health_path,
    validate_resident_health,
    write_resident_health,
)
from zeta.resident import health as resident_health
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH, advance, open_writer
from zeta.tui.app import TUIApp
from zeta.tui.layout import viewed_session_status
from zeta.tui.render import format_status

_FAKE_RELAY_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


class _RelayWire(httpx.MockTransport):
    def __init__(self) -> None:
        self.fake = FakeRelay(lambda: (datetime.now(UTC) - _FAKE_RELAY_EPOCH).total_seconds())
        super().__init__(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        return await self.fake.handle(request)


async def _enroll_relay(home: Path, wire: _RelayWire, machine: str = "node-a") -> None:
    token = wire.fake.issue_token()
    credential = await exchange_enrollment(ORIGIN, machine, token, transport=wire)
    await asyncio.to_thread(save_credential, home, credential, replace=True)


def _sample_health_payload(
    *,
    session_id: str = "a" * 32,
    project_id: str = "p_" + "b" * 32,
    process_state: str = "ready",
    pid: int | None = None,
    started_at: str = "2026-12-23T00:00:00.000000Z",
    updated_at: str = "2026-12-23T00:00:15.000000Z",
    exit_code: int | None = None,
    relay_state: str = "live",
    relay_address: str | None = None,
    relay_reason: str | None = None,
    inbox_state: str = "healthy",
    inbox_reason: str | None = None,
    inbox_turn: str = "idle",
    provider_state: str = "unknown",
    provider_reason: str | None = None,
    assignments_used: int = 2,
    assignments_reconciling: int = 1,
    tokens_used: int = 123_456,
    tokens_in_flight: int = 0,
    tokens_state: str = "active",
    last_turn: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": RESIDENT_HEALTH_SCHEMA,
        "session_id": session_id,
        "project_id": project_id,
        "process": {
            "state": process_state,
            "pid": os.getpid() if pid is None else pid,
            "started_at": started_at,
            "updated_at": updated_at,
            "exit_code": exit_code,
        },
        "relay": {
            "state": relay_state,
            "address": f"node-a/{project_id}/resident" if relay_address is None else relay_address,
            "reason": relay_reason,
        },
        "inbox": {
            "state": inbox_state,
            "reason": inbox_reason,
            "turn": inbox_turn,
        },
        "provider": {
            "state": provider_state,
            "reason": provider_reason,
        },
        "memory": {"automatic": False},
        "assignments": {
            "window_id": "2026-12-23",
            "starts_at": "2026-12-23T00:00:00Z",
            "ends_at": "2026-12-24T00:00:00Z",
            "limit": RESIDENT_ASSIGNMENT_LIMIT,
            "used": assignments_used,
            "remaining": RESIDENT_ASSIGNMENT_LIMIT - assignments_used,
            "reconciling": assignments_reconciling,
        },
        "tokens": {
            "window_id": "2026-12-23",
            "starts_at": "2026-12-23T00:00:00Z",
            "ends_at": "2026-12-24T00:00:00Z",
            "limit": RESIDENT_TOKEN_LIMIT,
            "used": tokens_used,
            "remaining": max(0, RESIDENT_TOKEN_LIMIT - tokens_used),
            "in_flight": tokens_in_flight,
            "state": tokens_state,
        },
        "last_turn": (
            {"started_at": None, "ended_at": None, "outcome": None, "error_code": None}
            if last_turn is None
            else dict(last_turn)
        ),
    }


def _create_resident_fixture(
    tmp_path: Path,
    *,
    with_v3_budget: bool = True,
    corrupt_budget: bool = False,
) -> tuple[Path, Path, str, str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(mode=0o700, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    with open_writer(home):
        pass

    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "local", repo)
    project_id = project.project_id
    manager = SessionManager(home, owner_surface="headless")
    opened = manager.create(
        provider="claude",
        model="claude-sonnet-4-6",
        cwd=repo,
        project_id=project_id,
    )
    session_id = opened.metadata.session_id
    relay_address = f"node-a/{project_id}/resident"
    try:
        manager.set_relay_address(opened.metadata, relay_address)
        manager.set_relay_assignment_senders(
            opened.metadata, ("ctrl/p_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/lead",)
        )
        if with_v3_budget:
            budget = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch)
            asyncio.run(
                budget.create(
                    RESIDENT_LIMITS,
                    window_policy=RESIDENT_WINDOW_POLICY,
                    assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
                )
            )
            if corrupt_budget:
                (home / "sessions" / session_id / "session_tree_budget.json").write_text(
                    "{not valid json", encoding="utf-8"
                )
    finally:
        opened.store.close()
        manager._storage_lease.close()
        if manager.project_registry is not None:
            manager.project_registry._storage_lease.close()
    registry._storage_lease.close()
    return home, repo, session_id, project_id, relay_address


def _write_raw_health(home: Path, session_id: str, raw: bytes) -> Path:
    run_dir = home / "run"
    run_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(run_dir, 0o700)
    path = resident_health_path(home, session_id)
    path.write_bytes(raw)
    os.chmod(path, 0o600)
    return path


def test_resident_health_schema_validation_and_fail_closed_parsing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    sid = "a" * 32

    assert {
        "assignment_budget_missing",
        "assignment_budget_unreadable",
        "relay_offline",
        "relay_credentials_unavailable",
        "relay_credentials_invalid",
        "project_inbox_error",
        "provider_credentials_unavailable",
        "provider_auth_failed",
        "provider_offline",
        "budget_exhausted",
        "runtime_error",
    } <= RESIDENT_HEALTH_REASONS

    # Tokens may overshoot limit while remaining clamps to 0; capacity refusal uses last_turn.
    overshoot = _sample_health_payload(
        session_id=sid,
        process_state="stopped",
        exit_code=0,
        relay_state="closed",
        inbox_state="closed",
        inbox_reason="assignment_budget_missing",
        tokens_used=RESIDENT_TOKEN_LIMIT + 777,
        tokens_in_flight=1,
        tokens_state="exhausted",
        last_turn={
            "started_at": "2026-12-23T00:00:05.000000Z",
            "ended_at": "2026-12-23T00:00:06.000000Z",
            "outcome": "refused",
            "error_code": "session_tree_budget_capacity_reserved",
        },
    )
    snap = validate_resident_health(overshoot, expected_session_id=sid)
    assert snap.to_dict() == overshoot
    write_resident_health(home, snap)
    loaded = read_resident_health(home, sid)
    assert loaded.to_dict() == overshoot

    # Fail-closed validation rejects every malformed, redacted, or unknown-key variant.
    bad_payloads: list[dict[str, Any]] = [
        {k: v for k, v in overshoot.items() if k != "last_turn"},
        {**overshoot, "extra": 1},
        {**overshoot, "schema": "zeta.resident_health_v2"},
        {**overshoot, "memory": {"automatic": True}},
        {**overshoot, "process": {**overshoot["process"], "state": "ready", "exit_code": 0}},
        {**overshoot, "process": {**overshoot["process"], "state": "stopped", "exit_code": None}},
        {
            **overshoot,
            "process": {
                **overshoot["process"],
                "started_at": "2026-12-23T00:01:00.000000Z",
                "updated_at": "2026-12-23T00:00:59.000000Z",
            },
        },
        {**overshoot, "inbox": {**overshoot["inbox"], "reason": "session_tree_budget_capacity_reserved"}},
        {**overshoot, "provider": {**overshoot["provider"], "reason": "freeform exception detail"}},
        {**overshoot, "relay": {**overshoot["relay"], "address": "not-a-valid-relay-address"}},
        {**overshoot, "assignments": {**overshoot["assignments"], "limit": 201, "remaining": 199}},
        {**overshoot, "tokens": {**overshoot["tokens"], "remaining": 1}},
        {
            **overshoot,
            "last_turn": {
                "started_at": None,
                "ended_at": "2026-12-23T00:00:06.000000Z",
                "outcome": "failed",
                "error_code": "runtime_error",
            },
        },
    ]
    for bad in bad_payloads:
        with pytest.raises(ResidentHealthInvalidError):
            validate_resident_health(bad)

    # Duplicate JSON keys, session_id mismatch, empty, malformed, and oversized files fail closed.
    _write_raw_health(home, sid, b'{"schema":"zeta.resident_health_v1","schema":"zeta.resident_health_v1"}')
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)

    other = validate_resident_health(_sample_health_payload(session_id="c" * 32, process_state="stopped", exit_code=0))
    _write_raw_health(home, sid, json.dumps(other.to_dict()).encode("ascii"))
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)

    _write_raw_health(home, sid, b"")
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)

    _write_raw_health(home, sid, b" " * 20_000)
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)

    with pytest.raises(ResidentHealthNotFoundError):
        read_resident_health(home, "d" * 32)


@pytest.mark.platform
def test_resident_health_private_atomic_file_and_unsafe_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    sid = "1" * 32
    snap = validate_resident_health(_sample_health_payload(session_id=sid, process_state="stopped", exit_code=0))

    path = write_resident_health(home, snap)
    assert path == resident_health_path(home, sid)
    run_info = os.lstat(home / "run")
    file_info = os.lstat(path)
    assert stat.S_IMODE(run_info.st_mode) == 0o700
    assert stat.S_ISREG(file_info.st_mode)
    assert stat.S_IMODE(file_info.st_mode) == 0o600
    assert file_info.st_nlink == 1
    assert list((home / "run").glob("*.tmp")) == []

    # Group/world readable health file fails closed.
    os.chmod(path, 0o644)
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)
    os.chmod(path, 0o600)

    # Hard-linked health file fails closed.
    hard_link = home / "run" / "extra-link.json"
    os.link(path, hard_link)
    try:
        with pytest.raises(ResidentHealthInvalidError):
            read_resident_health(home, sid)
    finally:
        hard_link.unlink()

    # A reader that opened the file just before the writer's atomic replace reads
    # the complete old snapshot; its fd then reports st_nlink == 0, not unsafe.
    replaced = validate_resident_health(
        _sample_health_payload(session_id=sid, process_state="stopped", exit_code=1),
    )
    real_fstat = os.fstat
    replace_once = [True]

    def fstat_after_replace(fd: int) -> os.stat_result:
        if replace_once and stat.S_ISREG(real_fstat(fd).st_mode):
            replace_once.clear()
            write_resident_health(home, replaced)
        return real_fstat(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", fstat_after_replace)
        assert read_resident_health(home, sid).to_dict() == snap.to_dict()
    assert replace_once == []
    assert read_resident_health(home, sid).to_dict() == replaced.to_dict()
    write_resident_health(home, snap)

    # Group/world accessible run/ directory fails closed on both read and write.
    os.chmod(home / "run", 0o755)
    try:
        with pytest.raises(ResidentHealthInvalidError):
            read_resident_health(home, sid)
        with pytest.raises(ResidentHealthInvalidError):
            write_resident_health(home, snap)
    finally:
        os.chmod(home / "run", 0o700)

    # Symlinked health file fails closed.
    target = tmp_path / "outside.json"
    target.write_bytes(path.read_bytes())
    os.chmod(target, 0o600)
    path.unlink()
    os.symlink(target, path)
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)

    # Symlinked run/ directory fails closed.
    path.unlink()
    (home / "run").rmdir()
    real_run = tmp_path / "real-run"
    real_run.mkdir(mode=0o700)
    os.symlink(real_run, home / "run")
    with pytest.raises(ResidentHealthInvalidError):
        read_resident_health(home, sid)
    with pytest.raises(ResidentHealthInvalidError):
        write_resident_health(home, snap)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_cancelled_close_waiter_keeps_terminal_health_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _repo, sid, project_id, _addr = await asyncio.to_thread(_create_resident_fixture, tmp_path)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    resident = await ResidentSession.open(
        home, sid, project_id, relay_transport=wire, heartbeat_interval=0,
    )
    loop = asyncio.get_running_loop()
    write_started = asyncio.Event()
    release_write = Event()
    writes: list[str] = []

    def gate_write(home: Path, health: ResidentHealth) -> Path:
        state = health.process["state"]
        if state == "stopping":
            loop.call_soon_threadsafe(write_started.set)
            assert release_write.wait(timeout=hang_guard(10)), "stopping write was not released"
        path = write_resident_health(home, health)
        writes.append(state)
        return path

    close_waiter: asyncio.Task[None] | None = None
    try:
        await await_or_fail(resident.wait_until_idle(), what="resident idle before shutdown")
        await resident.flush_health()
        monkeypatch.setattr(resident_health, "write_resident_health", gate_write)
        close_waiter = asyncio.create_task(resident.close("shutdown"))
        await await_or_fail(write_started.wait(), what="off-loop stopping write started")
        close_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(close_waiter, what="cancelled close waiter returns")
    finally:
        release_write.set()
        await await_or_fail(resident.close("shutdown"), what="owned close publishes terminal health")
        if close_waiter is not None:
            await await_or_fail(asyncio.gather(close_waiter, return_exceptions=True), what="close waiter joined")

    snap = await asyncio.to_thread(read_resident_health, home, sid)
    assert writes[-1] == "stopped"
    assert set(writes[:-1]) == {"stopping"}
    assert snap.process["state"] == "stopped"
    assert snap.process["exit_code"] == EXIT_OK


@pytest.mark.platform
@pytest.mark.asyncio
async def test_resident_health_lifecycle_lease_stale_and_terminal_states(tmp_path: Path) -> None:
    home, _repo, sid, project_id, _addr = await asyncio.to_thread(_create_resident_fixture, tmp_path / "live")
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    observed_states: list[str] = []
    heartbeat_seen = asyncio.Event()
    initial_updated_at: list[str] = []

    def on_health(snap: ResidentHealth) -> None:
        observed_states.append(snap.process["state"])
        if snap.process["state"] == "ready":
            if not initial_updated_at:
                initial_updated_at.append(snap.process["updated_at"])
            elif snap.process["updated_at"] != initial_updated_at[0]:
                heartbeat_seen.set()

    resident = await ResidentSession.open(
        home,
        session_id=sid,
        project_id=project_id,
        relay_transport=wire,
        on_health_change=on_health,
        heartbeat_interval=0.05,
    )
    try:
        assert "starting" in observed_states
        live = await asyncio.to_thread(read_resident_health, home, sid)
        assert live.process["state"] == "ready"
        assert live.process["pid"] == os.getpid()
        assert live.process["exit_code"] is None
        assert live.memory == {"automatic": False}
        assert live.assignments["limit"] == RESIDENT_ASSIGNMENT_LIMIT
        assert live.tokens["limit"] == RESIDENT_TOKEN_LIMIT

        # Heartbeat refreshes process.updated_at off-loop while alive.
        await await_or_fail(heartbeat_seen.wait(), what="resident health heartbeat refresh")
        await resident.flush_health()
        refreshed = await asyncio.to_thread(read_resident_health, home, sid)
        assert refreshed.process["state"] == "ready"
        assert refreshed.process["updated_at"] > initial_updated_at[0]

        # Freshness boundary: >60s past updated_at becomes stale even while lease is held.
        updated_dt = datetime.fromisoformat(refreshed.process["updated_at"])
        still_fresh = await asyncio.to_thread(
            read_resident_health, home, sid, now=updated_dt + timedelta(seconds=30)
        )
        assert still_fresh.process["state"] == "ready"
        past_window = await asyncio.to_thread(
            read_resident_health, home, sid, now=updated_dt + timedelta(seconds=61)
        )
        assert past_window.process["state"] == "stale"
        assert past_window.process["exit_code"] is None

        # Wrong PID identity while headless lease is held becomes stale.
        # Stop both live writers first: the heartbeat (every 50 ms) and the
        # execution supervisor poll (every 2 s) republish this file with the
        # true pid and would replace the injected snapshot before the read.
        await resident._stop_heartbeat()
        await resident._execution.stop()
        await resident.flush_health()
        wrong_pid_snap = validate_resident_health({
            **refreshed.to_dict(),
            "process": {**refreshed.process, "pid": os.getpid() + 9999},
        })
        await asyncio.to_thread(write_resident_health, home, wrong_pid_snap)
        wrong_pid_read = await asyncio.to_thread(read_resident_health, home, sid)
        assert wrong_pid_read.process["state"] == "stale"
        assert wrong_pid_read.process["exit_code"] is None
    finally:
        await resident.close("sigterm", exit_code=EXIT_OK)

    # Clean shutdown publishes terminal stopped after lease release; stays stopped (not stale).
    stopped = await asyncio.to_thread(read_resident_health, home, sid)
    assert stopped.process["state"] == "stopped"
    assert stopped.process["exit_code"] == EXIT_OK
    assert stopped.relay["state"] == "closed"
    assert stopped.inbox["state"] == "closed"

    # Simulated SIGKILL crash: live snapshot on disk with no flock held -> stale even with live PID.
    now_iso = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    crashed = validate_resident_health(
        _sample_health_payload(
            session_id=sid,
            project_id=project_id,
            process_state="ready",
            pid=os.getpid(),
            started_at=now_iso,
            updated_at=now_iso,
        )
    )
    await asyncio.to_thread(write_resident_health, home, crashed)
    stale_after_crash = await asyncio.to_thread(read_resident_health, home, sid)
    assert stale_after_crash.process["state"] == "stale"
    assert stale_after_crash.process["exit_code"] is None

    # Non-headless lease owner (TUI) holding flock with same PID must still report stale.
    def _check_tui_owner_is_stale() -> ResidentHealth:
        tui_manager = SessionManager(home, owner_surface="tui")
        opened = tui_manager.open(sid)
        try:
            return read_resident_health(home, sid)
        finally:
            opened.store.close()
            tui_manager._storage_lease.close()
            if tui_manager.project_registry is not None:
                tui_manager.project_registry._storage_lease.close()

    stale_under_tui = await asyncio.to_thread(_check_tui_owner_is_stale)
    assert stale_under_tui.process["state"] == "stale"
    assert stale_under_tui.process["exit_code"] is None

    # Startup failure: missing v3 budget writes failed/67/assignment_budget_missing after lease release.
    miss_home, _r, miss_sid, miss_pid, _a = await asyncio.to_thread(
        _create_resident_fixture, tmp_path / "missing-budget", with_v3_budget=False
    )
    with pytest.raises(ResidentStartupError) as miss_exc:
        await ResidentSession.open(miss_home, session_id=miss_sid, project_id=miss_pid, relay_transport=wire)
    assert miss_exc.value.exit_code == EXIT_POLICY_INVALID
    assert miss_exc.value.reason == "assignment_budget_missing"
    miss_health = await asyncio.to_thread(read_resident_health, miss_home, miss_sid)
    assert miss_health.process["state"] == "failed"
    assert miss_health.process["exit_code"] == EXIT_POLICY_INVALID
    assert miss_health.inbox["reason"] == "assignment_budget_missing"

    # Startup failure: corrupt v3 budget writes failed/70/assignment_budget_unreadable after lease release.
    bad_home, _r, bad_sid, bad_pid, _a = await asyncio.to_thread(
        _create_resident_fixture, tmp_path / "corrupt-budget", with_v3_budget=True, corrupt_budget=True
    )
    with pytest.raises(ResidentStartupError) as bad_exc:
        await ResidentSession.open(bad_home, session_id=bad_sid, project_id=bad_pid, relay_transport=wire)
    assert bad_exc.value.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
    assert bad_exc.value.reason == "assignment_budget_unreadable"
    bad_health = await asyncio.to_thread(read_resident_health, bad_home, bad_sid)
    assert bad_health.process["state"] == "failed"
    assert bad_health.process["exit_code"] == EXIT_STORAGE_OR_RUNTIME_ERROR
    assert bad_health.inbox["reason"] == "assignment_budget_unreadable"


@pytest.mark.platform
def test_cli_resident_health_compact_json_and_exact_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("ZETA_HOME", str(home))
    sid = "2" * 32

    # Absent snapshot -> exit 65, error on stderr, empty stdout.
    assert main(["resident", "health", "--session", sid]) == EXIT_SESSION_INVALID
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not found" in captured.err

    # Malformed / prefix session ID -> exit 65.
    assert main(["resident", "health", "--session", "2" * 8]) == EXIT_SESSION_INVALID
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid" in captured.err

    # Disallowed root flag -> exit 2.
    assert main(["--provider", "claude", "resident", "health", "--session", sid]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--provider" in captured.err

    # Stopped snapshot -> exit 0, one compact JSON line matching exact schema.
    stopped_payload = _sample_health_payload(session_id=sid, process_state="stopped", exit_code=0)
    write_resident_health(home, validate_resident_health(stopped_payload))
    assert main(["resident", "health", "--session", sid]) == EXIT_OK
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    assert ": " not in lines[0]
    assert json.loads(lines[0]) == stopped_payload

    # Stale snapshot (live state on disk with no lease) -> exit 0 with process.state == "stale".
    stale_source = _sample_health_payload(session_id=sid, process_state="degraded", relay_state="degraded", relay_reason="relay_offline")
    write_resident_health(home, validate_resident_health(stale_source))
    assert main(["resident", "health", "--session", sid]) == EXIT_OK
    captured = capsys.readouterr()
    assert captured.err == ""
    parsed_stale = json.loads(captured.out.strip())
    assert parsed_stale["process"]["state"] == "stale"
    assert parsed_stale["process"]["exit_code"] is None
    assert parsed_stale["relay"]["reason"] == "relay_offline"

    # Corrupt file -> exit 65.
    _write_raw_health(home, sid, b"{broken")
    assert main(["resident", "health", "--session", sid]) == EXIT_SESSION_INVALID
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err != ""


@pytest.mark.asyncio
async def test_tui_resident_health_real_render_and_child_view_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    target_sid = "3" * 32
    target_health = validate_resident_health(
        _sample_health_payload(
            session_id=target_sid,
            process_state="stopped",
            exit_code=0,
            relay_state="closed",
            inbox_state="closed",
            assignments_used=7,
            assignments_reconciling=2,
            tokens_used=250_000,
        )
    )
    await asyncio.to_thread(write_resident_health, home, target_health)

    loop = AgentLoop(
        FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty(), budget_home=home,
    )
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    try:
        # Enable resident budget on root so /status displays viewed-session assignments.
        app._submit_input("/resident-budget enable")
        await await_submission_pipeline(app)

        # Real TUI submission of /resident-health <sid> renders shared format_resident_health output.
        app._submit_input(f"/resident-health {target_sid}")
        await await_submission_pipeline(app)
        rendered = "\n".join(app._transcript.lines(200))
        expected = format_resident_health(target_health)
        for line in expected.splitlines():
            assert line in rendered

        # Usage and unavailable paths render cleanly through the real pipeline.
        assert await app.slash_resident_health("") == "usage: /resident-health <full-session-id>"
        assert await app.slash_resident_health("short") == "usage: /resident-health <full-session-id>"
        absent_msg = await app.slash_resident_health("4" * 32)
        assert "no snapshot for session" in absent_msg

        # Child-view isolation: /status does not inherit parent resident assignments,
        # and bare /resident-health never implicitly displays parent resident health.
        child_dir = opened.store.session_dir / "children" / ("f" * 32)
        # test-contract: seam switch viewed session to a child while keeping live parent root loop.
        monkeypatch.setattr(app, "_viewed_session_path", lambda: child_dir)
        monkeypatch.setattr(
            app._agent_navigation,
            "child_metadata",
            lambda: {"handle": f"{sid}:{'f' * 32}", "state": "waiting", "model": "offline"},
        )
        app._submit_input("/status")
        await await_or_fail(app._overlay_load, what="child view status card")
        card = app._status_card.create_content(width=120, height=app._status_card.line_count + 2)
        child_card = "\n".join(
            "".join(text for _, text in card.get_line(i)) for i in range(card.line_count)
        )
        assert "assignments: 0/200" not in child_card
        assert "assignments" not in format_status(**viewed_session_status(app)).plain
        app.close_status_card()

        assert await app.slash_resident_health("") == "usage: /resident-health <full-session-id>"
        assert await app.slash_resident_health(target_sid) == expected
    finally:
        await app.close()
        await asyncio.to_thread(manager._storage_lease.close)
        if manager.project_registry is not None:
            await asyncio.to_thread(manager.project_registry._storage_lease.close)


def _prepare_serve_home(root: Path, target_epoch: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    advance(home, expected_epoch=0, target_epoch=target_epoch)
    return home


@pytest.mark.platform
@pytest.mark.asyncio
async def test_serve_resident_health_negotiation_access_errors_and_slash_render(
    tmp_path: Path,
) -> None:
    # 1. Epoch-22 home with a real resident health snapshot over a real Unix serve socket.
    root = tmp_path / "epoch22"
    home = await asyncio.to_thread(_prepare_serve_home, root, WRITER_EPOCH)

    sid = "5" * 32
    stopped_payload = _sample_health_payload(
        session_id=sid,
        process_state="stopped",
        exit_code=0,
        relay_state="closed",
        inbox_state="closed",
        assignments_used=3,
        assignments_reconciling=0,
        tokens_used=50_000,
    )
    stopped_snap = validate_resident_health(stopped_payload)
    await asyncio.to_thread(write_resident_health, home, stopped_snap)

    stale_sid = "6" * 32
    stale_source = validate_resident_health(
        _sample_health_payload(
            session_id=stale_sid,
            process_state="ready",
            relay_state="live",
        )
    )
    await asyncio.to_thread(write_resident_health, home, stale_source)

    corrupt_sid = "7" * 32
    await asyncio.to_thread(_write_raw_health, home, corrupt_sid, b"{not json")

    contract = await ServeContract.start(root, "unix")
    try:
        # Unnegotiated controller: feature absent -> -32601 and slash_run client_only.
        plain = await contract.connect("controller")
        plain_hello = await plain.request("hello-plain", "hello", {"protocol_version": "1.2"})
        assert "resident_health" not in plain_hello["result"]["capabilities"]["requests"]
        unneg = await plain.request("unneg", "resident_health", {"session_id": sid})
        assert unneg["error"]["code"] == -32601

        created = await plain.request("new", "new_session", {})
        attached_sid = created["result"]["session"]["session_id"]
        unneg_slash = await plain.request(
            "slash-unneg", "slash_run", {"session_id": attached_sid, "text": f"/resident-health {sid}"}
        )
        assert unneg_slash["result"] == {"kind": "client_only", "name": "resident-health"}
        await plain.close()

        # Observer negotiating resident_health_v1: hidden from capabilities, rejected with -32008.
        observer = await contract.connect("observer")
        obs_hello = await observer.request(
            "hello-obs",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers", "resident_health_v1"],
            },
        )
        assert "resident_health" not in obs_hello["result"]["capabilities"]["requests"]
        obs_reply = await observer.request("obs-health", "resident_health", {"session_id": sid})
        assert obs_reply["error"]["code"] == -32008
        assert obs_reply["error"]["data"] == {
            "code": "observer_read_only",
            "method": "resident_health",
            "reason": "observer_read_only",
        }
        await observer.close()

        # Negotiated controller: reads full exact object without attaching, validates errors, and renders /resident-health.
        ctrl = await contract.connect("controller")
        ctrl_hello = await ctrl.request(
            "hello-ctrl",
            "hello",
            {"protocol_version": "1.2", "features": ["resident_health_v1"]},
        )
        assert "resident_health_v1" in ctrl_hello["result"]["capabilities"]["features"]
        assert "resident_health" in ctrl_hello["result"]["capabilities"]["requests"]

        # Full exact object without attaching a session.
        res = await ctrl.request("health-ok", "resident_health", {"session_id": sid})
        assert res["result"] == stopped_payload

        # Stale lease-verified snapshot returns process.state == "stale" with exit_code == None.
        stale_res = await ctrl.request("health-stale", "resident_health", {"session_id": stale_sid})
        assert stale_res["result"]["process"]["state"] == "stale"
        assert stale_res["result"]["process"]["exit_code"] is None

        # Absent snapshot -> -32005 state_unavailable; corrupt snapshot -> -32000 corrupt_state.
        missing_res = await ctrl.request("health-miss", "resident_health", {"session_id": "8" * 32})
        assert missing_res["error"]["code"] == -32005
        assert missing_res["error"]["data"]["code"] == "state_unavailable"

        corrupt_res = await ctrl.request("health-bad", "resident_health", {"session_id": corrupt_sid})
        assert corrupt_res["error"]["code"] == -32000
        assert corrupt_res["error"]["data"] == {
            "code": "corrupt_state",
            "resource": "resident_health",
        }

        # Invalid params -> -32602.
        for req_id, bad_params in (
            ("bad-short", {"session_id": "abc"}),
            ("bad-upper", {"session_id": "A" * 32}),
            ("bad-extra", {"session_id": sid, "extra": 1}),
            ("bad-empty", {}),
        ):
            bad_res = await ctrl.request(req_id, "resident_health", bad_params)
            assert bad_res["error"]["code"] == -32602

        # Shared slash renderer through real serve slash_run matches format_resident_health verbatim.
        resumed = await ctrl.request("resume", "resume", {"session_id": attached_sid})
        assert resumed["result"]["session"]["session_id"] == attached_sid
        slash_res = await ctrl.request(
            "slash-ok", "slash_run", {"session_id": attached_sid, "text": f"/resident-health {sid}"}
        )
        assert slash_res["result"] == {
            "kind": "output",
            "text": format_resident_health(stopped_snap),
        }
        await ctrl.close()
    finally:
        await await_or_fail(contract.close(), what="close epoch-22 serve contract", timeout=hang_guard())

    # 2. Epoch-21 home must NOT negotiate resident_health_v1 and must reject resident_health with -32601.
    root21 = tmp_path / "epoch21"
    await asyncio.to_thread(_prepare_serve_home, root21, 21)
    contract21 = await ServeContract.start(root21, "unix")
    try:
        c21 = await contract21.connect("controller")
        h21 = await c21.request(
            "hello-21",
            "hello",
            {"protocol_version": "1.2", "features": ["resident_health_v1"]},
        )
        assert "resident_health_v1" not in h21["result"]["capabilities"].get("features", [])
        assert "resident_health" not in h21["result"]["capabilities"]["requests"]
        r21 = await c21.request("health-21", "resident_health", {"session_id": sid})
        assert r21["error"]["code"] == -32601
        await c21.close()
    finally:
        await await_or_fail(contract21.close(), what="close epoch-21 serve contract", timeout=hang_guard())
