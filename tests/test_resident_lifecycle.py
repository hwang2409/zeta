"""Tests for ZETA-560 slice 2: foreground resident lifecycle, validation, lazy credentials, and shutdown."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_relay import ORIGIN, FakeRelay
from zeta.accounts import (
    AccountCredentialLockTimeoutError,
    AccountId,
)
from zeta.cli.main import build_parser, main
from zeta.core.session import SessionManager
from zeta.core.session_execution import execution_owner_state
from zeta.core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetError,
    BudgetWindowPolicy,
    SessionTreeBudget,
)
from zeta.oauth import OAuthTokens
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import ErrorInfo, StreamEvent, StreamEventType
from zeta.providers.completion import CompletionControl, CompletionRun
from zeta.providers.ollama import OllamaError
from zeta.relay.client import RelayClient, exchange_enrollment
from zeta.relay.credential import save_credential
from zeta.resident import (
    EXIT_OK,
    EXIT_POLICY_INVALID,
    EXIT_PROJECT_OR_RELAY_INVALID,
    EXIT_SESSION_INVALID,
    EXIT_SESSION_OWNED,
    EXIT_SIGINT,
    EXIT_STORAGE_EPOCH,
    EXIT_STORAGE_OR_RUNTIME_ERROR,
    EXIT_USAGE,
    ResidentHealth,
    ResidentProviderUnavailableError,
    ResidentSession,
    ResidentStartupError,
)
from zeta.runtime._async_close import CloseOutcome
from zeta.storage_format import WRITER_EPOCH, open_writer

_FAKE_RELAY_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


class _RelayWire(httpx.MockTransport):
    def __init__(self) -> None:
        self.fake = FakeRelay(lambda: (datetime.now(UTC) - _FAKE_RELAY_EPOCH).total_seconds())
        self.faults: dict[str, list[Any]] = {}
        self.routes: list[str] = []
        super().__init__(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        self.routes.append(route)
        if self.faults.get(route):
            return await self.faults[route].pop(0)(request)
        return await self.fake.handle(request)


async def _enroll_relay(home: Path, wire: _RelayWire, machine: str = "node-a") -> None:
    token = wire.fake.issue_token()
    credential = await exchange_enrollment(ORIGIN, machine, token, transport=wire)
    save_credential(home, credential, replace=True)


def _create_resident_fixture(
    tmp_path: Path,
    *,
    provider: str = "claude",
    model: str = "claude-sonnet-4-6",
    relay_machine: str = "node-a",
    relay_name: str = "resident",
    senders: tuple[str, ...] = ("ctrl/p_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/lead",),
    with_v3_budget: bool = True,
    with_v2_budget: bool = False,
    settings_toml: str | None = None,
    epoch: int = WRITER_EPOCH,
) -> tuple[Path, Path, str, str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    repo = tmp_path / "repo"
    repo.mkdir()
    if settings_toml is not None:
        (home / "settings.toml").write_text(settings_toml, encoding="utf-8")

    # Initialize home at the requested epoch cleanly via open_writer / manifest.
    with open_writer(home):
        pass
    if epoch != WRITER_EPOCH:
        (home / "storage-format.json").write_text(
            f'{{"writer_epoch":{epoch}}}\n', encoding="utf-8"
        )

    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "local", repo)
    project_id = project.project_id

    manager = SessionManager(home, owner_surface="headless")
    opened = manager.create(
        provider=provider,
        model=model,
        cwd=repo,
        project_id=project_id,
    )
    session_id = opened.metadata.session_id
    relay_address = f"{relay_machine}/{project_id}/{relay_name}"
    try:
        manager.set_relay_address(opened.metadata, relay_address)
        if senders:
            manager.set_relay_assignment_senders(opened.metadata, senders)
        if with_v3_budget:
            budget = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch)
            asyncio.run(
                budget.create(
                    RESIDENT_LIMITS,
                    window_policy=RESIDENT_WINDOW_POLICY,
                    assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
                )
            )
        elif with_v2_budget:
            budget = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch)
            asyncio.run(
                budget.create(
                    RESIDENT_LIMITS,
                    window_policy=BudgetWindowPolicy((80,)),
                )
            )
    finally:
        opened.store.close()
        manager._storage_lease.close()
        if manager.project_registry is not None:
            manager.project_registry._storage_lease.close()
    registry._storage_lease.close()
    return home, repo, session_id, project_id, relay_address


async def _create_resident_fixture_async(
    tmp_path: Path, **kwargs: Any
) -> tuple[Path, Path, str, str, str]:
    return await asyncio.to_thread(_create_resident_fixture, tmp_path, **kwargs)


def _write_account(home: Path, provider: str = "anthropic", label: str = "primary") -> AccountId:
    account = AccountId(provider, label)
    tokens = OAuthTokens(
        access_token="access-token-test",
        refresh_token="refresh-token-test",
        expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
    )
    named_account_credentials(home, provider, label).save(tokens)
    return account


class _FakeOwnedBackend:
    def __init__(self, provider: str, model: str, *, fail_with: BaseException | None = None) -> None:
        self.provider = provider
        self.model = model
        self.fail_with = fail_with
        self.retired = False
        self.closed = False
        self.close_count = 0
        self.token_budget: int | None = None
        self.calls = 0

    @property
    def connection_setup_count(self) -> int:
        return 1

    def set_token_budget(self, token_budget: int | None) -> None:
        self.token_budget = token_budget

    def retire(self) -> None:
        self.retired = True

    async def aclose(self, *, report_failure: Any = None) -> CloseOutcome:
        del report_failure
        self.closed = True
        self.close_count += 1
        return CloseOutcome(())

    def complete(
        self,
        messages: Sequence[Any],
        tool_schemas: Sequence[Any],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        del messages, tool_schemas, control
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        raise AssertionError("resident idle lifecycle should not invoke complete")


def test_cli_exact_syntax_and_rejects_disallowed_root_flags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    parser = build_parser()
    parsed = parser.parse_args(
        ["resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32]
    )
    assert parsed.command == "resident"
    assert parsed.resident_action == "run"
    assert parsed.session == "a" * 32
    assert parsed.project == "p_" + "b" * 32

    for bad_argv in (
        ["resident"],
        ["resident", "run"],
        ["resident", "run", "--session", "a" * 32],
        ["resident", "run", "--project", "p_" + "b" * 32],
        ["resident", "health", "--session", "a" * 32],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == EXIT_USAGE

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "isolated"))
    for disallowed in (
        ["--continue", "resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32],
        ["--resume", "a" * 32, "resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32],
        ["--no-session", "resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32],
        ["--auto-memory", "resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32],
        ["--provider", "claude", "resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32],
        ["--format", "json", "resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32],
    ):
        code = main(disallowed)
        captured = capsys.readouterr()
        assert code == EXIT_USAGE
        assert captured.out == ""
        assert "not allowed" in captured.err


def test_cli_does_not_read_stdin_or_write_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    class _ForbiddenStdin:
        def isatty(self) -> bool:
            return False

        def read(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("resident run must never read stdin")

        def readline(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("resident run must never read stdin")

    monkeypatch.setattr(sys, "stdin", _ForbiddenStdin())
    home = tmp_path / "missing-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    code = main(["resident", "run", "--session", "a" * 32, "--project", "p_" + "b" * 32])
    captured = capsys.readouterr()
    assert code == EXIT_SESSION_INVALID
    assert captured.out == ""
    assert not home.exists()


@pytest.mark.asyncio
async def test_validation_exit_codes_session_project_relay_policy_epoch(tmp_path: Path) -> None:
    # 65: malformed session id (prefix, child, traversal) & missing home
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(tmp_path / "none", "deadbeef", "p_" + "a" * 32)
    assert exc.value.exit_code == EXIT_SESSION_INVALID

    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(tmp_path / "none", ("a" * 32) + ":1", "p_" + "a" * 32)
    assert exc.value.exit_code == EXIT_SESSION_INVALID

    # 66: malformed project id
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(tmp_path / "none", "a" * 32, "not-a-project-id")
    assert exc.value.exit_code == EXIT_PROJECT_OR_RELAY_INVALID

    # 65: missing session in existing home
    home, _, session_id, project_id, _ = await _create_resident_fixture_async(tmp_path / "case1")
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home, "f" * 32, project_id)
    assert exc.value.exit_code == EXIT_SESSION_INVALID

    # 65: child session rejected
    meta_path = home / "sessions" / session_id / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["parent_session_id"] = "1" * 32
    meta.pop("relay_address", None)
    meta.pop("relay_assignment_senders", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home, session_id, project_id)
    assert exc.value.exit_code == EXIT_SESSION_INVALID

    # 65: attention fork rejected
    home_f, _, sid_f, pid_f, _ = await _create_resident_fixture_async(tmp_path / "case_fork")
    fork_file = home_f / "sessions" / sid_f / "attention_fork.json"
    fork_file.write_text(
        json.dumps({
            "forked_from_session": "1" * 32,
            "forked_at_entry": "e" * 32,
            "attention_id": "a" * 32,
        }),
        encoding="utf-8",
    )
    os.chmod(fork_file, 0o600)
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home_f, sid_f, pid_f)
    assert exc.value.exit_code == EXIT_SESSION_INVALID

    # 66: mismatched project id
    home2, _, sid2, pid2, _ = await _create_resident_fixture_async(tmp_path / "case2")
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home2, sid2, "p_" + "9" * 32)
    assert exc.value.exit_code == EXIT_PROJECT_OR_RELAY_INVALID

    # 66: missing saved relay address
    meta2_path = home2 / "sessions" / sid2 / "meta.json"
    meta2 = json.loads(meta2_path.read_text(encoding="utf-8"))
    meta2.pop("relay_address", None)
    meta2_path.write_text(json.dumps(meta2), encoding="utf-8")
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home2, sid2, pid2)
    assert exc.value.exit_code == EXIT_PROJECT_OR_RELAY_INVALID

    # 66: cwd outside project canonical root
    home_cwd, _, _, pid_cwd, _ = await _create_resident_fixture_async(tmp_path / "case_cwd")
    outside = tmp_path / "outside_dir"
    outside.mkdir()

    def _create_outside_session() -> tuple[str, str]:
        reg = ProjectRegistry(home_cwd / "projects")
        other = reg.create_project("other", "local", outside)
        reg._storage_lease.close()
        mgr = SessionManager(home_cwd, owner_surface="headless")
        bad_opened = mgr.create(provider="claude", model="claude-sonnet-4-6", cwd=outside, project_id=pid_cwd)
        mgr.set_relay_address(bad_opened.metadata, f"node-a/{pid_cwd}/resident")
        mgr.set_relay_assignment_senders(bad_opened.metadata, ("ctrl/p_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/lead",))
        bad_sid = bad_opened.metadata.session_id
        bad_opened.store.close()
        mgr._storage_lease.close()
        if mgr.project_registry is not None:
            mgr.project_registry._storage_lease.close()
        return other.project_id, bad_sid

    other_pid, bad_sid = await asyncio.to_thread(_create_outside_session)
    assert other_pid != pid_cwd
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home_cwd, bad_sid, pid_cwd)
    assert exc.value.exit_code == EXIT_PROJECT_OR_RELAY_INVALID

    # 67: empty relay_assignment_senders
    home3, _, sid3, pid3, _ = await _create_resident_fixture_async(tmp_path / "case3", senders=())
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home3, sid3, pid3)
    assert exc.value.exit_code == EXIT_POLICY_INVALID

    # 67: inbox disabled in settings.toml
    home4, _, sid4, pid4, _ = await _create_resident_fixture_async(
        tmp_path / "case4", settings_toml="[inbox]\nenabled = false\n"
    )
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home4, sid4, pid4)
    assert exc.value.exit_code == EXIT_POLICY_INVALID

    # 67: structurally invalid stored provider/model mismatch
    home5, _, sid5, pid5, _ = await _create_resident_fixture_async(tmp_path / "case5")
    meta5_path = home5 / "sessions" / sid5 / "meta.json"
    meta5 = json.loads(meta5_path.read_text(encoding="utf-8"))
    meta5["model"] = "gpt-5.6-luna"  # codex model on claude provider
    meta5_path.write_text(json.dumps(meta5), encoding="utf-8")
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home5, sid5, pid5)
    assert exc.value.exit_code == EXIT_POLICY_INVALID

    # 69: home writer epoch below development epoch 22 (with explicit advance command)
    home6, _, sid6, pid6, _ = await _create_resident_fixture_async(
        tmp_path / "case6", with_v3_budget=False, epoch=WRITER_EPOCH - 1
    )
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home6, sid6, pid6)
    assert exc.value.exit_code == EXIT_STORAGE_EPOCH
    assert f"zeta storage-format advance --expected-epoch {WRITER_EPOCH - 1} --target-epoch {WRITER_EPOCH}" in str(exc.value)
    # Home manifest was not mutated.
    assert json.loads((home6 / "storage-format.json").read_text(encoding="utf-8"))["writer_epoch"] == WRITER_EPOCH - 1


@pytest.mark.platform
@pytest.mark.asyncio
async def test_budget_missing_vs_unreadable_fail_closed_distinct(tmp_path: Path) -> None:
    # Missing file -> assignment_budget_missing (67), never created!
    home1, _, sid1, pid1, _ = await _create_resident_fixture_async(tmp_path / "missing", with_v3_budget=False)
    budget_path1 = home1 / "sessions" / sid1 / "session_tree_budget.json"
    assert not budget_path1.exists()
    seen_health: list[ResidentHealth] = []
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home1, sid1, pid1, on_health_change=seen_health.append)
    assert exc.value.exit_code == EXIT_POLICY_INVALID
    assert exc.value.reason == "assignment_budget_missing"
    assert not budget_path1.exists()
    assert seen_health and seen_health[-1].inbox["reason"] == "assignment_budget_missing"
    assert seen_health[-1].process["state"] == "failed"
    assert seen_health[-1].process["exit_code"] == EXIT_POLICY_INVALID

    # Valid v2 file -> assignment_budget_missing (67), never upgraded/mutated!
    home2, _, sid2, pid2, _ = await _create_resident_fixture_async(
        tmp_path / "v2", with_v3_budget=False, with_v2_budget=True
    )
    budget_path2 = home2 / "sessions" / sid2 / "session_tree_budget.json"
    before_bytes = budget_path2.read_bytes()
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home2, sid2, pid2)
    assert exc.value.exit_code == EXIT_POLICY_INVALID
    assert exc.value.reason == "assignment_budget_missing"
    assert budget_path2.read_bytes() == before_bytes

    # Malformed budget -> assignment_budget_unreadable (70)
    home3, _, sid3, pid3, _ = await _create_resident_fixture_async(tmp_path / "corrupt")
    budget_path3 = home3 / "sessions" / sid3 / "session_tree_budget.json"
    budget_path3.write_text("{corrupt", encoding="utf-8")
    os.chmod(budget_path3, 0o600)
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home3, sid3, pid3)
    assert exc.value.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
    assert exc.value.reason == "assignment_budget_unreadable"

    # Unsafe mode 0644 -> assignment_budget_unreadable (70)
    home4, _, sid4, pid4, _ = await _create_resident_fixture_async(tmp_path / "unsafe_mode")
    budget_path4 = home4 / "sessions" / sid4 / "session_tree_budget.json"
    os.chmod(budget_path4, 0o644)
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home4, sid4, pid4)
    assert exc.value.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
    assert exc.value.reason == "assignment_budget_unreadable"

    # Hardlink (nlink == 2) -> assignment_budget_unreadable (70)
    home5, _, sid5, pid5, _ = await _create_resident_fixture_async(tmp_path / "hardlink")
    budget_path5 = home5 / "sessions" / sid5 / "session_tree_budget.json"
    os.link(budget_path5, tmp_path / "hardlink" / "alias.json")
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home5, sid5, pid5)
    assert exc.value.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
    assert exc.value.reason == "assignment_budget_unreadable"

    # Disappearing budget during runtime -> closes admission, exits 70 with assignment_budget_unreadable
    home6, _, sid6, pid6, _ = await _create_resident_fixture_async(tmp_path / "disappear")
    wire = _RelayWire()
    await _enroll_relay(home6, wire)
    resident = await ResidentSession.open(home6, sid6, pid6, relay_transport=wire)
    try:
        (home6 / "sessions" / sid6 / "session_tree_budget.json").unlink()
        with pytest.raises(BudgetError):
            await resident.verify_budget_integrity()
        assert resident.admission_closed is True
        outcome = await resident.run()
        assert outcome.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
        assert outcome.reason == "assignment_budget_unreadable"
        terminal = resident.health()
        assert terminal.process["state"] == "failed"
        assert terminal.process["exit_code"] == EXIT_STORAGE_OR_RUNTIME_ERROR
        assert terminal.inbox["reason"] == "assignment_budget_unreadable"
    finally:
        await resident.close("test_cleanup")


@pytest.mark.asyncio
async def test_idle_relay_restore_zero_provider_calls_memory_off_and_detached_wake(
    tmp_path: Path,
) -> None:
    # Even when settings.toml enables automatic memory, resident mode forces it off.
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path,
        settings_toml="[memory]\nauto = true\n",
    )
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    builder_calls = 0

    def spy_builder(provider: str, model: str | None, **kwargs: Any):
        nonlocal builder_calls
        builder_calls += 1
        return _FakeOwnedBackend(provider, model or "claude-sonnet-4-6"), model or "claude-sonnet-4-6"

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=spy_builder,
        relay_transport=wire,
    )
    try:
        # Zero provider calls at startup even with no provider accounts logged in!
        assert builder_calls == 0
        assert resident.composition.memory_reconciler is None
        assert resident.loop.memory_reconciler is None
        assert resident.loop.automatic_memory_off == "off"
        assert resident.composition.policy.asks_deny is True
        assert resident.loop._background_owner._wake_callback is None
        assert resident.loop._resident_inbox_detached is True

        health = resident.health()
        assert health.schema == "zeta.resident_health_v1"
        assert health.process["state"] == "ready"
        assert health.relay == {"state": "live", "address": relay_address, "reason": None}
        assert health.provider == {"state": "unknown", "reason": None}
        assert health.memory == {"automatic": False}
        assert health.assignments["limit"] == RESIDENT_ASSIGNMENT_LIMIT
        assert health.assignments["used"] == 0
        assert health.tokens["limit"] == 5_000_000

        # Deliver an incoming relay message while idle: imported durably as `new`,
        # zero inbox notifications produced, and zero model turns run (wake detached until slice 3).
        sender_cred = await exchange_enrollment(
            ORIGIN, "ctrl", wire.fake.issue_token(), transport=wire
        )
        sender_client = RelayClient(sender_cred, transport=wire)
        try:
            sender_join = await sender_client.join(
                "p_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "e" * 32, "lead"
            )
            await sender_client.send(
                sender_join,
                "1" * 32,
                relay_address,
                "change_request",
                "hello",
                "ping",
                None,
            )
        finally:
            await sender_client.aclose()

        def _list_inbox() -> list[dict[str, Any]]:
            registry = ProjectRegistry(home / "projects")
            try:
                inbox = ProjectInbox(registry, sessions_root=home / "sessions")
                return inbox.read(project_id)["new"]
            finally:
                registry._storage_lease.close()

        deadline = time.monotonic() + 3.0
        listed: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            listed = await asyncio.to_thread(_list_inbox)
            if listed:
                break
            await asyncio.sleep(0.05)
        assert len(listed) == 1
        assert listed[0]["id"] == "1" * 32
        assert builder_calls == 0
        assert resident.loop.store.agent_notifications() == []
    finally:
        await resident.close("test_done")


@pytest.mark.asyncio
async def test_relay_credential_and_network_degradation_stay_live(tmp_path: Path) -> None:
    # Missing relay enrollment -> stays live & degraded with relay_credentials_unavailable
    home1, _, sid1, pid1, addr1 = await _create_resident_fixture_async(tmp_path / "no_relay_cred")
    r1 = await ResidentSession.open(home1, sid1, pid1)
    try:
        h1 = r1.health()
        assert h1.process["state"] == "degraded"
        assert h1.relay["state"] == "degraded"
        assert h1.relay["address"] == addr1
        assert h1.relay["reason"] == "relay_credentials_unavailable"
    finally:
        await r1.close("done")

    # Revoked relay credential (401) -> stays live & degraded with relay_credentials_invalid
    home2, _, sid2, pid2, _ = await _create_resident_fixture_async(tmp_path / "revoked_relay")
    wire2 = _RelayWire()
    await _enroll_relay(home2, wire2)

    async def fail_401(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"code": "unauthorized", "message": "revoked"}})

    wire2.faults["join"] = [fail_401]
    r2 = await ResidentSession.open(home2, sid2, pid2, relay_transport=wire2)
    try:
        h2 = r2.health()
        assert h2.process["state"] == "degraded"
        assert h2.relay["state"] == "degraded"
        assert h2.relay["reason"] == "relay_credentials_invalid"
    finally:
        await r2.close("done")

    # Offline relay (503 / transport) -> stays live & reconnecting with relay_offline
    home3, _, sid3, pid3, _ = await _create_resident_fixture_async(tmp_path / "offline_relay")
    wire3 = _RelayWire()
    await _enroll_relay(home3, wire3)

    async def fail_offline(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("relay unreachable")

    wire3.faults["join"] = [fail_offline]
    r3 = await ResidentSession.open(home3, sid3, pid3, relay_transport=wire3)
    try:
        h3 = r3.health()
        assert h3.process["state"] == "degraded"
        assert h3.relay["state"] == "reconnecting"
        assert h3.relay["reason"] == "relay_offline"
    finally:
        # Must close promptly without waiting for relay recovery!
        await asyncio.wait_for(r3.close("sigterm"), timeout=3.0)


@pytest.mark.asyncio
async def test_lazy_provider_credentials_missing_transient_revoked_repaired_and_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, _, session_id, project_id, _ = await _create_resident_fixture_async(tmp_path)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    loop_thread_id = threading.get_ident()
    builder_threads: list[int] = []
    built_backends: list[_FakeOwnedBackend] = []

    def spy_builder(provider: str, model: str | None, **kwargs: Any):
        builder_threads.append(threading.get_ident())
        backend = _FakeOwnedBackend(provider, model or "claude-sonnet-4-6")
        built_backends.append(backend)
        return backend, backend.model

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=spy_builder,
        relay_transport=wire,
    )
    try:
        assert builder_threads == []
        assert resident.health().provider == {"state": "unknown", "reason": None}
        # Direct completion before lazy resolution fails closed without calling builder.
        with pytest.raises(ResidentProviderUnavailableError):
            resident.backend_owner.complete((), (), control=None)  # type: ignore[arg-type]
        assert builder_threads == []

        # 1. Missing credentials -> degraded provider_credentials_unavailable, relay stays live.
        res1 = await resident.backend_owner.prepare_for_turn()
        assert res1.ready is False
        assert res1.reason == "provider_credentials_unavailable"
        assert resident.health().provider == {
            "state": "degraded",
            "reason": "provider_credentials_unavailable",
        }
        assert resident.health().process["state"] == "degraded"
        assert resident.health().relay["state"] == "live"

        # 2. Repair credentials on disk without process restart -> recovers off-loop!
        await asyncio.to_thread(_write_account, home)
        res2 = await resident.backend_owner.prepare_for_turn()
        assert res2.ready is True
        assert res2.provider_state == "ready"
        assert res2.reason is None
        assert len(builder_threads) == 1
        assert builder_threads[0] != loop_thread_id  # strictly off the event-loop thread!
        assert resident.health().provider == {"state": "ready", "reason": None}
        assert resident.health().process["state"] == "ready"

        # 3. Revoked credentials detected during a call -> marks degraded & invalidates backend.
        reason = resident.backend_owner.record_call_failure(
            ErrorInfo("auth_error", "token revoked", status_code=401, provider_error=True)
        )
        assert reason == "provider_auth_failed"
        assert built_backends[-1].retired is True
        assert resident.health().provider == {"state": "degraded", "reason": "provider_auth_failed"}
        assert resident.health().process["state"] == "degraded"

        # 4. Transient account-store lock timeout -> degraded, not fatal exit!
        def lock_timeout(*args: Any, **kwargs: Any):
            assert threading.get_ident() != loop_thread_id
            raise AccountCredentialLockTimeoutError()

        monkeypatch.setattr(
            "zeta.accounts.session.SessionAccountContext.require_active_available",
            lock_timeout,
        )
        res3 = await resident.backend_owner.prepare_for_turn()
        assert res3.ready is False
        assert res3.reason == "provider_credentials_unavailable"
        assert resident.health().relay["state"] == "live"

        # 5. Transient fault clears -> next admission recovers to ready without restart!
        monkeypatch.undo()
        res4 = await resident.backend_owner.prepare_for_turn()
        assert res4.ready is True
        assert resident.health().provider == {"state": "ready", "reason": None}
        assert len(builder_threads) == 2
        assert all(tid != loop_thread_id for tid in builder_threads)
    finally:
        await resident.close("done")
    assert all(b.closed for b in built_backends)


@pytest.mark.asyncio
async def test_repeated_provider_failure_closes_superseded_backends_and_bounds_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, _, session_id, project_id, _ = await _create_resident_fixture_async(tmp_path)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    unwind_events: list[tuple[int, bool]] = []
    built_backends: list[_FakeOwnedBackend] = []

    class _FailingRun:
        def __init__(
            self,
            backend: _FakeOwnedBackend,
            index: int,
            *,
            event: StreamEvent | None = None,
            exc: BaseException | None = None,
        ) -> None:
            self._backend = backend
            self._index = index
            self._event = event
            self._exc = exc
            self._done = False
            self.unwound = False

        def __aiter__(self) -> _FailingRun:
            return self

        async def __anext__(self) -> StreamEvent:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            if self._exc is not None:
                raise self._exc
            assert self._event is not None
            return self._event

        async def aclose(self) -> None:
            # Verify the backend transport was NOT closed before the active run finished unwinding.
            unwind_events.append((self._index, not self._backend.closed))
            self.unwound = True

    class _ScriptedOwnedBackend(_FakeOwnedBackend):
        def __init__(self, index: int, provider: str, model: str) -> None:
            super().__init__(provider, model)
            self.index = index
            self.mode: str = "error_event"

        def complete(
            self,
            messages: Sequence[Any],
            tool_schemas: Sequence[Any],
            *,
            control: CompletionControl,
        ) -> CompletionRun:
            del messages, tool_schemas, control
            self.calls += 1
            if self.mode == "sync_raise":
                raise httpx.ConnectError("provider unreachable")
            if self.mode == "stream_raise":
                return _FailingRun(  # type: ignore[return-value]
                    self, self.index, exc=httpx.ConnectError("stream disconnect")
                )
            return _FailingRun(  # type: ignore[return-value]
                self,
                self.index,
                event=StreamEvent(
                    type=StreamEventType.ERROR,
                    error=ErrorInfo("auth_error", "token revoked", status_code=401, provider_error=True),
                ),
            )

    def spy_builder(provider: str, model: str | None, **kwargs: Any):
        del kwargs
        backend = _ScriptedOwnedBackend(len(built_backends), provider, model or "claude-sonnet-4-6")
        built_backends.append(backend)
        return backend, backend.model

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=spy_builder,
        relay_transport=wire,
    )
    owner = resident.backend_owner
    try:
        # Repeat failure -> prepare/recovery across all failure surfaces.
        for cycle in range(12):
            res = await owner.prepare_for_turn()
            assert res.ready is True
            assert len(owner._owned_backends) == 1
            assert owner._owned_backends[0] is built_backends[-1]
            # Every previously superseded backend must already be closed without waiting for shutdown.
            for older in built_backends[:-1]:
                assert older.retired is True
                assert older.closed is True
                assert older.close_count == 1
            current = built_backends[-1]
            assert isinstance(current, _ScriptedOwnedBackend)
            assert current.closed is False

            mode = cycle % 4
            if mode == 0:
                # Stream ERROR event: run unwind must observe open backend, then aclose drains it.
                current.mode = "error_event"
                run = owner.complete((), (), control=None)  # type: ignore[arg-type]
                ev = await run.__anext__()
                assert ev.type is StreamEventType.ERROR
                assert current.retired is True
                assert current.closed is False  # preserved until run unwind finishes
                await run.aclose()
                assert unwind_events[-1] == (current.index, True)
                assert current.closed is True
                assert current.close_count == 1
                assert len(owner._owned_backends) == 0
            elif mode == 1:
                # Stream raises exception and caller skips run.aclose(): next prepare must close it.
                current.mode = "stream_raise"
                run = owner.complete((), (), control=None)  # type: ignore[arg-type]
                with pytest.raises(httpx.ConnectError):
                    await run.__anext__()
                assert current.retired is True
                assert current.closed is False
                assert len(owner._owned_backends) == 1
            elif mode == 2:
                # Synchronous failure from backend.complete(): next prepare must close it.
                current.mode = "sync_raise"
                with pytest.raises(httpx.ConnectError):
                    owner.complete((), (), control=None)  # type: ignore[arg-type]
                assert current.retired is True
                assert current.closed is False
                assert len(owner._owned_backends) == 1
            else:
                # Direct record_call_failure(): next prepare must close it.
                reason = owner.record_call_failure(
                    ErrorInfo("transport_error", "offline", provider_error=True)
                )
                assert reason == "provider_offline"
                assert current.retired is True
                assert current.closed is False
                assert len(owner._owned_backends) == 1

        # Also verify a failed prepare_for_turn() closes the previously failed inactive backend.
        last_failed = built_backends[-1]
        assert last_failed.retired is True
        assert last_failed.closed is False

        def lock_timeout(*args: Any, **kwargs: Any):
            raise AccountCredentialLockTimeoutError()

        monkeypatch.setattr(
            "zeta.accounts.session.SessionAccountContext.require_active_available",
            lock_timeout,
        )
        failed_res = await owner.prepare_for_turn()
        assert failed_res.ready is False
        assert failed_res.reason == "provider_credentials_unavailable"
        assert last_failed.closed is True
        assert last_failed.close_count == 1
        assert len(owner._owned_backends) == 0

        # Final recovery installs one healthy backend while keeping ownership bounded at 1.
        monkeypatch.undo()
        recovered = await owner.prepare_for_turn()
        assert recovered.ready is True
        assert len(built_backends) == 13
        assert len(owner._owned_backends) == 1
        assert owner._owned_backends[0] is built_backends[-1]
        assert owner._closing_backends == {}
        assert owner._active_runs == {}
        for older in built_backends[:-1]:
            assert older.retired is True
            assert older.closed is True
            assert older.close_count == 1
        assert built_backends[-1].closed is False
    finally:
        await resident.close("done")
    assert all(b.closed and b.close_count == 1 for b in built_backends)
    assert owner._owned_backends == []
    assert owner._closing_backends == {}
    assert owner._active_runs == {}


@pytest.mark.asyncio
async def test_lazy_ollama_offline_degraded_without_startup_probe(tmp_path: Path) -> None:
    home, _, session_id, project_id, _ = await _create_resident_fixture_async(
        tmp_path, provider="ollama", model="qwen3:4b"
    )
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    calls = 0

    def failing_ollama_builder(provider: str, model: str | None, **kwargs: Any):
        nonlocal calls
        calls += 1
        raise OllamaError("connection refused")

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=failing_ollama_builder,
        relay_transport=wire,
    )
    try:
        assert calls == 0
        res = await resident.backend_owner.prepare_for_turn()
        assert calls == 1
        assert res.ready is False
        assert res.reason == "provider_offline"
        assert resident.health().provider == {"state": "degraded", "reason": "provider_offline"}
        assert resident.health().relay["state"] == "live"
    finally:
        await resident.close("done")


@pytest.mark.asyncio
async def test_shutdown_latch_before_abort_retains_started_and_exact_close_order(
    tmp_path: Path,
) -> None:
    home, _, session_id, project_id, _ = await _create_resident_fixture_async(tmp_path)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    health_timeline: list[tuple[str, str | None, int | None]] = []
    events: list[str] = []

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        relay_transport=wire,
        on_health_change=lambda h: health_timeline.append(
            (h.process["state"], h.inbox["turn"], h.process["exit_code"])
        ),
    )

    # Seed a `started` assignment record in version-3 budget before shutdown.
    assignment_id = "c" * 32
    await resident.budget.admit_assignments([assignment_id])
    await resident.budget.mark_assignments_started([assignment_id])

    # Track an active turn task to verify shutdown latch is set BEFORE abort/cancel.
    latch_observed_on_cancel: list[bool] = []

    async def fake_active_turn() -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            latch_observed_on_cancel.append(resident.shutdown_latched)
            events.append("turn_cancelled")
            raise

    resident._notification_task = asyncio.create_task(fake_active_turn())
    await asyncio.sleep(0)

    # Spy on exact close order and assert execution lease stays held throughout loop.close().
    session_dir_fd = resident.composition.opened.store.directory_fd
    orig_abort = resident.loop.abort
    orig_close_relay = resident.loop._close_relay
    orig_close_children = resident.loop._background_owner.close_children
    orig_close_backends = resident.loop.close_backend_owners
    orig_store_close = resident.composition.opened.store.close
    orig_stage_reply = resident.budget.stage_terminal_reply

    stage_reply_calls = 0

    async def spy_stage_reply(*args: Any, **kwargs: Any):
        nonlocal stage_reply_calls
        stage_reply_calls += 1
        return await orig_stage_reply(*args, **kwargs)

    def spy_abort(*args: Any, **kwargs: Any) -> None:
        assert resident.shutdown_latched is True
        assert resident.admission_closed is True
        assert execution_owner_state(session_dir_fd) == "owned"
        events.append("abort")
        orig_abort(*args, **kwargs)

    async def spy_close_relay() -> None:
        assert execution_owner_state(session_dir_fd) == "owned"
        events.append("close_relay")
        await orig_close_relay()

    async def spy_close_children() -> None:
        assert execution_owner_state(session_dir_fd) == "owned"
        events.append("close_children")
        await orig_close_children()

    async def spy_close_backends(*, stage: str) -> None:
        assert execution_owner_state(session_dir_fd) == "owned"
        events.append("close_backends")
        await orig_close_backends(stage=stage)

    def spy_store_close() -> None:
        events.append("store_close")
        orig_store_close()

    resident.budget.stage_terminal_reply = spy_stage_reply  # type: ignore[method-assign]
    resident.loop.abort = spy_abort  # type: ignore[method-assign]
    resident.loop._close_relay = spy_close_relay  # type: ignore[method-assign]
    resident.loop._background_owner.close_children = spy_close_children  # type: ignore[method-assign]
    resident.loop.close_backend_owners = spy_close_backends  # type: ignore[method-assign]
    resident.composition.opened.store.close = spy_store_close  # type: ignore[method-assign]

    await resident.close("sigterm", exit_code=EXIT_OK)

    assert latch_observed_on_cancel == [True]
    assert stage_reply_calls == 0
    assert "send" not in wire.routes  # no terminal relay send after shutdown latch!
    assert events.index("abort") < events.index("close_relay")
    assert events.index("close_relay") < events.index("close_children")
    assert events.index("close_children") < events.index("close_backends")
    assert events.index("close_backends") < events.index("store_close")

    # Execution lease is now released!
    check_fd = os.open(home / "sessions" / session_id, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert execution_owner_state(check_fd) is None
    finally:
        os.close(check_fd)

    # Terminal health published after lease release.
    assert ("stopping", "stopping", None) in health_timeline
    assert health_timeline[-1] == ("stopped", "idle", EXIT_OK)

    # Retained `started` record remains untouched on disk for next startup reconciliation!
    def _reopen_and_check_epoch() -> tuple[SessionManager, Any]:
        mgr = SessionManager(home, owner_surface="headless")
        return mgr, mgr.open(session_id)

    mgr, reopened = await asyncio.to_thread(_reopen_and_check_epoch)
    try:
        re_budget = SessionTreeBudget(home, session_id, reopened.store.execution_lease.epoch)
        rows = await re_budget.resident_reconciliation()
        assert len(rows) == 1
        assert rows[0].assignment_id == assignment_id
        assert rows[0].state == "started"
    finally:
        def _close_reopened() -> None:
            reopened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

        await asyncio.to_thread(_close_reopened)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_shutdown_kills_owned_background_shell_group(tmp_path: Path) -> None:
    home, repo, session_id, project_id, _ = await _create_resident_fixture_async(tmp_path)
    resident = await ResidentSession.open(home, session_id, project_id)
    try:
        _task_id, pid = await resident.loop.tool_registry.background_tasks.start(
            "sleep 60", cwd=str(repo)
        )
        os.kill(pid, 0)  # alive before shutdown
        await asyncio.wait_for(resident.close("sigterm", exit_code=EXIT_OK), timeout=5.0)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        await resident.close("test_cleanup")


@pytest.mark.platform
@pytest.mark.parametrize(
    ("sig", "expected_code"),
    [(signal.SIGTERM, EXIT_OK), (signal.SIGINT, EXIT_SIGINT)],
)
def test_subprocess_sigterm_sigint_ownership_and_clean_release(
    tmp_path: Path, sig: signal.Signals, expected_code: int
) -> None:
    home, _, session_id, project_id, _ = _create_resident_fixture(tmp_path)
    env = {
        **os.environ,
        "ZETA_HOME": str(home),
        "ZETA_TEST_LIVE_HOME": "1",
    }
    zeta_bin = str(Path(sys.executable).with_name("zeta"))
    proc = subprocess.Popen(
        [
            zeta_bin,
            "resident",
            "run",
            "--session",
            session_id,
            "--project",
            project_id,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    session_dir = home / "sessions" / session_id
    try:
        # Wait until the child acquires the kernel execution lease.
        deadline = time.monotonic() + 10.0
        owned = False
        while time.monotonic() < deadline:
            assert proc.poll() is None, f"child exited early: {proc.stderr.read() if proc.stderr else ''}"
            fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                if execution_owner_state(fd) == "external":
                    owned = True
                    break
            finally:
                os.close(fd)
            time.sleep(0.05)
        assert owned, "resident process did not acquire session execution lease"

        # A second resident invocation while owned must exit 68 cleanly with empty stdout.
        dup = subprocess.run(
            [
                zeta_bin,
                "resident",
                "run",
                "--session",
                session_id,
                "--project",
                project_id,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
            check=False,
        )
        assert dup.returncode == EXIT_SESSION_OWNED
        assert dup.stdout == ""

        # Deliver signal and assert bounded clean exit and zero stdout.
        proc.send_signal(sig)
        stdout, _stderr = proc.communicate(timeout=10)
        assert proc.returncode == expected_code
        assert stdout == ""

        # Execution lease must be released after exit.
        fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            assert execution_owner_state(fd) is None
        finally:
            os.close(fd)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


@pytest.mark.platform
def test_subprocess_epoch_gate_and_advance_instruction(tmp_path: Path) -> None:
    # Build fixture in a short helper subprocess so pytest's autouse test_home_leases
    # does not hold a writer lease on `home` when testing `zeta storage-format advance`.
    setup_code = (
        "import json, sys; from pathlib import Path; "
        "from tests.test_resident_lifecycle import _create_resident_fixture; "
        "from zeta.storage_format import WRITER_EPOCH; "
        "home, _, sid, pid, _ = _create_resident_fixture("
        "Path(sys.argv[1]), with_v3_budget=False, epoch=WRITER_EPOCH - 1); "
        "print(json.dumps([str(home), sid, pid]))"
    )
    setup_env = {**os.environ, "ZETA_HOME": str(tmp_path / "home"), "ZETA_TEST_LIVE_HOME": "1"}
    setup = subprocess.run(
        [sys.executable, "-c", setup_code, str(tmp_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=setup_env,
        timeout=15,
        check=True,
    )
    home_str, session_id, project_id = json.loads(setup.stdout)
    home = Path(home_str)
    env = {
        **os.environ,
        "ZETA_HOME": str(home),
        "ZETA_TEST_LIVE_HOME": "1",
    }
    zeta_bin = str(Path(sys.executable).with_name("zeta"))
    res = subprocess.run(
        [zeta_bin, "resident", "run", "--session", session_id, "--project", project_id],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )
    assert res.returncode == EXIT_STORAGE_EPOCH
    assert res.stdout == ""
    assert (
        f"zeta storage-format advance --expected-epoch {WRITER_EPOCH - 1} "
        f"--target-epoch {WRITER_EPOCH}"
    ) in res.stderr

    # Explicit advance in another process succeeds once idle, then budget missing exits 67.
    adv = subprocess.run(
        [
            zeta_bin,
            "storage-format",
            "advance",
            "--expected-epoch",
            str(WRITER_EPOCH - 1),
            "--target-epoch",
            str(WRITER_EPOCH),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )
    assert adv.returncode == 0
    res2 = subprocess.run(
        [zeta_bin, "resident", "run", "--session", session_id, "--project", project_id],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )
    assert res2.returncode == EXIT_POLICY_INVALID
    assert res2.stdout == ""
