"""Tests for ZETA-560 slice 2: foreground resident lifecycle, validation, lazy credentials, and shutdown."""

from __future__ import annotations

import asyncio
import json
import os
import selectors
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts import (
    AccountCredentialLockTimeoutError,
    AccountId,
)
from zeta.cli.main import build_parser, main
from zeta.core.session import SessionManager
from zeta.core.session_execution import execution_owner_state
from zeta.core.session_tree_budget import (
    NO_CEILING,
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetError,
    BudgetWindowPolicy,
    SessionTreeBudget,
    resident_limits,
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
from zeta.storage_format import (
    FEATURE_EPOCHS,
    WRITER_EPOCH,
    StorageFeature,
    open_writer,
)

_BELOW_RESIDENT_EPOCH = FEATURE_EPOCHS[StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1] - 1

_FAKE_RELAY_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


class _RelayWire(httpx.MockTransport):
    def __init__(self) -> None:
        self.fake = FakeRelay(lambda: (datetime.now(UTC) - _FAKE_RELAY_EPOCH).total_seconds())
        self.faults: dict[str, list[Any]] = {}
        self.routes: list[str] = []
        self.acked = asyncio.Event()
        super().__init__(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        self.routes.append(route)
        if self.faults.get(route):
            return await self.faults[route].pop(0)(request)
        response = await self.fake.handle(request)
        if route == "ack":
            self.acked.set()
        return response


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
    no_ceiling: bool = False,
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
                    resident_limits(token_ceiling=not no_ceiling),
                    window_policy=RESIDENT_WINDOW_POLICY,
                    assignment_limit=NO_CEILING if no_ceiling else RESIDENT_ASSIGNMENT_LIMIT,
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

    parsed_health = parser.parse_args(["resident", "health", "--session", "a" * 32])
    assert parsed_health.command == "resident"
    assert parsed_health.resident_action == "health"
    assert parsed_health.session == "a" * 32

    for bad_argv in (
        ["resident"],
        ["resident", "run"],
        ["resident", "run", "--session", "a" * 32],
        ["resident", "run", "--project", "p_" + "b" * 32],
        ["resident", "health"],
        ["resident", "unknown"],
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

    # 69: home writer epoch below the resident epoch (with explicit advance command)
    home6, _, sid6, pid6, _ = await _create_resident_fixture_async(
        tmp_path / "case6", with_v3_budget=False, epoch=_BELOW_RESIDENT_EPOCH
    )
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home6, sid6, pid6)
    assert exc.value.exit_code == EXIT_STORAGE_EPOCH
    assert f"zeta storage-format advance --expected-epoch {_BELOW_RESIDENT_EPOCH} --target-epoch {WRITER_EPOCH}" in str(exc.value)
    # Home manifest was not mutated.
    assert json.loads((home6 / "storage-format.json").read_text(encoding="utf-8"))["writer_epoch"] == _BELOW_RESIDENT_EPOCH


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

        # Deliver an incoming relay message from an unauthorized sender while idle:
        # imported durably as `new` (information), zero inbox notifications produced,
        # and zero provider/model calls run.
        sender_cred = await exchange_enrollment(
            ORIGIN, "other", wire.fake.issue_token(), transport=wire
        )
        sender_client = RelayClient(sender_cred, transport=wire)
        try:
            sender_join = await sender_client.join(
                "p_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "e" * 32, "rogue"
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

        await await_or_fail(wire.acked.wait(), what="resident relay message ack")
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="resident idle after untrusted relay")
        listed = await asyncio.to_thread(_list_inbox)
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
        await await_or_fail(r3.close("sigterm"), what="close degraded resident")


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
        with pytest.raises(ResidentProviderUnavailableError):
            resident.backend_owner.complete((), (), control=None)  # type: ignore[arg-type]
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


class _LifetimeBackend(_FakeOwnedBackend):
    mode = "success"
    close_error: Exception | None = None

    def __init__(self, provider: str, model: str) -> None:
        super().__init__(provider, model)
        self.pending = 0
        self.entered = asyncio.Event()
        self.iterate = asyncio.Event()
        self.unwinding = asyncio.Event()
        self.unwind = asyncio.Event()
        self.unwind.set()
        self.closing = asyncio.Event()
        self.finish_close = asyncio.Event()
        self.finish_close.set()

    def complete(self, messages, tool_schemas, *, control):
        mode = self.mode
        assert not self.retired
        if mode == "sync-raise":
            raise httpx.ConnectError("provider unreachable")

        async def run():
            self.pending += 1
            try:
                assert not self.retired and not self.closed
                self.entered.set()
                if mode == "block":
                    await await_or_fail(self.iterate.wait(), what="resume backend iteration")
                if mode == "stream-raise":
                    raise httpx.ConnectError("stream disconnect")
                if mode == "error-event":
                    yield StreamEvent(type=StreamEventType.ERROR, error=ErrorInfo("transport_error", "offline"))
                else:
                    yield StreamEvent(type=StreamEventType.MESSAGE_UPDATE, delta="ok")
            finally:
                self.unwinding.set()
                await await_or_fail(self.unwind.wait(), what="finish run unwind")
                assert not self.retired and not self.closed
                self.pending -= 1

        return run()

    async def aclose(self, *, report_failure=None) -> CloseOutcome:
        self.closing.set()
        assert self.pending == 0
        await await_or_fail(self.finish_close.wait(), what="finish backend close")
        outcome = await super().aclose(report_failure=report_failure)
        if self.close_error is not None:
            raise self.close_error
        return outcome


@pytest.fixture
async def backend_lifetime(tmp_path: Path):
    home, _, session_id, project_id, _ = await _create_resident_fixture_async(
        tmp_path, provider="ollama", model="qwen3:4b"
    )
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    backends: list[_LifetimeBackend] = []
    build_hook = []

    def build(provider: str, model: str | None, **kwargs: Any):
        for hook in build_hook:
            hook()
        backend = _LifetimeBackend(provider, model or "qwen3:4b")
        backends.append(backend)
        return backend, backend.model

    resident = await ResidentSession.open(
        home, session_id, project_id, backend_builder=build, relay_transport=wire
    )
    try:
        yield resident.backend_owner, backends, build_hook
    finally:
        await await_or_fail(resident.close("done"), what="close resident")


@pytest.mark.parametrize("mode", ["success", "sync-raise", "stream-raise", "error-event", "resolution-failure"])
async def test_backend_lifetime_sequential(backend_lifetime, mode: str) -> None:
    owner, backends, build_hook = backend_lifetime
    for _ in range(3):
        assert (await owner.prepare_for_turn()).ready
        current = backends[-1]
        assert owner.connection_setup_count == 1
        current.mode = mode
        if mode == "sync-raise":
            with pytest.raises(httpx.ConnectError):
                owner.complete((), (), control=None)
        elif mode == "resolution-failure":
            def unavailable() -> None:
                raise ConnectionError("provider offline")

            build_hook.append(unavailable)
            try:
                assert (await owner.prepare_for_turn()).reason == "provider_offline"
            finally:
                build_hook.clear()
        else:
            run = owner.complete((), (), control=None)
            if mode == "stream-raise":
                with pytest.raises(httpx.ConnectError):
                    await anext(run)
                # Terminal exception releases ownership without a caller aclose().
                assert current.close_count == 1
            else:
                try:
                    event = await anext(run)
                    assert not current.closed
                    if mode == "success":
                        assert event.delta == "ok"
                        with pytest.raises(StopAsyncIteration):
                            await anext(run)
                    else:
                        assert event.type is StreamEventType.ERROR
                finally:
                    await run.aclose()
                    await run.aclose()
        assert (await owner.prepare_for_turn()).ready
        assert current.close_count == 1
        assert owner.connection_setup_count == 1
    await owner.aclose()
    assert owner.connection_setup_count == 0
    assert all(b.close_count == 1 for b in backends)


@pytest.mark.parametrize("failure", ["stream-raise", "error-event"])
async def test_backend_recovery_does_not_close_an_overlapping_run(backend_lifetime, failure: str) -> None:
    owner, backends, _ = backend_lifetime
    assert (await owner.prepare_for_turn()).ready
    original = backends[-1]
    other = owner.complete((), (), control=None)
    original.mode = failure
    first = owner.complete((), (), control=None)
    try:
        assert (await anext(other)).delta == "ok"
        if failure == "stream-raise":
            with pytest.raises(httpx.ConnectError):
                await anext(first)
        else:
            assert (await anext(first)).type is StreamEventType.ERROR
        with pytest.raises(ResidentProviderUnavailableError):
            owner.complete((), (), control=None)
        for _ in range(3):
            assert (await owner.prepare_for_turn()).ready
            assert original.close_count == 0, "recovery closed a transport still owned by another run"
            assert not original.retired
            assert owner.connection_setup_count == 2
        await first.aclose()
        assert original.close_count == 0
        with pytest.raises(StopAsyncIteration):
            await anext(other)
        assert original.close_count == 1
        assert owner.connection_setup_count == 1
    finally:
        await first.aclose()
        await other.aclose()
    await owner.aclose()
    assert all(b.close_count == 1 for b in backends)


@pytest.mark.parametrize("seam", ["iteration", "run-close", "transport-close"])
async def test_backend_lifetime_cancellation(backend_lifetime, seam: str) -> None:
    owner, backends, _ = backend_lifetime
    assert (await owner.prepare_for_turn()).ready
    current = backends[-1]
    current.unwind.clear()
    current.finish_close.clear()
    current.mode = "block" if seam == "iteration" else "success"
    run = owner.complete((), (), control=None)
    waiter = None
    try:
        if seam == "iteration":
            waiter = asyncio.create_task(anext(run))
            await await_or_fail(current.entered.wait(), what="start iteration")
            waiter.cancel()
            await await_or_fail(current.unwinding.wait(), what="enter cancelled iteration unwind")
        else:
            assert (await anext(run)).delta == "ok"
            waiter = asyncio.create_task(run.aclose())
            await await_or_fail(current.unwinding.wait(), what="enter run close")
        owner.retire()
        assert (await owner.prepare_for_turn()).ready is False
        assert not current.retired and not current.closing.is_set()
        if seam == "transport-close":
            current.unwind.set()
            await await_or_fail(current.closing.wait(), what="enter transport close")
        if seam == "iteration":
            current.unwind.set()
            await await_or_fail(current.closing.wait(), what="retire after cancelled iteration unwinds")
        else:
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(waiter, what="observe cancelled run waiter")
        assert current.close_count == 0
        assert owner.connection_setup_count == 1
    finally:
        current.iterate.set()
        current.unwind.set()
        current.finish_close.set()
        if waiter is not None:
            await await_or_fail(asyncio.gather(waiter, return_exceptions=True), what="drain run waiter")
        await await_or_fail(run.aclose(), what="join run unwind")
    assert current.close_count == 1
    assert owner.connection_setup_count == 0


@pytest.mark.parametrize("close_fails", [False, True])
async def test_backend_owner_close_joins_live_run_and_duplicate_waiters(backend_lifetime, close_fails: bool) -> None:
    owner, backends, _ = backend_lifetime
    assert (await owner.prepare_for_turn()).ready
    current = backends[-1]
    current.close_error = RuntimeError("close failed") if close_fails else None
    run = owner.complete((), (), control=None)
    first = duplicate = None
    try:
        assert (await anext(run)).delta == "ok"
        first = asyncio.create_task(owner.aclose())
        # Join the resolve lock via the public API after the close waiter is scheduled.
        assert not (await await_or_fail(asyncio.create_task(owner.prepare_for_turn()), what="reject recovery")).ready
        duplicate = asyncio.create_task(owner.aclose())
        assert not first.done()
        assert not current.closing.is_set()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(first, what="cancel first close waiter")
        await await_or_fail(run.aclose(), what="unwind the owner's final run")
        outcome = await await_or_fail(duplicate, what="join owner close")
        assert [failure.error for failure in outcome.failures] == (
            [current.close_error] if close_fails else []
        )
        assert (await owner.aclose()).failures == ()
        assert current.close_count == 1
        assert owner.connection_setup_count == 0
    finally:
        await await_or_fail(run.aclose(), what="close run")
        if first is not None:
            await await_or_fail(asyncio.gather(first, return_exceptions=True), what="drain first close")
        if duplicate is not None:
            await await_or_fail(duplicate, what="drain duplicate close")


@pytest.mark.parametrize("interruption", ["cancel-prepare", "owner-close"])
async def test_backend_close_claims_late_worker_result(backend_lifetime, interruption: str) -> None:
    owner, backends, build_hook = backend_lifetime
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def hold_build() -> None:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=hang_guard()), "release off-loop build"

    build_hook.append(hold_build)
    preparing = asyncio.create_task(owner.prepare_for_turn())
    closing = None
    close_started = asyncio.Event()

    async def close_owner():
        close_started.set()
        return await owner.aclose()

    try:
        await await_or_fail(entered.wait(), what="enter off-loop build")
        if interruption == "cancel-prepare":
            preparing.cancel()
        else:
            closing = asyncio.create_task(close_owner())
            await await_or_fail(close_started.wait(), what="start owner close")
            assert not closing.done()
        release.set()
        if interruption == "cancel-prepare":
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(preparing, what="cancel prepare after build")
        else:
            assert not (await await_or_fail(preparing, what="discard late backend")).ready
            await await_or_fail(closing, what="close late backend")
    finally:
        release.set()
        await await_or_fail(asyncio.gather(preparing, return_exceptions=True), what="drain prepare")
        await await_or_fail(owner.aclose(), what="drain owner")
        if closing is not None:
            await await_or_fail(closing, what="drain original close")
    assert len(backends) == 1 and backends[0].close_count == 1
    assert owner.connection_setup_count == 0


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
        await await_or_fail(
            resident.close("sigterm", exit_code=EXIT_OK),
            what="close resident and kill owned background shell",
        )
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
    hook_dir = tmp_path / "ready_hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import asyncio, os\n"
        "_ready_fd_str = os.environ.get('ZETA_TEST_READY_FD')\n"
        "if _ready_fd_str is not None:\n"
        "    _ready_fd = int(_ready_fd_str)\n"
        "    from zeta.resident.runtime import ResidentSession\n"
        "    _orig_open = ResidentSession.open.__func__\n"
        "    async def _signaling_open(cls, *args, **kwargs):\n"
        "        session = await _orig_open(cls, *args, **kwargs)\n"
        "        os.environ.pop('ZETA_TEST_READY_FD', None)\n"
        "        def _notify() -> None:\n"
        "            os.write(_ready_fd, b'ready\\n')\n"
        "            os.close(_ready_fd)\n"
        "        asyncio.get_running_loop().call_soon(_notify)\n"
        "        return session\n"
        "    ResidentSession.open = classmethod(_signaling_open)\n",
        encoding="utf-8",
    )
    existing_pythonpath = os.environ.get("PYTHONPATH")
    proc_pythonpath = (
        f"{hook_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(hook_dir)
    )
    ready_r, ready_w = os.pipe()
    try:
        proc_env = {
            **env,
            "PYTHONPATH": proc_pythonpath,
            "ZETA_TEST_READY_FD": str(ready_w),
        }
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
            env=proc_env,
            pass_fds=(ready_w,),
        )
    except BaseException:
        os.close(ready_r)
        raise
    finally:
        os.close(ready_w)
    session_dir = home / "sessions" / session_id
    try:
        # Wait until the child acquires the kernel execution lease and installs signal handlers.
        with os.fdopen(ready_r, "rb") as ready_stream:
            with selectors.DefaultSelector() as selector:
                selector.register(ready_stream, selectors.EVENT_READ)
                ready_events = selector.select(timeout=hang_guard(10))
            assert ready_events, "resident process did not signal readiness"
            ready_line = ready_stream.readline()
        assert proc.poll() is None, f"child exited early: {proc.stderr.read() if proc.stderr else ''}"
        assert ready_line == b"ready\n", f"unexpected readiness signal: {ready_line!r}"
        fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            assert execution_owner_state(fd) == "external"
        finally:
            os.close(fd)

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
            timeout=hang_guard(10),
            check=False,
        )
        assert dup.returncode == EXIT_SESSION_OWNED
        assert dup.stdout == ""

        # Deliver signal and assert bounded clean exit and zero stdout.
        proc.send_signal(sig)
        stdout, _stderr = proc.communicate(timeout=hang_guard(10))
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
            proc.wait(timeout=hang_guard(10))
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
        "from tests.test_resident_lifecycle import _BELOW_RESIDENT_EPOCH, _create_resident_fixture; "
        "home, _, sid, pid, _ = _create_resident_fixture("
        "Path(sys.argv[1]), with_v3_budget=False, epoch=_BELOW_RESIDENT_EPOCH); "
        "print(json.dumps([str(home), sid, pid]))"
    )
    setup_env = {**os.environ, "ZETA_HOME": str(tmp_path / "home"), "ZETA_TEST_LIVE_HOME": "1"}
    setup = subprocess.run(
        [sys.executable, "-c", setup_code, str(tmp_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=setup_env,
        timeout=hang_guard(15),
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
        timeout=hang_guard(10),
        check=False,
    )
    assert res.returncode == EXIT_STORAGE_EPOCH
    assert res.stdout == ""
    assert (
        f"zeta storage-format advance --expected-epoch {_BELOW_RESIDENT_EPOCH} "
        f"--target-epoch {WRITER_EPOCH}"
    ) in res.stderr

    # Explicit advance in another process succeeds once idle, then budget missing exits 67.
    adv = subprocess.run(
        [
            zeta_bin,
            "storage-format",
            "advance",
            "--expected-epoch",
            str(_BELOW_RESIDENT_EPOCH),
            "--target-epoch",
            str(WRITER_EPOCH),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=hang_guard(10),
        check=False,
    )
    assert adv.returncode == 0
    res2 = subprocess.run(
        [zeta_bin, "resident", "run", "--session", session_id, "--project", project_id],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=hang_guard(10),
        check=False,
    )
    assert res2.returncode == EXIT_POLICY_INVALID
    assert res2.stdout == ""


async def test_resident_run_starts_on_a_root_with_no_ceiling_by_choice(tmp_path: Path) -> None:
    from zeta.resident.health import format_resident_health

    home, _, session_id, project_id, _ = await _create_resident_fixture_async(tmp_path, no_ceiling=True)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    resident = await ResidentSession.open(
        home, session_id, project_id,
        backend_builder=lambda provider, model, **_: (_FakeOwnedBackend(provider, model or "m"), model or "m"),
        relay_transport=wire,
    )
    try:
        health = resident.health()
        assert health.process["state"] == "ready"
        assert health.assignments["limit"] == NO_CEILING
        assert health.tokens["limit"] == NO_CEILING
        assert health.tokens["state"] == "active"
        rendered = format_resident_health(health)
        assert "no ceiling" in rendered and str(NO_CEILING) not in rendered
    finally:
        await resident.close()

    # A root with no resident ledger still fails closed, and the message names the fixing command.
    home2, _, sid2, pid2, _ = await _create_resident_fixture_async(tmp_path / "missing", with_v3_budget=False)
    with pytest.raises(ResidentStartupError) as exc:
        await ResidentSession.open(home2, sid2, pid2)
    assert exc.value.exit_code == EXIT_POLICY_INVALID
    assert "/resident-budget enable" in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth", "account_name", "store_key", "expected_ready"),
    [
        ("key", "test", True, True),
        ("none", None, False, True),
        ("key", None, False, False),
    ],
    ids=["key-stored", "keyless", "key-missing"],
)
async def test_resident_backend_owner_resolves_openai_profiles(
    tmp_path: Path, auth: str, account_name: str | None, store_key: bool, expected_ready: bool
) -> None:
    import secrets

    from zeta.accounts import AccountError, AccountStore
    from zeta.accounts.home import AccountHomes
    from zeta.accounts.static import StaticCredentials
    from zeta.core.session import account_home
    from zeta.providers.factory import build_backend as build_network_backend
    from zeta.providers.openai_compat import OpenAICompatBackend
    from zeta.resident import ResidentBackendOwner

    home = tmp_path / "home"

    def setup() -> tuple[SessionManager, Any]:
        home.mkdir(mode=0o700)
        with open_writer(home):
            pass
        if auth == "key":
            account_line = f'account = "{account_name}"\n' if account_name is not None else ""
            (home / "settings.toml").write_text(
                '[openai.endpoints.fixture]\n'
                'base_url = "https://openrouter.ai/api/v1"\n'
                'catalog = "openrouter"\n'
                f"{account_line}",
                encoding="utf-8",
            )
            if store_key:
                assert account_name is not None
                StaticCredentials(
                    AccountStore(account_home(home)), AccountId("openai", account_name)
                ).save(secrets.token_hex(16))
        else:
            (home / "settings.toml").write_text(
                '[openai.endpoints.fixture]\n'
                'base_url = "http://127.0.0.1:9/v1"\n'
                'catalog = "generic"\n'
                'auth = "none"\n',
                encoding="utf-8",
            )
        mgr = SessionManager(home, owner_surface="headless")
        return mgr, mgr.create(provider="openai", model="openai:fixture/model", cwd=tmp_path)

    manager, opened = await asyncio.to_thread(setup)
    account_homes = AccountHomes()
    built: list[Any] = []
    seen_kwargs: list[dict[str, Any]] = []

    def spy_builder(provider: str, model: str | None, **kwargs: Any):
        seen_kwargs.append(dict(kwargs))
        backend, selected_model = build_network_backend(provider, model, **kwargs)
        built.append(backend)
        return backend, selected_model

    owner = ResidentBackendOwner(
        home=home,
        manager=manager,
        metadata=opened.metadata,
        provider="openai",
        model="openai:fixture/model",
        stall_seconds=30.0,
        stall_retries=1,
        token_budget=None,
        account_homes=account_homes,
        backend_builder=spy_builder,
    )
    try:
        resolution = await owner.prepare_for_turn()
        assert resolution.ready is expected_ready
        if expected_ready:
            assert resolution.provider_state == "ready"
            assert resolution.reason is None
            assert owner.provider_health() == {"state": "ready", "reason": None}
            assert len(built) == 1
            assert isinstance(built[0], OpenAICompatBackend)
            assert seen_kwargs[0]["require_credentials"] is True
            if auth == "key":
                expected_account = AccountId("openai", account_name or "default")
                assert seen_kwargs[0].get("account") == expected_account
                assert built[0].token_store is not None
                assert built[0].token_store.account == expected_account
                assert owner.active_account_context is not None
                assert owner.active_account_context.selected_accounts() == {
                    "openai": expected_account
                }
            else:
                assert "account" not in seen_kwargs[0]
                assert built[0].token_store is None
        else:
            assert resolution.provider_state == "degraded"
            assert resolution.reason == "provider_credentials_unavailable"
            assert owner.provider_health() == {
                "state": "degraded",
                "reason": "provider_credentials_unavailable",
            }
            assert built == []
            with pytest.raises(AccountError, match="account openai:default is unavailable"):
                await asyncio.to_thread(
                    build_network_backend,
                    "openai",
                    "openai:fixture/model",
                    home=home,
                    require_credentials=True,
                )
    finally:
        await owner.aclose()
        await account_homes.close()
        opened.store.close()
        manager._storage_lease.close()
        if manager.project_registry is not None:
            manager.project_registry._storage_lease.close()


@pytest.mark.asyncio
async def test_resident_inbox_failed_wake_does_not_spin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.support.branch_reads import resident_entries
    from zeta.protocol.types import Message, MessageRole, TextContent
    from zeta.providers.completion import owned_completion

    sender_project = "p_" + "a" * 32
    sender_address = f"ctrl/{sender_project}/lead"
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path, senders=(sender_address,),
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    aid1 = "1" * 32
    aid2 = "2" * 32
    backend_calls = 0

    class _ResidentScriptedBackend(_FakeOwnedBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Any],
            tool_schemas: Sequence[Any],
            *,
            control: CompletionControl,
        ):
            nonlocal backend_calls
            del messages, tool_schemas
            backend_calls += 1
            lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
            usage = {"input_tokens": 5, "output_tokens": 5}
            try:
                yield StreamEvent(type=StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("handled")]),
                    data={"usage": usage, "stop_reason": "end_turn"},
                )
            finally:
                await lease.settle(usage)

    def publish_relay(message_id: str, created_at: str) -> None:
        registry = ProjectRegistry(home / "projects")
        try:
            inbox = ProjectInbox(registry, sessions_root=home / "sessions")
            imported = inbox.publish_relay_information(
                {
                    "id": message_id,
                    "from": sender_address,
                    "from_session_id": "d" * 32,
                    "to": relay_address,
                    "to_session_id": session_id,
                    "kind": "change_request",
                    "title": f"task {message_id[:6]}",
                    "body": "work item",
                    "created_at": created_at,
                    "expires_at": "2027-07-02T12:00:00Z",
                    "in_reply_to": None,
                },
                recipient_project=project_id,
                recipient_session=session_id,
            )
            assert imported == "imported"
        finally:
            registry._storage_lease.close()

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=lambda provider, model, **kwargs: (
            _ResidentScriptedBackend(provider, model or "claude-sonnet-4-6"),
            model or "claude-sonnet-4-6",
        ),
        relay_transport=wire,
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial resident idle")
        def wake_start_count() -> int:
            return sum(
                entry.type == "warning" and entry.data.get("kind") == "wake_start"
                for entry in resident_entries(resident.loop.store)
            )

        block_first = True
        original_barrier = resident._execution._admit_dispatch_barrier

        async def faulty_barrier(prepared: Any, flow: Any, barrier_state: Any) -> bool:
            if block_first:
                raise asyncio.CancelledError
            return await original_barrier(prepared, flow, barrier_state)

        # test-contract: seam cancel the wake before the assignment is started.
        monkeypatch.setattr(resident._execution, "_admit_dispatch_barrier", faulty_barrier)

        await asyncio.to_thread(publish_relay, aid1, "2027-07-01T12:00:01Z")
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="first failed wake settled")
        assert wake_start_count() >= 1, "the failed resident wake actually started"
        assert backend_calls == 0

        for _ in range(2):
            resident.wake_inbox()
            await await_or_fail(resident.wait_until_idle(), what="unchanged wake settled")
        assert wake_start_count() == 1, (
            f"unchanged nonprogressing resident inbox delivery spun ({wake_start_count()} wakes)"
        )
        assert backend_calls == 0

        # Genuine new trusted assignment still wakes and completes without waiting on aid1.
        block_first = False
        await asyncio.to_thread(publish_relay, aid2, "2027-07-01T12:00:02Z")
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="new assignment completed")
        assert aid2 in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert backend_calls >= 1
    finally:
        await resident.close("test_done")
