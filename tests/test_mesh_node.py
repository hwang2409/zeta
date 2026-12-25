"""Node steps of `zeta mesh join` (slice-7B PR 4): preflight, node session, canary, supervisor.

The fake relay carries the canary; a fake runner stands in for launchctl, so no real
supervisor, provider login or TCC prompt is touched.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail
from tests.test_authority_policy import b64, make_trust, public
from tests.test_autonomy_source import write_source
from tests.test_mesh_issuance import ThrowawaySEAdapter
from tests.test_mesh_join import STATUS_GRANT_SOURCE, _fast_sleep
from tests.test_mesh_supervisor import FakeRunner
from zeta.authority import AuthorityPolicy, run_invite, run_join, setup_root
from zeta.authority.join import JoinResult
from zeta.cli import mesh as mesh_cli
from zeta.core.session import SessionManager
from zeta.mesh_status import node as node_module
from zeta.mesh_status.node import NodeRefused, NodeSetupRequired, run_node
from zeta.mesh_status.receiver import EVENT_CHANGED, subscribe
from zeta.mesh_status.runtime import StatusOwner
from zeta.mesh_status.supervisor import Supervisor
from zeta.project_registry import ProjectRegistry
from zeta.relay.client import RelayClient, exchange_enrollment
from zeta.relay.credential import save_credential
from zeta.storage_format import advance

RECIPIENT = "front/zeta/door"
OLLAMA = 'provider = "ollama"\nmodel = "qwen3:4b"\n'
_RELAY_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def _relay() -> FakeRelay:
    # Real time: the resident's relay bridge renews joins against the wall clock.
    return FakeRelay(lambda: (datetime.now(UTC) - _RELAY_EPOCH).total_seconds())


def _home(path: Path):
    advance(path, expected_epoch=0, target_epoch=35)
    clock = make_trust(path.parent / f"{path.name}-clock", epoch=35).clock
    clock.now = datetime.now(UTC)  # the in-process resident signs on the real clock
    return clock


def _settings(home: Path, text: str) -> None:
    path = home / "settings.toml"
    path.write_text(text)
    path.chmod(0o600)


def _register(home: Path, root: Path, name: str = "demo") -> str:
    root.mkdir(parents=True)
    registry = ProjectRegistry(home / "projects")
    try:
        return registry.create_project(name, "local", str(root)).project_id
    finally:
        registry._storage_lease.close()


def _prepare(tmp_path: Path):
    authority = tmp_path / "authority"
    clock = _home(authority)
    write_source(authority, STATUS_GRANT_SOURCE.encode())
    recovery = tmp_path / "recovery.pub"
    recovery.write_text(b64(public(Ed25519PrivateKey.generate())))
    auth_policy = AuthorityPolicy(authority, clock=clock)
    adapter = ThrowawaySEAdapter()
    setup_root(auth_policy, recovery, adapter_factory=lambda: adapter)
    device = tmp_path / "device"
    dev_policy = AuthorityPolicy(device, clock=_home(device))
    _settings(device, OLLAMA)
    project = _register(device, tmp_path / "repo")
    return auth_policy, adapter, dev_policy, device, project


async def _joined(tmp_path: Path, relay: FakeRelay) -> tuple[Path, JoinResult]:
    auth_policy, adapter, dev_policy, device, project = await asyncio.to_thread(_prepare, tmp_path)
    save_credential(auth_policy.home, await exchange_enrollment(ORIGIN, "laptop", relay.issue_token(),
                                                                transport=relay.transport))
    invite: list[str] = []
    ready = asyncio.Event()
    codes: list[str] = []

    async def confirm(prompt: str) -> bool:
        return codes[0] in prompt

    async def device_join() -> JoinResult:
        await await_or_fail(ready.wait(), what="invite emitted")
        return await run_join(dev_policy, invite=invite[0], emit_pairing_code=codes.append,
                              transport=relay.transport, retry_delays=(0.005,), sleep=_fast_sleep)

    _, joined = await await_or_fail(asyncio.gather(
        run_invite(auth_policy, device_id="mini", project_id=project, status_recipient=RECIPIENT,
                   relay_token=relay.issue_token(), emit_invite=lambda text: (invite.append(text), ready.set()),
                   confirm=confirm, adapter_factory=lambda: adapter, transport=relay.transport,
                   retry_delays=(0.005,), sleep=_fast_sleep),
        device_join(),
    ), what="device join")
    return device, joined


async def _join_recipient(relay: FakeRelay) -> RelayClient:
    client = RelayClient(await exchange_enrollment(ORIGIN, "front", relay.issue_token(), transport=relay.transport),
                         transport=relay.transport)
    await client.join("zeta", "f" * 32, "door")
    return client


def _executable(tmp_path: Path, name: str = "bin") -> Path:
    path = tmp_path / name / "zeta"
    path.parent.mkdir()
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def _sessions(home: Path) -> list[str]:
    root = home / "sessions"
    return sorted(p.name for p in root.iterdir() if not p.name.startswith(".")) if root.exists() else []


async def _node(home, joined, relay, supervisor, exe, *, canary_seconds=30.0):
    lines: list[str] = []
    code = await await_or_fail(run_node(
        home, joined, emit=lines.append, supervisor=supervisor, executable=exe,
        relay_transport=relay.transport, canary_seconds=canary_seconds, health_seconds=0,
    ), timeout=120, what="node steps")
    return code, lines


@pytest.mark.platform
@pytest.mark.asyncio
async def test_each_preflight_reason_stops_before_any_side_effect(tmp_path: Path) -> None:
    relay = _relay()
    home, joined = await _joined(tmp_path, relay)
    exe = _executable(tmp_path)
    documents = await asyncio.to_thread(_register, home, tmp_path / "user" / "Documents" / "repo", "docs")
    unregistered = "p_" + "b" * 32

    cases = [
        ("project_registration", replace(joined, project_id=unregistered), FakeRunner(), exe, OLLAMA),
        ("tcc", replace(joined, project_id=documents), FakeRunner(), exe, OLLAMA),
        ("provider_login", joined, FakeRunner(), exe, 'provider = "claude"\nmodel = "claude-sonnet-4-6"\n'),
        ("launcher_config", joined, FakeRunner(), tmp_path / "missing" / "zeta", OLLAMA),
        ("supervisor_permission", joined, FakeRunner(failing=("print",)), exe, OLLAMA),
    ]
    actions = {}
    for reason, target, runner, executable, settings in cases:
        await asyncio.to_thread(_settings, home, settings)
        supervisor = Supervisor(system="darwin", user_home=tmp_path / "user", run=runner)
        with pytest.raises(NodeSetupRequired) as caught:
            await _node(home, target, relay, supervisor, executable)
        assert caught.value.reason == reason
        actions[reason] = caught.value.action
        assert _sessions(home) == []
        assert [c[:2] for c in runner.commands] in ([], [("launchctl", "print")])
        assert not (tmp_path / "user" / "Library").exists()
    assert "zeta project create" in actions["project_registration"]
    assert "Documents" in actions["tcc"]
    assert actions["provider_login"].startswith("zeta login anthropic")
    assert str(tmp_path / "missing" / "zeta") in actions["launcher_config"]
    assert "log in to this Mac's desktop" in actions["supervisor_permission"]

    supervisor = Supervisor(system="darwin", user_home=tmp_path / "user", run=FakeRunner())
    # An unresolvable model is a mapped reason, not a traceback.
    await asyncio.to_thread(_settings, home, 'model = "zzz-unknown"\n')
    with pytest.raises(NodeSetupRequired) as caught:
        await _node(home, joined, relay, supervisor, exe)
    assert caught.value.reason == "launcher_config" and "zzz-unknown" in caught.value.action
    # An unknown provider is the provider setup reason, not a traceback.
    await asyncio.to_thread(_settings, home, 'provider = "zzz-provider"\n')
    with pytest.raises(NodeSetupRequired) as caught:
        await _node(home, joined, relay, supervisor, exe)
    assert caught.value.reason == "provider_login" and "zzz-provider" in caught.value.action
    # A zeta home under ~/Documents is refused like a project there.
    await asyncio.to_thread(_settings, home, OLLAMA)
    moved = tmp_path / "user" / "Documents" / "device"
    await asyncio.to_thread(home.rename, moved)
    with pytest.raises(NodeSetupRequired) as caught:
        await _node(moved, joined, relay, supervisor, exe)
    assert caught.value.reason == "tcc" and str(moved) in caught.value.action
    assert _sessions(moved) == []


@pytest.mark.platform
@pytest.mark.asyncio
async def test_canary_failed_installs_nothing_and_rerun_reuses_the_node_session(tmp_path: Path) -> None:
    relay = _relay()
    home, joined = await _joined(tmp_path, relay)
    exe = _executable(tmp_path)
    runner = FakeRunner()
    supervisor = Supervisor(system="darwin", user_home=tmp_path / "user", run=runner)

    # The recipient never joins the relay: every send is refused, so the canary reports
    # `failed` only at its timeout and no supervisor is installed.
    for _ in range(2):
        # test-contract: latency the canary has no `sent` result to stop on, so it waits out its timeout
        code, lines = await _node(home, joined, relay, supervisor, exe, canary_seconds=1.0)
        assert code == 1
        assert lines[-1].startswith("canary failed:") and "status.publish grant" in lines[-1]
        assert "mesh/device.json" in lines[-1]
        assert not (tmp_path / "user" / "Library").exists()
    sessions = _sessions(home)
    assert len(sessions) == 1 and lines[0] == f"node session {sessions[0]} at mini/{joined.project_id}/node"

    def edit(change) -> None:
        manager = SessionManager(home, owner_surface="headless")
        opened = manager.open(sessions[0])
        try:
            change(manager, opened.metadata)
        finally:
            opened.store.close()
            manager._storage_lease.close()
            manager.project_registry._storage_lease.close()

    # A changed sender list is never edited back.
    await asyncio.to_thread(edit, lambda m, meta: m.set_relay_assignment_senders(meta, ["other/zeta/lead"]))
    with pytest.raises(NodeRefused) as conflict:
        await _node(home, joined, relay, supervisor, exe)
    assert conflict.value.code == "node_session_conflict" and sessions[0] in conflict.value.detail

    # Another session holds the node address: refused, not taken over.
    def take_address(manager, meta) -> None:
        manager.set_relay_address(meta, None)
        other = manager.create(provider="ollama", model="qwen3:4b", cwd=tmp_path / "repo",
                               project_id=joined.project_id)
        try:
            manager.set_relay_address(other.metadata, f"mini/{joined.project_id}/node")
        finally:
            other.store.close()

    await asyncio.to_thread(edit, lambda m, meta: m.set_relay_assignment_senders(meta, []))
    await asyncio.to_thread(edit, take_address)
    with pytest.raises(NodeRefused) as taken:
        await _node(home, joined, relay, supervisor, exe)
    assert taken.value.code == "relay_address_conflict"
    # Only the read-only availability probe ran: one per attempt, never an install or a start.
    assert runner.commands == [("launchctl", "print", f"gui/{os.getuid()}")] * 4


@pytest.mark.platform
@pytest.mark.asyncio
async def test_canary_sent_installs_supervisor_equal_unit_noop_changed_unit_replaced(tmp_path: Path) -> None:
    relay = _relay()
    home, joined = await _joined(tmp_path, relay)
    recipient = await _join_recipient(relay)
    try:
        exe = _executable(tmp_path)
        runner = FakeRunner()
        supervisor = Supervisor(system="darwin", user_home=tmp_path / "user", run=runner)
        code, lines = await _node(home, joined, relay, supervisor, exe)
        session = _sessions(home)[0]
        unit = supervisor.unit(home, session, joined.project_id, exe)
        assert lines[1].startswith(f"canary sent to {RECIPIENT}")
        assert lines[2] == f"supervisor installed: {unit.path}"
        assert unit.path.read_bytes() == unit.text and supervisor.loaded(unit)
        # No resident runs under the fake supervisor, so health never becomes live.
        assert code == 1 and lines[-1].startswith("node not live after 0 s")

        # Equal unit, loaded: no session step, no canary, no write or restart.
        runner.commands.clear()
        code, lines = await _node(home, replace(joined, already_joined=True), relay, supervisor, exe)
        assert not any(line.startswith(("node session", "canary", "supervisor")) for line in lines)
        assert all(command[1] == "print" for command in runner.commands)

        # A new certificate (renew) on the same node session: restart only, no new session.
        runner.commands.clear()
        code, lines = await _node(home, joined, relay, supervisor, exe)
        assert lines[0] == f"supervisor restarted for the new certificate: {unit.path}"
        assert [c[1] for c in runner.commands if c[1] != "print"] == ["bootout", "bootstrap"]

        # Changed unit (another command path): canary again, file replaced, job restarted.
        other = _executable(tmp_path, "other")
        runner.commands.clear()
        code, lines = await _node(home, joined, relay, supervisor, other)
        changed = supervisor.unit(home, session, joined.project_id, other)
        assert lines[1].startswith("canary sent") and lines[2] == f"supervisor installed: {changed.path}"
        assert changed.path.read_bytes() == changed.text
        assert [c[1] for c in runner.commands if c[1] != "print"] == ["bootout", "bootstrap"]
        assert _sessions(home) == [session]
    finally:
        await recipient.aclose()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_canary_waits_past_a_failed_send_for_a_later_sent(tmp_path: Path, monkeypatch) -> None:
    relay = _relay()
    home, joined = await _joined(tmp_path, relay)
    # A short heartbeat stands in for the owner's 60 s resend after a failed send.
    owner_init = StatusOwner.__init__
    # test-contract: seam the owner's heartbeat is its only resend after a failed send
    monkeypatch.setattr(StatusOwner, "__init__", lambda self, *a, **k: owner_init(self, *a, **{**k, "heartbeat": 0.2}))
    event_loop = asyncio.get_running_loop()
    deliveries: list[str] = []
    failed = asyncio.Event()

    def record(delivery: str) -> None:
        deliveries.append(delivery)
        if delivery == "failed":
            failed.set()

    unsubscribe = subscribe(home, lambda event, body: event == EVENT_CHANGED and event_loop.call_soon_threadsafe(
        record, body["delivery"]))
    recipient = None
    runner = FakeRunner()
    supervisor = Supervisor(system="darwin", user_home=tmp_path / "user", run=runner)
    exe = _executable(tmp_path)
    steps = asyncio.create_task(_node(home, joined, relay, supervisor, exe))
    try:
        # The recipient is absent for the first send and joins only after it failed.
        await await_or_fail(failed.wait(), what="first canary send failed")
        recipient = await _join_recipient(relay)
        _, lines = await await_or_fail(steps, timeout=120, what="node steps")
    finally:
        steps.cancel()
        await await_or_fail(asyncio.gather(steps, return_exceptions=True), what="node steps cancelled")
        unsubscribe()
        if recipient is not None:
            await recipient.aclose()
    assert deliveries.index("failed") < deliveries.index("sent"), deliveries
    assert lines[1].startswith(f"canary sent to {RECIPIENT}"), lines
    unit = supervisor.unit(home, _sessions(home)[0], joined.project_id, exe)
    assert lines[2] == f"supervisor installed: {unit.path}" and supervisor.loaded(unit)


@pytest.mark.asyncio
async def test_rerun_with_device_json_asks_for_no_invite(tmp_path: Path, monkeypatch) -> None:
    relay = _relay()
    home, joined = await _joined(tmp_path, relay)
    seen: list[JoinResult] = []

    def no_invite(_prompt: str) -> str:
        raise AssertionError("join read an invite")

    async def node_steps(node_home, join_result, *, emit):
        seen.append(join_result)
        raise NodeSetupRequired("tcc", "move the project")

    monkeypatch.setattr(mesh_cli, "read_hidden_input", no_invite)
    monkeypatch.setattr(node_module, "run_node", node_steps)
    args = argparse.Namespace(mesh_action="join", renew=False)
    code = await asyncio.to_thread(mesh_cli.run_mesh, args, home)
    assert code == 2
    assert [(r.already_joined, r.certificate_id) for r in seen] == [(True, joined.certificate_id)]
