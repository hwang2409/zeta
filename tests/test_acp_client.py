"""Exercise the ACP wire and durable launch through the fake agent."""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

import pytest

from zeta.acp.client import ACPError
from zeta.acp.config import ACPAgentConfig
from zeta.acp.session import ACPSession
from zeta.tools._shared import tool_process_record as processes

FAKE = Path(__file__).parent / "fixtures" / "acp_agent.py"
MARKER = "untrusted-wire-marker"
pytestmark = pytest.mark.asyncio


class Agent:
    def __init__(self, cwd, scenario):
        self.cwd = cwd
        self.config = ACPAgentConfig(sys.executable, (str(FAKE), scenario))
        self.session = ACPSession(cwd)

    def frames(self):
        journal = self.cwd / "wire.jsonl"
        if not journal.exists():
            return []
        return [data["frame"] for line in journal.read_text().splitlines()
                if "frame" in (data := json.loads(line))]

    def methods(self):
        return [frame["method"] for frame in self.frames() if "method" in frame]

    async def start(self, commit, **kwargs):
        await self.session.start(self.config, str(self.cwd), "run", "agy", commit, **kwargs)

    async def run(self, **kwargs):
        async def commit(record):
            assert record.pid == record.pgid == record.sid

        try:
            await self.start(commit, **kwargs)
            return await self.session.prompt("world")
        finally:
            await self.session.close()


@pytest.fixture
def agent(tmp_path):
    return lambda scenario: Agent(tmp_path.resolve(), scenario)


async def test_exec_waits_for_commit_and_sends_no_mcp(agent, monkeypatch):
    owner_thread = threading.get_ident()
    operations = []
    enter, exit_ = processes.ExternalLaunch.__enter__, processes.ExternalLaunch.__exit__

    def open_record(launch):
        operations.append(("open", threading.get_ident() == owner_thread))
        return enter(launch)

    def close_record(launch, *exc):
        operations.append(("close", threading.get_ident() == owner_thread))
        return exit_(launch, *exc)

    # test-contract: seam observe the thread at the actual record open and close
    monkeypatch.setattr(processes.ExternalLaunch, "__enter__", open_record)
    # test-contract: seam observe record cleanup without changing its behavior
    monkeypatch.setattr(processes.ExternalLaunch, "__exit__", close_record)
    fake = agent("normal")
    committing, release = asyncio.Event(), asyncio.Event()

    async def commit(record):
        data = json.loads((fake.cwd / "external-process.lock").read_text())
        assert processes.ExternalProcessRecord.parse(data) == record
        committing.set()
        await asyncio.wait_for(release.wait(), 10)

    task = asyncio.create_task(fake.start(commit))
    try:
        await asyncio.wait_for(committing.wait(), 10)
        assert not (fake.cwd / "wire.jsonl").exists()
        release.set()
        await asyncio.wait_for(task, 10)
        assert await fake.session.prompt("world") == ("hello world", 1)
        assert fake.methods() == ["initialize", "session/new", "session/prompt"]
        hello, new, _ = fake.frames()
        assert hello["params"]["clientCapabilities"] == {}
        assert new["params"] == {"cwd": str(fake.cwd), "mcpServers": []}
        pid = fake.session.record.pid
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        await fake.session.close()
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    assert operations == [("open", False), ("close", False)], "record open and close must not run on the event loop"


async def test_exit_between_poll_and_tree_proof_preserves_wire_error(agent, monkeypatch):
    fake = agent("exit")

    async def commit(_record):
        pass

    with pytest.raises(ACPError) as failure:
        try:
            await fake.start(commit)
            try:
                await fake.session.prompt("world")
            finally:
                process = fake.session.process
                assert process is not None
                assert await asyncio.to_thread(process.wait, 5) == 17
                poll = process.poll
                stale = iter([True])
                # test-contract: seam force one stale live observation before the real census
                monkeypatch.setattr(process, "poll", lambda: None if next(stale, False) else poll())
        finally:
            await fake.session.close()

    assert (failure.value.kind, failure.value.reason) == ("acp_protocol", "agent exited")
    assert not (fake.cwd / "external-process.lock").exists()


async def test_permission_is_denied_without_zeta_approval(agent):
    fake = agent("permission")
    assert await fake.run() == ("hello world", 1)
    assert [frame["result"]["outcome"] for frame in fake.frames() if frame.get("id") == 19] == [
        {"outcome": "cancelled"},
    ]


@pytest.mark.parametrize(("scenario", "kind", "reason", "rpc_error"), [
    ("version", "acp_protocol", "unsupported protocol version", None),
    ("version_type", "acp_protocol", "invalid protocol version", None),
    ("utf8", "acp_protocol", "invalid JSON", (-32700, "Parse error")),
    ("json", "acp_protocol", "invalid JSON", (-32700, "Parse error")),
    ("batch", "acp_protocol", "invalid envelope", (-32600, "Invalid Request")),
    ("envelope", "acp_protocol", "invalid envelope", (-32600, "Invalid Request")),
    ("id", "acp_protocol", "invalid envelope", (-32600, "Invalid Request")),
    ("update_schema", "acp_protocol", "invalid update", None),
    ("permission_schema", "acp_protocol", "invalid agent request", (-32602, "Invalid params")),
    ("oversize", "acp_limit", "inbound frame", None),
    ("aggregate", "acp_limit", "aggregate stdout", None),
    ("wrong_session", "acp_protocol", "invalid update session", None),
    ("early_commands_mismatch", "acp_protocol", "invalid session id", None),
    ("exit", "acp_protocol", "agent exited", None),
    ("partial_final", "acp_protocol", "incomplete frame", None),
    ("stdout_eof", "acp_protocol", "agent exited", None),
    ("duplicate_response", "acp_protocol", "duplicate response", None),
    ("unoffered", "acp_protocol", "unoffered notification", None),
    ("unoffered_update", "acp_protocol", "unoffered update", None),
    ("auth", "acp_auth_required", "", None),
])
async def test_wire_rejection(agent, scenario, kind, reason, rpc_error):
    fake = agent(scenario)
    with pytest.raises(ACPError) as failure:
        await fake.run()
    assert (failure.value.kind, failure.value.reason) == (kind, reason)
    assert MARKER not in str(failure.value)
    assert MARKER not in json.dumps(fake.frames())
    errors = [f for f in fake.frames() if "error" in f]
    if rpc_error:
        assert errors == [{"jsonrpc": "2.0", "id": 19 if scenario == "permission_schema" else None,
                           "error": dict(zip(("code", "message"), rpc_error, strict=True))}]
    else:
        assert errors == []
    if scenario in {"version", "version_type"}:
        assert fake.methods() == ["initialize"]
    if scenario == "early_commands_mismatch":
        assert fake.methods() == ["initialize", "session/new"]




@pytest.mark.parametrize("failure", [
    "absent", "reused", "wrong_group", "unqueryable", "lost_after_term", "exited_with_members",
])
async def test_stop_fails_closed_when_attribution_is_lost(agent, monkeypatch, failure):
    fake = agent("normal")
    pid = 1234
    record = processes.ExternalProcessRecord("run", "agy", pid, pid, pid, (10,))
    path = fake.cwd / "external-process.lock"
    path.write_text(json.dumps({"run_id": "run", "harness": "agy", "pid": pid, "pgid": pid, "sid": pid, "birth": [10]}))
    from zeta.tools._shared import _external_launcher as platform

    leader = platform.Identity(pid, pid, pid, (10,), 1, False)
    grandchild = platform.Identity(pid + 1, pid, pid, (11,), pid, False)
    signals = []

    def identity(_pid):
        if failure == "unqueryable":
            raise PermissionError
        if failure == "reused":
            return leader._replace(birth=(99,))
        if failure == "wrong_group":
            return leader._replace(pgid=42)
        if failure in {"absent", "exited_with_members"} or signals:
            return None
        return leader

    def census(_pgid):
        assert failure in {"lost_after_term", "exited_with_members"}, "census requires leader or exit proof"
        item = grandchild._replace(birth=(99,)) if signals else grandchild
        return {item.pid: item} | ({} if identity(pid) is None else {leader.pid: leader})

    # test-contract: seam force PID reuse and query failures without signaling a real process
    monkeypatch.setattr(platform, "identity", identity)
    monkeypatch.setattr(platform, "census", census)
    monkeypatch.setattr(processes.os, "killpg", lambda group, sig: signals.append((group, sig.name)))
    with pytest.raises(processes.ExternalTreeUnproven, match="external_tree_unproven"):
        await asyncio.to_thread(
            processes.stop_external_process, fake.cwd, record, exited=failure == "exited_with_members",
        )
    assert signals == ([(pid, "SIGTERM")] if failure == "lost_after_term" else [])
    assert path.exists()


async def test_stop_kills_snapshotted_grandchild_after_leader_exits(tmp_path, monkeypatch):
    import signal
    import subprocess

    from zeta.tools._shared import _external_launcher as platform

    ready = tmp_path / "ready"
    fixture = FAKE.with_name("external_process_tree.py")
    def start():
        with processes.ExternalLaunch(tmp_path, "run", "agy") as launch:
            process = subprocess.Popen(
                launch.command((sys.executable, str(fixture), str(launch.record), str(ready), "group")),
                pass_fds=launch.pass_fds,
            )
            record = launch.verify(process.pid, 5)
            launch.allow_exec()
        return process, record

    process, record = await asyncio.to_thread(start)
    order = []
    identity, census, killpg, kill = platform.identity, platform.census, os.killpg, os.kill
    loop_thread = threading.get_ident()

    def leader(pid):
        if pid == record.pid:
            assert threading.get_ident() != loop_thread
            order.append("leader")
        return identity(pid)

    def snapshot(pgid):
        result = census(pgid)
        order.append("census" if any(p.pgid == pgid and not p.zombie for p in result.values()) else "empty")
        return result

    def term(pgid, sig):
        assert pgid == record.pgid
        order.append(sig.name)
        killpg(pgid, sig)
        if sig == signal.SIGTERM:
            assert process.wait(5) == -signal.SIGTERM

    def individual(pid, sig):
        assert pid == int(ready.read_text()), "KILL must target the exact snapshot survivor"
        assert sig == signal.SIGKILL
        order.append("member KILL")
        kill(pid, sig)

    try:
        async with asyncio.timeout(5):
            while not ready.exists() or not ready.stat().st_size:
                await asyncio.sleep(0.01)  # test-contract: latency poll for fake child readiness
        # test-contract: seam observe OS queries and signals; guarantee the leader is reaped on TERM
        monkeypatch.setattr(platform, "identity", leader)
        monkeypatch.setattr(platform, "census", snapshot)
        monkeypatch.setattr(os, "killpg", term)
        monkeypatch.setattr(os, "kill", individual)
        failure = None
        try:
            await asyncio.to_thread(processes.stop_external_process, tmp_path, record)
        except processes.ExternalTreeUnproven as exc:
            failure = str(exc)
        assert failure is None, "initial proof and a living snapshot member must authorize KILL after the leader exits"
        assert order[0] == "leader"
        assert order.index("census") < order.index("SIGTERM") < order.index("member KILL") < order.index("empty")
        assert not (tmp_path / "external-process.lock").exists()
    finally:
        if process.returncode is None or (ready.exists() and (item := identity(int(ready.read_text()))) is not None
                                          and not item.zombie and item.pgid == record.pgid):
            try:
                killpg(record.pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await asyncio.to_thread(process.wait, 5)


@pytest.mark.parametrize(("scenario", "reason"), [
    ("stderr-0", None), ("stderr-1", "aggregate stderr"),
    ("output-0", None), ("output-1", "normalized output"),
    ("recover-load", None), ("recover-count", "replay frames"), ("recover-bytes", "replay bytes"),
])
async def test_child_buffer_limits(agent, scenario, reason):
    fake = agent(scenario)
    restoring = scenario.startswith("recover-")
    params = {"session_id": "fake-recovery"} if restoring else {}
    if reason is not None:
        with pytest.raises(ACPError, match=f"^acp_limit: {reason}$"):
            await fake.run(**params)
        assert not fake.session.text
    else:
        result, _ = await fake.run(**params)
        expected = {"output-0": "é" * 5000, "recover-load": "first live answer"}
        assert result == expected.get(scenario, "hello world")
    assert not (fake.cwd / "external-process.lock").exists()
    assert fake.session.process.poll() is not None


async def test_child_replay_has_its_own_deadline(agent, monkeypatch):
    from zeta.acp import client

    fake = agent("recover-stall")
    # test-contract: latency shrink the production deadlines; startup is not the replay owner
    monkeypatch.setattr(client, "STARTUP_SECONDS", 5)
    monkeypatch.setattr(client, "REPLAY_SECONDS", 0.2, raising=False)
    with pytest.raises(ACPError, match="^acp_timeout: session restoration$"):
        await fake.run(session_id="fake-recovery")
    assert fake.methods() == ["initialize", "session/load"]
    assert not (fake.cwd / "external-process.lock").exists()
