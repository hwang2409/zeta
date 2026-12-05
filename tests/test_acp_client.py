"""Exercise the ACP wire and durable launch through the fake agent."""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from zeta.acp import client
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


@pytest_asyncio.fixture
async def acp_transport():
    reader = asyncio.StreamReader(limit=client.FRAME_BYTES)
    writer = Mock(spec=asyncio.StreamWriter, drain=AsyncMock())
    return client.BoundedACPTransport(reader, writer)


def _frame(message, size=None):
    body = json.dumps(message, separators=(",", ":")).encode()
    if size is not None:
        assert len(body) < size
        body = body.ljust(size - 1)
    return body + b"\n"


@pytest.mark.parametrize("extra", [0, 1])
async def test_outbound_frame_boundary(acp_transport, extra):
    transport = acp_transport
    message = {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"text": ""}}
    size = client.FRAME_BYTES + extra
    message["params"]["text"] = "x" * (size - len(_frame(message)))
    raw = _frame(message)
    assert len(raw) == size
    await transport.send(message)
    if extra:
        assert str(transport.failure) == "acp_limit: outbound frame"
        # test-contract: seam an oversized outbound frame must not reach the pipe
        transport.writer.write.assert_not_called()
    else:
        assert transport.failure is None
        # test-contract: seam the pipe must get the complete frame including its delimiter
        transport.writer.write.assert_called_once_with(raw)


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("reason", ["inbound frame", "aggregate stdout"])
async def test_receive_byte_boundaries(acp_transport, reason, extra):
    transport = acp_transport
    message = {"jsonrpc": "2.0", "method": "$/cancel_request"}
    final = client.FRAME_BYTES
    prior = 0
    if reason == "aggregate stdout":
        # Leave room for a final frame plus one byte within the individual frame cap.
        final //= 2
        prior = client.WIRE_BYTES - final
        full, tail = divmod(prior, client.FRAME_BYTES)
        for size in [client.FRAME_BYTES] * full + ([tail] if tail else []):
            transport.reader.feed_data(_frame(message, size))
            assert await transport.receive() == message
        assert transport.wire_bytes == prior
    transport.reader.feed_data(_frame(message, final + extra))
    transport.reader.feed_eof()
    assert await transport.receive() == (None if extra else message)
    assert transport.reader.at_eof()
    if extra:
        assert str(transport.failure) == f"acp_limit: {reason}"
        assert await transport.receive() is None
    else:
        assert transport.failure is None
    assert transport.wire_bytes == prior + (0 if extra else final)
    assert not transport.incoming and not transport.outgoing
    # test-contract: seam rejected input must not echo payload to the peer
    transport.writer.write.assert_not_called()


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("kind", ["agent_thought_chunk", "tool_call", "tool_call_update", "permission"])
async def test_detail_frame_boundary(acp_transport, kind, extra):
    transport = acp_transport
    transport.session_id = "fake-session"
    params = {"sessionId": transport.session_id}
    detail = {"toolCallId": "offline"}
    if kind == "permission":
        message = {"jsonrpc": "2.0", "method": "session/request_permission", "id": 1, "params": params}
        params.update(toolCall=detail, options=[])
    else:
        message = {"jsonrpc": "2.0", "method": "session/update", "params": params}
        if kind == "agent_thought_chunk":
            detail = {"type": "text"}
            params["update"] = {"sessionUpdate": kind, "content": detail}
        else:
            params["update"] = {"sessionUpdate": kind, **detail}
            detail = params["update"]
    field = "text" if kind == "agent_thought_chunk" else "title"
    detail[field] = ""
    size = client.PROGRESS_BYTES + extra
    detail[field] = "x" * (size - len(_frame(message)))
    raw = _frame(message)
    assert len(raw) == size
    transport.reader.feed_data(raw)
    transport.reader.feed_eof()
    assert await transport.receive() == (None if extra else message)
    assert transport.reader.at_eof() and transport.wire_bytes == size
    if extra:
        assert str(transport.failure) == "acp_limit: tool or thought frame"
        assert await transport.receive() is None
    else:
        assert transport.failure is None
    assert transport.incoming == ({1: "session/request_permission"} if kind == "permission" and not extra else {})
    # test-contract: seam rejected input must not echo payload to the peer
    transport.writer.write.assert_not_called()


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("reason", ["replay frames", "replay bytes"])
async def test_replay_acceptance_boundary(acp_transport, reason, extra):
    transport = acp_transport
    transport.session_id = "fake-recovery"
    transport.restoring = "session/load"
    await transport.send({"jsonrpc": "2.0", "method": transport.restoring, "id": 1})
    update = _frame({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": transport.session_id,
        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": MARKER}},
    }})
    if reason == "replay frames":
        accepted_frames = client.REPLAY_FRAMES
        accepted_bytes = len(update) * accepted_frames
        transport.reader.feed_data(update * (accepted_frames + extra))
    else:
        accepted_frames = 1
        accepted_bytes = client.REPLAY_BYTES
        transport.reader.feed_data(update[:-1].ljust(accepted_bytes + extra - 1) + b"\n")
        if extra:
            accepted_frames = accepted_bytes = 0
    response = {"jsonrpc": "2.0", "id": 1, "result": {}}
    if not extra:
        transport.reader.feed_data(_frame(response))
    transport.reader.feed_eof()
    assert await transport.receive() == (None if extra else response)
    assert transport.reader.at_eof()
    assert (transport.replay_frames, transport.replay_bytes) == (accepted_frames, accepted_bytes)
    assert not transport.incoming
    if extra:
        assert str(transport.failure) == f"acp_limit: {reason}"
        assert await transport.receive() is None
    else:
        assert transport.failure is None and transport.restoring is None
        assert transport.outgoing == {1: None}


@pytest.mark.parametrize("extra", [0, 1])
async def test_active_request_boundary(acp_transport, extra):
    transport = acp_transport
    method = "session/request_permission"
    for request_id in range(client._MAX_ACTIVE_REQUESTS):
        request = {"jsonrpc": "2.0", "id": request_id, "method": method}
        transport.reader.feed_data(_frame(request))
        assert await transport.receive() == request
    assert transport.failure is None and not transport.incoming_idle.is_set()
    reply = {"jsonrpc": "2.0", "id": 0, "result": {"outcome": {"outcome": "cancelled"}}}
    if not extra:
        await transport.send(reply)
    next_id = client._MAX_ACTIVE_REQUESTS
    request = {"jsonrpc": "2.0", "id": next_id, "method": method}
    transport.reader.feed_data(_frame(request))
    assert await transport.receive() == (None if extra else request)
    admitted = range(next_id) if extra else range(1, next_id + 1)
    assert transport.incoming == dict.fromkeys(admitted, method)
    if extra:
        assert str(transport.failure) == "acp_limit: active agent requests"
        assert await transport.receive() is None
    else:
        assert transport.failure is None
    for request_id in tuple(transport.incoming):
        await transport.send({**reply, "id": request_id})
    assert not transport.incoming and transport.incoming_idle.is_set()


@pytest.mark.parametrize('scenario', ['model-skipped', 'model-mismatch'])
async def test_model_verification_fails_closed_before_prompt(agent, scenario):
    fake = agent(scenario)
    with pytest.raises(ACPError, match='acp_protocol'):
        await fake.run(selected_model='gemini-4-neon-high')
    assert 'session/prompt' not in fake.methods()
    assert ('session/set_config_option' in fake.methods()) == (scenario == 'model-mismatch')
    assert not (fake.cwd / 'external-process.lock').exists()


async def test_cancel_while_waiting_for_model_verification(agent):
    fake = agent("model-stall")
    task = asyncio.create_task(fake.run(selected_model="gemini-4-neon-high"))
    try:
        async with asyncio.timeout(10):
            while "session/set_config_option" not in fake.methods():
                await asyncio.sleep(0.01)  # test-contract: latency poll the fake wire journal
        process = fake.session.process
        assert process is not None and process.poll() is None
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert "session/prompt" not in fake.methods()
        assert process.poll() is not None
        assert not (fake.cwd / "external-process.lock").exists()
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
