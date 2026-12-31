"""Exercise the ACP wire and durable launch through the fake agent."""

import asyncio
import json
import os
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from tests.support.owned import await_or_fail
from zeta.acp import client
from zeta.acp.client import ACPError
from zeta.acp.config import ACPAgentConfig
from zeta.acp.session import NEON_CHOICES, ACPSession
from zeta.core.child_lifecycle import NEON_MODELS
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

    def saw_eof(self):
        journal = self.cwd / "wire.jsonl"
        return journal.exists() and any(json.loads(line).get("eof") for line in journal.read_text().splitlines())

    def methods(self):
        return [frame["method"] for frame in self.frames() if "method" in frame]

    async def start(self, commit, **kwargs):
        await self.session.start(self.config, str(self.cwd), "run", "agy", commit, **kwargs)

    async def run(self, **kwargs):
        async def commit(record):
            assert record.pid == record.pgid == record.sid

        tools: list[str] = []
        try:
            await self.start(commit, **kwargs)
            reply = await self.session.prompt("world", tools.append, lambda _text: None)
            return reply.text, tools
        finally:
            await self.session.close()


@pytest.fixture
def agent(tmp_path):
    return lambda scenario: Agent(tmp_path.resolve(), scenario)


async def exec_seen_while_held(cwd: Path) -> bool:
    """Hold a commit long enough for an early exec'd fake agent to touch its marker."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 0.5
    while loop.time() < deadline:
        if (cwd / "exec.marker").exists():
            return True
        # test-contract: latency an exec that must not happen has no event; a held window is the only observation
        await asyncio.sleep(0.02)
    return False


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
    exec_seen = []

    async def commit(record):
        data = json.loads((fake.cwd / "external-process.lock").read_text())
        assert processes.ExternalProcessRecord.parse(data) == record
        exec_seen.append(await exec_seen_while_held(fake.cwd))
        committing.set()
        await asyncio.wait_for(release.wait(), 10)

    task = asyncio.create_task(fake.start(commit))
    try:
        await asyncio.wait_for(committing.wait(), 10)
        assert exec_seen == [False], "agent exec'd before the launch record committed"
        assert not (fake.cwd / "exec.marker").exists(), "agent exec'd before the launch record committed"
        assert not (fake.cwd / "wire.jsonl").exists()
        release.set()
        await asyncio.wait_for(task, 10)
        tools, text = [], []
        reply = await fake.session.prompt("world", tools.append, text.append)
        assert reply.text == "hello world"
        assert tools == ["inspect"]
        assert "".join(text) == "hello world"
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


async def test_natural_leader_exit_preserves_wire_error(agent):
    fake = agent("exit")
    with pytest.raises(ACPError) as failure:
        await fake.run()
    assert (failure.value.kind, failure.value.reason) == ("acp_protocol", "agent exited")
    assert not (fake.cwd / "external-process.lock").exists()


async def test_permission_is_cancelled_without_zeta_approval(agent):
    fake = agent("permission")
    assert await fake.run() == ("hello world", ["inspect"])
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
        assert fake.saw_eof(), "close signalled the agent before it read zeta's last reply and stdin EOF"
    else:
        assert errors == []
    if scenario in {"version", "version_type"}:
        assert fake.methods() == ["initialize"]
    if scenario == "early_commands_mismatch":
        assert fake.methods() == ["initialize", "session/new"]


async def test_agent_error_keeps_a_bounded_printable_reason(agent):
    fake = agent("agent-error")
    with pytest.raises(ACPError) as failure:
        await fake.run()
    reason = failure.value.reason
    assert failure.value.kind == "acp_agent_error", "an agent's own turn error is not a protocol failure"
    assert reason.startswith("code -32603: Internal error RESOURCE_EXHAUSTED:[31m quota xxx"), reason
    assert len(reason) == 300 and reason.endswith("..."), "the kept reason is bounded"
    assert reason.isprintable(), "the kept reason is one line without control characters"


async def test_failed_prompt_never_keeps_a_cut_secret_fragment(agent):
    fake = agent("partial-cut-failure")
    with pytest.raises(ACPError) as failure:
        await fake.run()
    assert (failure.value.kind, failure.value.reason) == ("acp_limit", "inbound frame")
    assert failure.value.partial_report == "Checked the workspace."
    assert "cutfragcanary" not in failure.value.partial_report, "a cut chunk's last line reached the receipt"


async def test_agent_error_reason_redacts_oauth_callbacks(agent):
    fake = agent("agent-error-callback")
    with pytest.raises(ACPError) as failure:
        await fake.run()
    assert failure.value.kind == "acp_agent_error"
    assert "oauthcodecanary9876" not in failure.value.reason, failure.value.reason
    assert "[OAuth callback redacted]" in failure.value.reason


def _usage(gemini=(0.5, 0.5), other=(1, 1), reset=True):
    def bucket(name, fraction, hours):
        stamp = {"reset_time": f"2030-01-01T{hours:02d}:00:00Z"} if reset else {}
        return {"id": name, "remaining_fraction": fraction, **stamp}

    return json.dumps({"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [
        {"name": "Gemini Models", "buckets": [bucket("gemini-weekly", gemini[0], 9), bucket("gemini-5h", gemini[1], 3)]},
        {"name": "Claude and GPT models", "buckets": [bucket("3p-weekly", other[0], 12), bucket("3p-5h", other[1], 1)]},
    ]}}})


def _at(hours):
    return datetime(2030, 1, 1, hours, tzinfo=UTC).timestamp()


@pytest.mark.parametrize(("usage", "model", "expected"), [
    (_usage(gemini=(0, 0)), "gemini-4-neon-high", _at(9)),
    (_usage(gemini=(0, 0.2)), "gemini-4-neon-high", _at(9)),
    (_usage(), "gemini-4-neon-high", None),
    (_usage(other=(0, 0)), "gemini-4-neon-high", None),
    (_usage(other=(0, 0.5)), None, _at(12)),
    (_usage(gemini=(0, 0), reset=False), "gemini-4-neon-high", None),
    ("not json", "gemini-4-neon-high", None),
    (None, "gemini-4-neon-high", None),
])
async def test_quota_reset_reads_agy_usage(tmp_path, usage, model, expected):
    from zeta.acp import quota

    if usage is not None:
        (tmp_path / "usage.json").write_text(usage)
    config = ACPAgentConfig(sys.executable, (str(FAKE), "acp", "--dangerously-skip-permissions"))
    assert await asyncio.to_thread(quota.quota_reset, config, str(tmp_path), model) == expected
    assert (tmp_path / "wire.jsonl").read_text().count('"usage"') == 1, "usage runs once, from the configured command"


async def test_exhausted_until_deeply_nested_json_returns_none():
    from zeta.acp import quota

    assert quota.exhausted_until(b"[" * 100_000 + b"]" * 100_000, "gemini-4-neon-high") is None


async def test_exhausted_until_non_gemini_model_reads_only_3p_buckets():
    from zeta.acp import quota

    assert quota.exhausted_until(_usage(gemini=(0, 0)).encode(), "claude-sonnet-4") is None
    assert quota.exhausted_until(_usage(gemini=(0, 0), other=(0.5, 0)).encode(), "claude-sonnet-4") == _at(1)
    assert quota.exhausted_until(_usage(other=(0, 0.5)).encode(), "claude-sonnet-4") == _at(12)


async def test_quota_reset_without_acp_launch_runs_nothing(tmp_path):
    from zeta.acp import quota

    (tmp_path / "usage.json").write_text(_usage(gemini=(0, 0)))
    config = ACPAgentConfig(sys.executable, (str(FAKE), "normal"))
    assert await asyncio.to_thread(quota.quota_reset, config, str(tmp_path), None) is None
    assert not (tmp_path / "wire.jsonl").exists()


async def test_hung_usage_is_killed_and_not_a_quota(tmp_path, monkeypatch):
    from zeta.acp import quota

    (tmp_path / "usage.json").write_text(_usage(gemini=(0, 0)))
    (tmp_path / "usage-hang").touch()
    # test-contract: latency shrink the production usage deadline
    monkeypatch.setattr(quota, "USAGE_SECONDS", 0.2)
    config = ACPAgentConfig(sys.executable, (str(FAKE), "acp"))
    started = time.monotonic()
    assert await asyncio.to_thread(quota.quota_reset, config, str(tmp_path), None) is None
    # test-contract: latency the usage deadline bounds a hung agy; the measured wait is the contract
    assert time.monotonic() - started < 5, "a hung usage command must not hold the turn"


@pytest.mark.parametrize("checkpoint", [False, True])
async def test_cancelled_launch_never_execs(agent, checkpoint):
    fake = agent("normal")
    committing, release = asyncio.Event(), asyncio.Event()
    exec_seen = []

    async def commit(_record):
        exec_seen.append(await exec_seen_while_held(fake.cwd))
        committing.set()
        if checkpoint:
            await asyncio.wait_for(release.wait(), 10)
        raise asyncio.CancelledError

    task = asyncio.create_task(fake.start(commit))
    try:
        await asyncio.wait_for(committing.wait(), 10)
        if checkpoint:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert exec_seen == [False], "agent exec'd before the launch record committed"
        assert not (fake.cwd / "exec.marker").exists(), "cancelled launch exec'd the agent"
        assert not (fake.cwd / "wire.jsonl").exists()
        assert not (fake.cwd / "external-process.lock").exists()
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        await fake.session.close()


async def test_stop_signals_owned_group_before_reaping_exited_leader(agent, monkeypatch):
    import signal

    fixture = FAKE.with_name("external_process_tree.py")
    fake = agent("normal")
    group_ready = fake.cwd / "ready"
    fake.config = ACPAgentConfig(sys.executable, (str(fixture), str(group_ready)))
    waitpid, killpg = os.waitpid, os.killpg
    observed = []
    target = None

    async def commit(record):
        nonlocal target
        target = record.pid

    def signal_group(pgid, sig):
        if pgid == target and sig != 0:  # signal 0 only probes that the killed group emptied
            observed.append(sig)
        killpg(pgid, sig)

    def reap(pid, options):
        if pid == target:
            observed.append("reap")
        return waitpid(pid, options)

    # test-contract: seam capture signals and reaping for this owned fixture only
    monkeypatch.setattr(os, "killpg", signal_group)
    monkeypatch.setattr(os, "waitpid", reap)
    try:
        with pytest.raises(ACPError, match="agent exited"):
            await fake.start(commit)
        assert group_ready.exists()
        assert observed == []
    finally:
        await fake.session.close()
    assert observed == [signal.SIGTERM, signal.SIGKILL, "reap"]
    assert not (fake.cwd / "external-process.lock").exists()


async def _started_past_eof(fake):
    """Start an agent that stops reading stdin, so only a signal can end it."""
    async def commit(_record):
        pass

    with pytest.raises(ACPError, match="inbound frame"):
        await fake.start(commit)
        await fake.session.prompt("world", lambda _tool: None, lambda _text: None)
    return fake.session.process


async def test_close_kills_an_agent_that_ignores_eof(agent, monkeypatch):
    import signal

    fake = agent("oversize")
    process = await _started_past_eof(fake)
    killpg, observed = os.killpg, []

    def signal_group(pgid, sig):
        if pgid == process.pid and sig != 0:
            observed.append((sig, process.stdin.transport.is_closing()))
        killpg(pgid, sig)

    # test-contract: seam observe each signal and whether stdin EOF was already sent
    monkeypatch.setattr(os, "killpg", signal_group)
    try:
        await await_or_fail(fake.session.close(), what="close of an agent that ignores EOF")
    finally:
        await fake.session.close()
    assert observed[0] == (signal.SIGTERM, True), "SIGTERM must follow stdin EOF"
    assert not fake.saw_eof()
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)
    assert not (fake.cwd / "external-process.lock").exists()


async def test_acp_close_keeps_record_when_group_stop_is_unconfirmed(agent, monkeypatch):
    fake = agent("oversize")
    process = await _started_past_eof(fake)
    original_stop = process.stop
    record = fake.cwd / "external-process.lock"
    before = record.read_bytes()

    async def reap_but_lose_group_evidence(grace):
        await original_stop(grace)
        return False

    # test-contract: seam the leader is reaped, but ownership cannot exclude a live writer.
    monkeypatch.setattr(process, "stop", reap_but_lose_group_evidence)
    try:
        outcomes = await await_or_fail(
            asyncio.gather(fake.session.close(), fake.session.close(), return_exceptions=True),
            what="join external close",
        )
        assert record.exists(), "a close without stop proof must preserve the launch record"
        assert record.read_bytes() == before
        assert all(isinstance(error, processes.ExternalTreeUnproven) for error in outcomes)
    finally:
        await await_or_fail(original_stop(0), what="reap external leader")


async def test_cancelled_close_still_kills_the_agent(agent, monkeypatch):
    fake = agent("oversize")
    process = await _started_past_eof(fake)
    waiting = asyncio.Event()
    wait_leader_exit = process.wait_leader_exit

    async def observed_wait():
        waiting.set()
        await wait_leader_exit()

    # test-contract: seam cancel close exactly while it waits for the agent to exit on its own
    monkeypatch.setattr(process, "wait_leader_exit", observed_wait)
    closing = asyncio.create_task(fake.session.close())
    try:
        await await_or_fail(waiting.wait(), what="close reaching its exit wait")
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(closing, what="cancelled close")
    finally:
        await await_or_fail(asyncio.gather(closing, return_exceptions=True), what="close cleanup")
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)


@pytest.mark.parametrize(("scenario", "outer", "reason"), [
    ("active-prompt", 3, None),
    ("active-prompt", 0.65, "prompt deadline"),
    ("idle-prompt", 3, "prompt inactivity"),
])
async def test_prompt_activity_never_extends_outer_deadline(agent, monkeypatch, scenario, outer, reason):
    monkeypatch.setattr(client, "PROMPT_SECONDS", outer)
    monkeypatch.setattr(client, "PROMPT_IDLE_SECONDS", 0.4)
    fake = agent(scenario)
    if reason is None:
        reply, _ = await fake.run()
        assert reply.endswith("done")
    else:
        with pytest.raises(ACPError, match=f"^acp_timeout: {reason}$"):
            await fake.run()
    assert not (fake.cwd / "external-process.lock").exists()


@pytest.mark.parametrize(("scenario", "reason"), [
    ("stderr-0", None), ("stderr-1", "aggregate stderr"),
    ("output-0", None), ("output-1", None),
    ("recover-load", None), ("recover-count", "replay frames"), ("recover-bytes", "replay bytes"),
])
async def test_child_buffer_limits(agent, scenario, reason):
    fake = agent(scenario)
    restoring = scenario.startswith("recover-")
    params = {"session_id": "fake-recovery"} if restoring else {}
    if reason is not None:
        with pytest.raises(ACPError, match=f"^acp_limit: {reason}$"):
            await fake.run(**params)
    else:
        result, _ = await fake.run(**params)
        expected = {
            "output-0": "é" * 5000, "output-1": "é" * 5000 + "\n[ACP reply truncated]",
            "recover-load": "first live answer",
        }
        assert result == expected.get(scenario, "hello world")
    assert not (fake.cwd / "external-process.lock").exists()
    assert not (fake.cwd / "external-process.lock").exists()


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
    received = await transport.receive()
    assert transport.reader.at_eof() and transport.wire_bytes == size
    marker = f"[progress update truncated: {size} bytes]"
    if not extra:
        assert received == message and transport.failure is None
    elif kind == "permission":
        # approval is never asked for an operation whose details were cut
        assert received is None and str(transport.failure) == "acp_limit: permission frame"
        assert await transport.receive() is None
    else:
        # a progress update keeps its identity and is delivered with its content replaced by a marker
        assert transport.failure is None
        expected = (
            {"sessionUpdate": kind, "content": {"type": "text", "text": marker}} if kind == "agent_thought_chunk"
            else {"sessionUpdate": kind, "toolCallId": "offline", "title": marker}
        )
        assert received["params"] == {"sessionId": transport.session_id, "update": expected}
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


def selections(fake):
    return [(frame["params"]["configId"], frame["params"]["value"])
            for frame in fake.frames() if frame.get("method") == "session/set_config_option"]


async def test_neon_table_covers_every_neon_model():
    assert set(NEON_CHOICES) == set(NEON_MODELS)


@pytest.mark.parametrize("slug", NEON_MODELS)
@pytest.mark.parametrize(("scenario", "params", "opened"), [
    ("model-ok", {}, "session/new"),
    ("recover-load", {"session_id": "fake-recovery"}, "session/load"),
    ("recover-resume", {"session_id": "fake-recovery"}, "session/resume"),
])
async def test_neon_selects_model_then_thinking_before_prompt(agent, slug, scenario, params, opened):
    fake = agent(scenario)
    await fake.run(selected_model=slug, **params)
    model, level = NEON_CHOICES[slug]
    assert fake.methods() == ["initialize", opened, "session/set_config_option",
                              "session/set_config_option", "session/prompt"]
    assert selections(fake) == [("model", model), ("thought_level", level)]


@pytest.mark.parametrize(("scenario", "reason", "sets"), [
    ("model-skipped", "invalid session configuration", 0),
    ("neon-missing", ("model unavailable in session configuration: need gemini-4-neon-high as "
                      "model=gemini-4-neon; offered model: gemini-3-flash, gemini-4-pro"), 0),
    ("model-mismatch", "model selection not confirmed: model is gemini-3-flash", 1),
    ("thinking-missing", "thinking option missing; offered option ids: model", 1),
    ("level-missing", "thinking level unavailable: need thought_level=high; offered thought_level: low, medium", 1),
    ("thinking-mismatch", "thinking level not confirmed: thought_level is low", 2),
    ("model-drift", "model selection not confirmed: model is gemini-3-flash", 2),
    ("hostile-values", ("model unavailable in session configuration: need gemini-4-neon-high as "
                        "model=gemini-4-neon; offered model: gemini-3-flash, <invalid>, <invalid>, <invalid>, "
                        "m0, m1, m2, m3, m4, m5, m6, m7, +28 more"), 0),
])
async def test_neon_selection_fails_closed_before_prompt(agent, scenario, reason, sets):
    fake = agent(scenario)
    with pytest.raises(ACPError) as failure:
        await fake.run(selected_model="gemini-4-neon-high")
    assert (failure.value.kind, failure.value.reason) == ("acp_protocol", reason)
    assert "session/prompt" not in fake.methods()
    assert len(selections(fake)) == sets
    assert fake.session.process is None or fake.session.process.returncode is not None
    assert not (fake.cwd / "external-process.lock").exists()


@pytest.mark.parametrize(("scenario", "sets"), [("model-stall", 1), ("thinking-stall", 2)])
async def test_cancel_while_waiting_for_model_verification(agent, scenario, sets):
    fake = agent(scenario)
    task = asyncio.create_task(fake.run(selected_model="gemini-4-neon-high"))
    try:
        async with asyncio.timeout(10):
            while len(selections(fake)) < sets:
                await asyncio.sleep(0.01)  # test-contract: latency poll the fake wire journal
        process = fake.session.process
        assert process is not None and process.returncode is None
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert "session/prompt" not in fake.methods()
        assert process.returncode is not None
        assert not (fake.cwd / "external-process.lock").exists()
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
