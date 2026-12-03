"""Exercise ACP delegation through its public seam and a real fake subprocess."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio

from zeta.acp import ACPDelegation, ACPError
from zeta.acp import client as limits
from zeta.acp.config import ACPAgentConfig

FAKE = Path(__file__).parent / "fixtures" / "acp_agent.py"
MARKER = "untrusted-wire-marker"
pytestmark = pytest.mark.asyncio


@dataclass
class Agent:
    cwd: Path
    ledger: Path
    delegation: ACPDelegation

    def trace(self):
        if not self.ledger.exists():
            return []
        return [json.loads(line) for line in self.ledger.read_text().splitlines(keepends=True) if line.endswith("\n")]

    def frames(self):
        return [event["frame"] for event in self.trace() if "frame" in event]

    def methods(self):
        return [frame["method"] for frame in self.frames() if "method" in frame]

    async def wait_for(self, predicate: Callable[[], bool]):
        async with asyncio.timeout(10):
            while not predicate():
                # test-contract: latency poll the fake's flushed readiness journal
                await asyncio.sleep(0.01)

    async def run(self, task="world", **kwargs):
        return await asyncio.wait_for(self.delegation.run(task=task, session_cwd=self.cwd, **kwargs), 15)


@pytest_asyncio.fixture
async def agent(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    tasks_before = asyncio.all_tasks() - {asyncio.current_task()}
    started = []

    def start(scenario, name="agent"):
        cwd = tmp_path.resolve() / name
        cwd.mkdir()
        ledger = cwd / "wire.jsonl"
        config = ACPAgentConfig(sys.executable, (str(FAKE), scenario))
        fake = Agent(cwd, ledger, ACPDelegation(config))
        started.append(fake)
        return fake

    yield start

    for fake in started:
        pids = [event["pid"] for event in fake.trace() if "pid" in event]
        assert len(pids) == 1, "one fake process per invocation"
        with pytest.raises(ProcessLookupError):
            os.killpg(pids[0], 0)
        with pytest.raises(ChildProcessError):
            os.waitpid(pids[0], os.WNOHANG)  # noqa: ASYNC222 - non-blocking WNOHANG
    assert not (asyncio.all_tasks() - tasks_before - {asyncio.current_task()})
    assert MARKER not in caplog.text


async def test_success_stream_and_exact_handshake(agent):
    fake = agent("success")
    chunks = []
    result = await fake.run(task="task ; $(not-a-command)", publish=lambda text, stream: chunks.append((stream, text)))
    assert result.text == "hello task ; $(not-a-command)"
    assert result.stop_reason == "end_turn"
    assert chunks == [("stderr", "[thought] thinking\n"), ("stderr", "[tool] inspect completed\n"),
                      ("stdout", "hello "), ("stdout", "task ; $(not-a-command)")]
    assert fake.methods() == ["initialize", "session/new", "session/prompt"]
    hello, new, prompt = fake.frames()
    assert hello["params"]["clientCapabilities"] == {}
    assert new["params"] == {"cwd": fake.trace()[0]["cwd"], "mcpServers": []}
    assert prompt["params"] == {"sessionId": fake.trace()[0]["sid"], "prompt": [
        {"type": "text", "text": "task ; $(not-a-command)"},
    ]}
    assert fake.trace()[0]["scrubbed"] is True


async def test_negotiated_close_does_not_offer_privileged_methods(agent):
    fake = agent("advertised")
    assert (await fake.run()).text == "hello world"
    assert fake.methods() == ["initialize", "session/new", "session/prompt", "session/close"]
    assert [f["error"] for f in fake.frames() if "error" in f] == [
        {"code": -32601, "message": "Method not found"},
    ] * 3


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
    ("exit", "acp_protocol", "agent exited", None),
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


@pytest.mark.parametrize(("scenario", "counts"), [
    ("unknown_update", (1, 0, 0)), ("unknown_method", (0, 1, 0)), ("ignored_update", (0, 0, 1)),
])
async def test_unknown_and_ignored_updates_are_discarded(agent, scenario, counts):
    fake = agent(scenario)
    progress = []
    result = await fake.run(publish=lambda text, _: progress.append(text))
    assert (result.unknown_session_update, result.unknown_notification, result.ignored_updates) == counts
    assert result.text == "hello world"
    assert MARKER not in "".join(progress)
    assert MARKER not in json.dumps(fake.frames())


async def test_update_metadata_cannot_replace_validated_callback_arguments(agent):
    fake = agent("update_metadata")
    assert (await fake.run()).text == "safe hello world"
    assert MARKER not in json.dumps(fake.frames())


async def test_bounded_progress_and_result(agent):
    chunks = []
    result = await agent("progress").run(max_output_chars=16, publish=lambda text, _: chunks.append(text))
    assert result.text == "é" * 16
    assert result.result_truncated and result.progress_truncated
    assert len(chunks) == 2
    assert chunks[-1] == "\n[ACP progress truncated]\n"
    assert len("".join(chunks).encode()) <= 256 * 1024


async def test_stderr_flood_is_drained_without_retaining_it(agent, capfd):
    result = await agent("stderr").run()
    assert result.text == "hello world"
    assert result.stderr_bytes == len(MARKER) * 2048 * 128
    assert MARKER not in repr(result)
    assert MARKER not in capfd.readouterr().err


async def test_timeout_requests_turn_cancellation(agent, monkeypatch):
    monkeypatch.setattr(limits, "PROMPT_SECONDS", 0.1)
    fake = agent("timeout")
    with pytest.raises(ACPError, match="^acp_timeout$"):
        await fake.run()
    assert "session/cancel" in fake.methods()


@pytest.mark.parametrize(("scenario", "method"), [
    ("before_initialize", None), ("new", "session/new"), ("prompt", "session/prompt"),
    ("close", "session/close"), ("ignore_cancel", "session/prompt"),
])
async def test_caller_cancellation_reaps(agent, scenario, method):
    fake = agent(scenario)
    task = asyncio.create_task(fake.run())
    try:
        await fake.wait_for(lambda: method in fake.methods() if method else bool(fake.trace()))
        task.cancel()
        if scenario == "close":
            await asyncio.sleep(0)
            task.cancel()  # repeated caller cancellation must not stop close
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 15)
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 15)
    if method == "session/prompt":
        assert "session/cancel" in fake.methods()
    if scenario == "ignore_cancel":
        assert fake.methods()[-1] == "session/close"
        term, = (event for event in fake.trace() if event.get("term"))
        assert term["child_signal"] == signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(term["child"], 0)


async def test_active_duplicate_permission_cancels_pending_callback(agent):
    fake = agent("duplicate_request")
    entered, settled = asyncio.Event(), asyncio.Event()

    async def permission(_):
        entered.set()
        try:
            await asyncio.wait_for(asyncio.Future(), 10)
        finally:
            settled.set()

    with pytest.raises(ACPError, match="^acp_protocol: duplicate active request$"):
        await fake.run(request_permission=permission)
    assert entered.is_set() and settled.is_set()
    assert MARKER not in json.dumps(fake.frames())
    assert not [frame for frame in fake.frames() if "error" in frame]


async def test_default_permission_is_cancelled_and_completed_id_can_be_reused(agent):
    fake = agent("permission")
    assert (await fake.run()).text == "hello world"
    assert [frame["result"]["outcome"] for frame in fake.frames() if frame.get("id") == 19] == [
        {"outcome": "cancelled"}, {"outcome": "cancelled"},
    ]


async def test_close_settles_permission_before_agent_cancel(agent):
    fake = agent("permission_cancel")
    entered, settled = asyncio.Event(), asyncio.Event()

    async def permission(_):
        entered.set()
        try:
            await asyncio.wait_for(asyncio.Future(), 10)
        finally:
            settled.set()

    task = asyncio.create_task(fake.run(request_permission=permission))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 15)
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 15)
    assert settled.is_set()
    frames = fake.frames()
    reply = next(i for i, f in enumerate(frames) if f.get("id") == 19)
    cancel = next(i for i, f in enumerate(frames) if f.get("method") == "session/cancel")
    assert reply < cancel
    assert frames[reply]["result"]["outcome"] == {"outcome": "cancelled"}
    assert fake.methods()[-1] == "session/close"


async def test_concurrent_delegations_share_no_process_or_protocol_state(agent):
    fake = agent("success")
    # Use the same delegation instance for both calls, but let the fixture select each ledger by cwd.
    other = agent("success", name="other")
    other.delegation = fake.delegation
    chunks_a, chunks_b = [], []
    results = await asyncio.wait_for(asyncio.gather(
        fake.run(task="first", publish=lambda text, _: chunks_a.append(text)),
        other.run(task="second", publish=lambda text, _: chunks_b.append(text)),
    ), 15)
    assert [result.text for result in results] == ["hello first", "hello second"]
    assert "first" not in "".join(chunks_b) and "second" not in "".join(chunks_a)
    assert fake.trace()[0]["sid"] != other.trace()[0]["sid"]
    assert [x["id"] for x in fake.frames()] == [x["id"] for x in other.frames()]
