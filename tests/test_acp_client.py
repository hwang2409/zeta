"""Exercise ACP delegation through its public seam and a real fake subprocess."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import pytest
import pytest_asyncio
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import owned_app
from tests.support.serve_close import close_serve
from tests.support.sockets import short_socket_path
from tests.test_server import _event, _frames_until_event, _ready, _request
from zeta.acp import client as limits
from zeta.acp.client import ACPError
from zeta.acp.config import ACPAgentConfig
from zeta.acp.delegation import ACPDelegation
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.session import env_home
from zeta.core.store import ConversationStore
from zeta.protocol.types import TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tools.approval_gate import ApprovalGate
from zeta.tools.registry import ToolRegistry
from zeta.tui.app import TUIApp

FAKE = Path(__file__).parent / "fixtures" / "acp_agent.py"
MARKER = "untrusted-wire-marker"
pytestmark = pytest.mark.asyncio
def _configure(command, args, **extra):
    home = env_home()
    home.mkdir(exist_ok=True)
    (home / "acp.json").write_text(json.dumps({"agents": {
        "fixture": {"command": command, "args": args},
        "disabled": {"command": command, "args": args, "enabled": False},
        **extra,
    }}))


def _configure_fake(scenario):
    _configure(sys.executable, [str(FAKE), scenario])


def _delegation_call():
    return ToolCall("outer", "delegate_acp", {"agent": "fixture", "task": "work"})


def _surface_backend():
    return FakeBackend([
        ScriptedTurn(tool_calls=[_delegation_call()]), ScriptedTurn([TextContent("done")]),
    ])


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
    fake = agent("normal")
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


async def test_commands_update_before_new_session_response(agent):
    fake = agent("early_commands")
    result = await fake.run()
    assert result.text == "hello world"
    assert result.ignored_updates == 1
    assert fake.methods() == ["initialize", "session/new", "session/prompt"]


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
    ("early_commands_mismatch", "acp_protocol", "invalid session id", None),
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
    if scenario == "early_commands_mismatch":
        assert fake.methods() == ["initialize", "session/new"]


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
        await fake.wait_for(lambda fake=fake: method in fake.methods() if method else bool(fake.trace()))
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

    async def permission(_, abort):
        entered.set()
        await asyncio.wait_for(abort.wait(), 10)
        settled.set()

    with pytest.raises(ACPError, match="^acp_protocol: duplicate active request$"):
        await fake.run(request_approval=permission, agent_name="fake", outer_call_id="outer")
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

    async def permission(_, abort):
        entered.set()
        await asyncio.wait_for(abort.wait(), 10)
        settled.set()

    task = asyncio.create_task(fake.run(request_approval=permission, agent_name="fake", outer_call_id="outer"))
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
    fake = agent("normal")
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


@pytest.mark.parametrize(("mode", "answer", "failure", "durable"), [
    ("plain", "allow", None, "allow"),
    ("plain", "deny", None, "deny"),
    ("no_allow_once", "allow", None, "allow"),
    ("no_reject_once", "deny", None, "deny"),
    ("history", "deny", None, "deny"),
    ("no_details", "deny", None, "deny"),
    ("large_string", None, "acp_limit", None),
    ("large_total", None, "acp_limit", None),
    ("large_count", None, "acp_limit", None),
    ("bad_kind", None, "acp_protocol", None),
    ("duplicate_option", None, "acp_protocol", None),
    ("empty_options", None, "acp_protocol", None),
    ("empty_call", None, "acp_protocol", None),
    ("wrong_session", None, "acp_protocol", None),
    ("late", None, "acp_protocol", None),
    ("repeat", "deny", "acp_protocol", "deny"),
    ("duplicate", None, "acp_protocol", "abort"),
    ("cancel", None, "cancelled", "abort"),
    ("cancel", "deny", "cancelled", "deny"),
    ("post_cancel", None, "cancelled", "abort"),
    ("timeout", None, "acp_timeout", "abort"),
    ("read", None, "cancelled", None),
    ("persist", None, "acp_protocol", "abort"),
    ("start", None, "acp_protocol", "abort"),
    ("end", "allow", "acp_protocol", "allow"),
])
async def test_acp_durable_permission(agent, mode, answer, failure, durable, tmp_path, monkeypatch):
    fake = agent(f"approval_{mode}")
    store = ConversationStore(tmp_path / "store")
    policy = ApprovalPolicy(store=store, default="allow", always_allow=["acp_permission"])
    gate = ApprovalGate(policy, lambda *_: pytest.fail("external approvals must not run hooks"))
    pending = asyncio.Event()
    lifecycle = []
    progress = []
    request_id = "outer:acp-permission:1"

    def publish(event):
        lifecycle.append(event)
        if event == "approval_start":
            if mode == "duplicate":
                pid, = (e["pid"] for e in fake.trace() if "pid" in e)
                os.kill(pid, signal.SIGUSR1)
            pending.set()
        if mode == event.removeprefix("approval_"):
            raise OSError("publication failed")

    def append_then_fail(*args, **kwargs):
        append(*args, **kwargs)
        raise OSError("store publish failed after commit")

    entered = asyncio.Event()
    aborting = asyncio.Event()
    read = store.approval_state

    async def hold_read(key):
        if not entered.is_set():
            entered.set()
            await asyncio.wait_for(aborting.wait(), 10)
        return await read(key)

    if mode == "read":
        monkeypatch.setattr(store, "approval_state", hold_read)
    if mode == "timeout":
        monkeypatch.setattr(limits, "PROMPT_SECONDS", 0.5)
    append = store.append_message_with_approval_requests
    if mode == "persist":
        monkeypatch.setattr(store, "append_message_with_approval_requests", append_then_fail)

    async def approve(call, abort):
        nonlocal aborting
        aborting = abort
        return await gate.request_external_approval(call, abort, publish)

    task = asyncio.create_task(fake.run(
        request_approval=approve, agent_name="configured-agent", outer_call_id="outer",
        publish=lambda text, _: progress.append(text),
    ))
    try:
        if mode == "read":
            await asyncio.wait_for(entered.wait(), 10)
            task.cancel()
        elif answer or failure == "cancelled":
            await asyncio.wait_for(pending.wait(), 10)
            request, = policy.pending_requests_for_display_now()
            assert request.request_id == request_id
            assert request.tool_call.name == "acp_permission"
            facts = request.tool_call.arguments
            assert facts["agent"] == "configured-agent" and facts["kind"] == "read"
            assert facts["tool_call_id"] == "operation"
            assert facts["title"] == r"read \u{1b}\u{202e}\u{200b}\u{e0041} input"
            assert facts["content"] == [{"type": "text", "text": "read this file"}]
            assert MARKER not in str(facts)
            assert not [f for f in fake.frames() if f.get("id") == 19]
            if mode == "history":
                assert any("[tool] prior title delete /prior/path" in text for text in progress)
                assert "/prior/path" not in str(facts)
            if mode == "no_details":
                assert facts["warning"] == "operation details not supplied by agent"
            else:
                assert facts["locations"][0]["path"].endswith("input.txt")
            with pytest.raises(ValueError):
                policy.remember_allow(request)
            if answer:
                assert policy.resolve(request_id, answer)
            if failure == "cancelled":
                task.cancel()
        if failure == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 15)
        elif failure:
            with pytest.raises(ACPError) as exc:
                await asyncio.wait_for(task, 15)
            assert exc.value.kind == failure
        else:
            assert (await asyncio.wait_for(task, 15)).stop_reason == "end_turn"
        assert not policy.pending_requests_for_display_now()
        assert not policy.session_allow
        resolution = await store.approval_resolution(request_id)
        assert (resolution and resolution["decision"]) == durable
        assert lifecycle.count("approval_start") == lifecycle.count("approval_end") == (
            1 if durable and mode != "persist" else 0
        )
        replies = [f["result"]["outcome"] for f in fake.frames() if f.get("id") == 19 and "result" in f]
        selected = f"{answer if answer == 'allow' else 'reject'}_once"
        expected = []
        if answer and mode not in {"no_allow_once", "no_reject_once", "end"}:
            expected.append({"outcome": "selected", "optionId": selected})
        if mode != "bad_kind" and (not expected or mode == "repeat"):
            expected.append({"outcome": "cancelled"})
        if mode == "post_cancel":
            expected.append({"outcome": "cancelled"})
        assert replies == expected
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 15)
        store.close()


async def test_acp_approval_visible_and_answerable_in_serve(agent, tmp_path):
    fake = agent("approval_surface")
    _configure_fake("approval_surface")
    backend = _surface_backend()
    server = ZetaServer(
        home=env_home(), cwd=fake.cwd, socket_path=short_socket_path(tmp_path), provider="codex",
        cli_yolo=False, backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        outer = await _event(reader, "approval_request")
        assert outer["tool_call"]["arguments"] == _delegation_call().arguments
        assert not fake.trace(), "the fixture must start only after outer approval"
        await _request(reader, writer, 4, "approve", {"request_id": outer["request_id"]})
        start = await _event(reader, "tool_start")
        assert start["tool_call"]["name"] == "delegate_acp"
        thought = await _event(reader, "tool_output")
        assert thought["output"] == "[thought] checking fixture\n"
        assert thought["data"] == {"source": "acp", "agent": "fixture", "stream": "stderr"}
        output = await _event(reader, "tool_output")
        assert output["output"] == "fixture progress"
        assert output["data"] == {"source": "acp", "agent": "fixture", "stream": "stdout"}
        pending = await _event(reader, "approval_request")
        assert pending["tool_call"]["name"] == "acp_permission" and not pending["delegated"]
        assert pending["tool_call"]["arguments"]["locations"][0]["path"].endswith("input.txt")
        assert MARKER not in json.dumps(pending)
        key = {"request_id": pending["request_id"]}
        frames = await _request(reader, writer, 5, "approve", {**key, "scope": "always_tool"})
        assert frames[-1]["error"]["code"] == -32602
        frames = await _request(reader, writer, 6, "approve", key)
        assert frames[-1]["result"]["decision"] == "approve"
        frames += await _frames_until_event(reader, "tool_end")
        events = [frame["params"] for frame in frames if frame.get("method") == "event"]
        resolved, = [event for event in events if event.get("request_id") == pending["request_id"]]
        assert resolved["event"] == "approval_end" and resolved["data"]["decision"] == "allow"
        assert events[-1]["tool_result"]["content"] == "fixture progress"
        assert events[-1]["tool_call"]["id"] == start["tool_call"]["id"]
    finally:
        await close_serve(server, writer)


async def test_acp_approval_renders_complete_pending_tui_card(agent, tmp_path):
    fake = agent("approval_surface")
    _configure_fake("approval_surface")
    store = ConversationStore(tmp_path / "store", cwd=fake.cwd)
    policy = ApprovalPolicy(store=store, default="allow", always_allow=["acp_permission"])
    output = StringIO()
    app = TUIApp(
        AgentLoop(_surface_backend(), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=env_home(),
        approval_policy=policy, console=Console(file=output, force_terminal=False, width=80),
    )
    async with owned_app(app) as owner:
        # test-contract: seam drive the composer turn and its real transcript presenter
        app._presenter._full_screen_active = lambda: True
        task = asyncio.create_task(app._consume_turn("delegate"))
        owner.task(task)
        await fake.wait_for(lambda: "allow acp_permission?" in output.getvalue())
        request, = app.pending_approvals
        card = output.getvalue()
        transcript = app._transcript.render(80)
        assert "external acp: fixture" in transcript and "fixture progress" in transcript
        assert "fixture" in card and "input.txt" in card
        assert "subagent" not in card and "/always" not in card and MARKER not in card
        await app.resolve_local_approval(ApprovalDecision.DENY, str(request.key))
        await asyncio.wait_for(task, 15)
        assert not app.pending_approvals
        assert [f["result"]["outcome"] for f in fake.frames() if f.get("id") == 19] == [
            {"outcome": "selected", "optionId": "reject_once"},
        ]


async def test_new_process_asks_again_after_durable_allow(agent, tmp_path):
    store = ConversationStore(tmp_path / "store")
    policy = ApprovalPolicy(store=store, default="allow")
    gate = ApprovalGate(policy, None)
    try:
        for name, answer, option in (("first", "allow", "allow_once"), ("second", "deny", "reject_once")):
            fake = agent("approval_plain", name)
            seen = []

            async def approve(call, abort, *, seen=seen, answer=answer):
                def publish(event):
                    if event == "approval_start":
                        request, = policy.pending_requests_for_display_now()
                        seen.append(request.request_id)
                        assert policy.resolve(request.key, answer)

                return await gate.request_external_approval(call, abort, publish)

            await fake.run(request_approval=approve, agent_name="configured-agent", outer_call_id=name)
            assert seen == [f"{name}:acp-permission:1"]
            reply, = (f for f in fake.frames() if f.get("id") == 19)
            assert reply["result"]["outcome"] == {"outcome": "selected", "optionId": option}
        assert not await policy.pending_requests()
    finally:
        store.close()


async def test_packaged_acp_schema_and_outside_input(agent):
    fake = agent("normal")
    _configure_fake("normal")
    registry = ToolRegistry(fake.cwd, skill_catalog=SkillCatalog.empty())
    try:
        schema = next(s["parameters"] for s in registry.schemas if s["name"] == "delegate_acp")
        assert schema == {
            "type": "object", "additionalProperties": False, "required": ["agent", "task"],
            "properties": {
                "agent": {"type": "string", "enum": ["fixture"]},
                "task": {"type": "string", "minLength": 1, "maxLength": 100000},
            },
        }
        call = _delegation_call()
        for overrides in ({"agent": "disabled"}, {"agent": "unknown"}, {"agent": 1},
                          {"cwd": str(fake.cwd)}, {"task": ""}, {"task": "x" * 100_001}):
            result = await registry.execute(ToolCall(call.id, call.name, {**call.arguments, **overrides}))
            assert result["structuredContent"]["error"]["kind"] == "invalid_arguments"
        assert not fake.trace()
        # Config edits cannot alter a running registry's selected executable.
        _configure("/does/not/exist", [])
        result = await registry.execute(call)
        assert result["content"][0]["text"] == "hello work"
        assert result["structuredContent"] == {
            "agent": "fixture", "protocol_version": 1, "stop_reason": "end_turn", "progress_truncated": False,
        }
        assert fake.trace()[0]["cwd"] == str(fake.cwd)
        assert fake.frames()[1]["params"]["cwd"] == str(fake.cwd)
    finally:
        await registry.close()


@pytest.mark.parametrize("mode", ["missing", "disabled", "malformed"])
async def test_invalid_or_empty_home_disables_packaged_acp(tmp_path, monkeypatch, mode):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    if mode == "malformed":
        _configure(sys.executable, [], broken={"command": MARKER, "args": [], "other": True})
    if mode == "disabled":
        home.mkdir()
        (home / "acp.json").write_text('{"agents":{"fixture":{"command":"ignored","args":[],"enabled":false}}}')
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        assert not {"delegate_acp", "acp_permission"}.intersection(s["name"] for s in registry.schemas)
        assert "agent" in registry.registered_names
        notice, = registry.tool_load_notices
        assert "delegate_acp disabled" in notice and MARKER not in notice
    finally:
        await registry.close()


@pytest.mark.parametrize(("scenario", "method"), [
    ("before_initialize", None), ("prompt", "session/prompt"),
    ("approval_cancel", "permission"), ("close", "session/close"),
])
async def test_packaged_acp_close_joins_only_the_calling_clone(agent, tmp_path, scenario, method):
    first = agent(scenario)
    other_scenario = "prompt" if scenario == "close" else scenario
    second = agent(other_scenario, name="other")
    _configure(sys.executable, [str(FAKE), scenario], other={
        "command": sys.executable, "args": [str(FAKE), other_scenario],
    })
    parent = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    stores = [ConversationStore(tmp_path / f"store-{i}", cwd=f.cwd) for i, f in enumerate((first, second))]
    clones = [parent.clone_for_session(store, cwd=store.cwd) for store in stores]
    policies = [ApprovalPolicy(store=store, default="allow") for store in stores]
    for clone, policy in zip(clones, policies, strict=True):
        clone.set_approval_policy(policy)
    call = _delegation_call()
    other_call = ToolCall(call.id, call.name, {**call.arguments, "agent": "other"})
    tasks = [asyncio.create_task(clone.execute(c)) for clone, c in zip(clones, (call, other_call), strict=True)]
    try:
        if method == "permission":
            await first.wait_for(lambda: all(p.pending_requests_for_display_now() for p in policies))
        else:
            for fake in (first, second):
                ready = "session/prompt" if fake is second and scenario == "close" else method
                await fake.wait_for(lambda fake=fake, ready=ready: ready in fake.methods() if ready else bool(fake.trace()))
        await asyncio.wait_for(asyncio.gather(clones[0].close(), clones[0].close()), 15)
        first_pid = first.trace()[0]["pid"]
        with pytest.raises(ProcessLookupError):
            os.killpg(first_pid, 0)
        os.killpg(second.trace()[0]["pid"], 0)
        assert not tasks[1].done()
        assert not policies[0].pending_requests_for_display_now()
        if method == "permission":
            assert (await stores[0].approval_resolution("outer:acp-permission:1"))["decision"] == "abort"
        result = await asyncio.wait_for(tasks[0], 15)
        assert result["structuredContent"]["error"]["kind"] == "acp_canceled"
    finally:
        await asyncio.wait_for(asyncio.gather(*(c.close() for c in clones)), 15)
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 15)
        await parent.close()
        for store in stores:
            store.close()


async def test_packaged_acp_result_spills_and_auth_error_is_bounded(agent, tmp_path):
    fake = agent("progress")
    _configure_fake("progress")
    store = ConversationStore(tmp_path / "spill-store", cwd=fake.cwd)
    registry = ToolRegistry(fake.cwd, session_store=store, max_output_chars=200, skill_catalog=SkillCatalog.empty())
    try:
        result = await registry.execute(_delegation_call(), _stream_sink=lambda _: None)
        block, = result["content"]
        assert block["truncated"] and len(block["text"]) <= 200
        assert Path(block["spill_path"]).read_text() == "é" * (180 << 10) + "secondhello work"
        assert result["structuredContent"]["progress_truncated"] is True
    finally:
        await registry.close()
        store.close()
    fake = agent("auth", name="auth")
    _configure_fake("auth")
    registry = ToolRegistry(fake.cwd, skill_catalog=SkillCatalog.empty())
    try:
        result = await registry.execute(_delegation_call())
        error = result["structuredContent"]["error"]
        assert error["kind"] == "acp_auth_required" and "outside zeta" in error["message"]
        assert MARKER not in json.dumps(result)
        assert "authenticate" not in fake.methods()
    finally:
        await registry.close()
