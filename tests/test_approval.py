import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random
from threading import Event, get_ident
from typing import Any

import pytest

from tests.support.approval_seed import seed_approval_request
from tests.support.branch_reads import branch_messages, resident_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta.core import approval
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalRule,
    BashApprovalBatch,
    parse_approval_rule,
)
from zeta.core.approval import _bash as approval_bash
from zeta.core.store import ConversationIntegrityError, ConversationStore
from zeta.core.tool_dispatch import ToolBatchOutcome, dispatch_tool_calls
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop.agent import _validated_tool_result
from zeta.skills import SkillCatalog
from zeta.tools import ToolAbortSignal, ToolRegistry
from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability
from zeta.tools.approval_gate import ApprovalGate


async def collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


# test-contract: seam no public approval-start readiness event
def _approval_started_sink(started: asyncio.Event) -> Callable[[str], None]:
    def publish(state: str) -> None:
        if state == "approval_start":
            started.set()

    return publish


def _capability(
    tool: str,
    arguments: dict[str, object],
    *,
    subject: str | None = None,
) -> ResolvedCapability:
    subjects = {
        "bash": "command",
        "read": "path",
        "write": "path",
        "edit": "path",
        "fetch": "url",
        "websearch": "query",
        "echo": "text",
        "permitted": "value",
    }
    subject_field = subject or subjects.get(tool)
    return ResolvedCapability(
        tool,
        None,
        True,
        subject_field,
        None if subject_field is None else arguments.get(subject_field),
        ApprovalBinding.PATH if subject_field == "path" else ApprovalBinding.NONE,
        None,
    )


def test_abort_generation_registry_is_monotonic_and_sticky() -> None:
    registry = AbortGenerationRegistry()
    first = registry.new_generation()
    second = registry.new_generation()

    assert (first.generation, second.generation) == (1, 2)
    first.abort()
    first.abort()

    assert first.is_set()
    assert not second.is_set()


@pytest.mark.asyncio
async def test_approval_gate_is_directly_testable(tmp_path: Path) -> None:
    called = False

    def hook(name: str, arguments: dict[str, object]) -> bool:
        nonlocal called
        del name, arguments
        called = True
        return True

    gate = ApprovalGate(
        ApprovalPolicy(always_deny={"danger"}, store=ConversationStore(tmp_path)),
        hook,
    )
    signal = AbortGenerationRegistry().new_generation()
    call = ToolCall("gate-call", "danger", {})

    outcome = await gate.run(
        call,
        {},
        signal,
        lambda current: current,
        capability=_capability("danger", {}),
    )

    assert outcome.result == ToolResult(call.id, "tool execution denied", True)
    assert outcome.signal is signal
    assert not called


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_during", ["evaluation", "write"])
async def test_an_abort_during_the_always_recheck_never_runs_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, abort_during: str,
) -> None:
    # ZETA-491: call-2's row is stored with its reply; an /always answer to call-1
    # then covers it. An abort while that re-check runs must cancel call-2.
    store = ConversationStore(tmp_path)
    try:
        await _abort_during_recheck(store, monkeypatch, abort_during)
    finally:
        store.close()


async def _abort_during_recheck(
    store: ConversationStore, monkeypatch: pytest.MonkeyPatch, abort_during: str,
) -> None:
    policy = ApprovalPolicy(default="ask", store=store)
    call = ToolCall("call-2", "echo", {"text": "second"})
    capability = _capability("echo", {"text": "second"})
    assert await policy.prepare(call, capability=capability) is not None
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    policy.remember_allow(ApprovalRequest("call-1", ToolCall("call-1", "echo", {"text": "first"})))
    registry = AbortGenerationRegistry()
    signal = registry.new_generation()
    if abort_during == "evaluation":
        evaluate = policy._evaluate_now

        async def abort_while_evaluating(*args: Any, **kwargs: Any) -> Any:
            authorization = await evaluate(*args, **kwargs)
            signal.abort()
            return authorization

        # test-contract: seam the abort lands in the re-check's evaluation hop
        monkeypatch.setattr(policy, "_evaluate_now", abort_while_evaluating)
    else:
        resolve = store.resolve_approval_async

        async def abort_while_writing(*args: Any, **kwargs: Any) -> Any:
            resolved = await resolve(*args, **kwargs)
            signal.abort()
            return resolved

        monkeypatch.setattr(store, "resolve_approval_async", abort_while_writing)

    outcome = await await_or_fail(
        ApprovalGate(policy, hook=None).authorize(
            call, signal, lambda _aborted: registry.new_generation(), capability=capability,
        ),
        what="the re-checked call's authorization",
    )

    assert outcome.result == approval.canceled_result(call.id), (
        f"a call ran after an abort that landed during the re-check {abort_during}"
    )
    if abort_during == "evaluation":
        assert store.approval_state_now(call.id)[1] != "allow", (
            "an abort before the write still stored an allow for the aborted call"
        )


@pytest.mark.parametrize("tier", ["deny", "ask", "allow"])
async def test_exempt_bash_batch_deny_matching_runs_off_loop(tier, monkeypatch):
    loop_thread = get_ident()
    match_threads = []
    bash_subjects = approval_bash._bash_subjects

    def record_thread(command, *, restrictive):
        match_threads.append(get_ident())
        return bash_subjects(command, restrictive=restrictive)

    # test-contract: seam observe the thread without replacing shell matching
    monkeypatch.setattr(approval_bash, "_bash_subjects", record_thread)
    policy = ApprovalPolicy(
        default=ApprovalDecision.ASK,
        always_deny={"bash(echo deny)"},
        always_ask={"bash(echo ask)"},
        always_allow={"bash(echo allow)"},
    )
    commands = ("echo first", f"echo {tier}")
    arguments = {"command": "\n".join(commands)}
    call = ToolCall("exempt-bash", "bash", arguments)
    capability = replace(_capability("bash", arguments), subject_value=BashApprovalBatch(commands))
    gate = ApprovalGate(policy, hook=None)

    result = await gate.run(
        call, arguments, AbortGenerationRegistry().new_generation(), lambda current: current,
        skip_approval=True, capability=capability,
    )

    assert match_threads and loop_thread not in match_threads, "bash matching ran on the event loop or did not run"
    assert result.result == (ToolResult(call.id, "tool execution denied", True) if tier == "deny" else None)


@pytest.fixture(scope="module")
def approval_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("approval")


@pytest.mark.parametrize(
    ("commands", "expected"),
    [
        (("printf one", "printf two"), ApprovalDecision.ALLOW),
        (("printf one", "pwd"), ApprovalDecision.ASK),
        (("pwd", "false"), ApprovalDecision.DENY),
    ],
)
def test_bash_batch_approval_uses_most_restrictive_span(
    commands: tuple[str, ...], expected: ApprovalDecision,
) -> None:
    policy = ApprovalPolicy(
        always_allow={"bash(printf *)"}, always_ask={"bash(pwd)"},
        always_deny={"bash(false)"}, default=ApprovalDecision.ALLOW,
    )
    batch = replace(_capability("bash", {}), subject_value=BashApprovalBatch(commands))

    assert policy.decide(batch) == expected


def test_policy_rules_and_default_decision() -> None:
    policy = ApprovalPolicy(
        always_allow={"read"},
        always_deny={"delete"},
        default=ApprovalDecision.DENY,
    )

    assert policy.decide(_capability("read", {"path": "notes.md"})) is ApprovalDecision.ALLOW
    assert policy.decide(_capability("delete", {})) is ApprovalDecision.DENY
    assert policy.decide(_capability("other", {"value": 1})) is ApprovalDecision.DENY
    assert ApprovalPolicy(default="allow").decide(
        _capability("other", {})
    ) is ApprovalDecision.ALLOW


@pytest.mark.asyncio
async def test_durable_pending_request_is_re_emitted_and_resolves_after_restart(
    tmp_path: Path,
) -> None:
    call = ToolCall("call-1", "echo", {"value": "approved"})
    store = ConversationStore(tmp_path, session_id="session")
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    first_policy = ApprovalPolicy(default="ask")
    first_registry = ToolRegistry(
        tmp_path,
        approval_policy=first_policy,
        approval_store=store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    executed: list[str] = []

    async def echo(arguments: dict[str, str]) -> str:
        executed.append(arguments["value"])
        return arguments["value"]

    first_registry.register("echo", echo)
    approval_started = asyncio.Event()
    pending_task = asyncio.create_task(
        first_registry.execute(
            call,
            _lifecycle_sink=_approval_started_sink(approval_started),
        )
    )
    await asyncio.wait_for(approval_started.wait(), timeout=10)
    assert (await asyncio.wait_for(first_policy.pending_requests(), 10)) == [ApprovalRequest(call.id, call)]
    assert not pending_task.done()
    pending_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending_task, 10)

    restarted_store = ConversationStore(tmp_path, session_id="session")
    restarted_policy = ApprovalPolicy(default="ask", store=restarted_store)
    pending = (await asyncio.wait_for(restarted_policy.pending_requests(), 10))

    assert pending == [ApprovalRequest(call.id, call)]
    assert resident_entries(restarted_store)[-1].type == "message"
    assert resident_entries(restarted_store)[-1].data["approval_requests"]

    assert restarted_policy.approve(call.id)
    restarted_registry = ToolRegistry(
        tmp_path,
        approval_policy=restarted_policy,
        approval_store=restarted_store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    restarted_registry.register("echo", echo)
    result = await restarted_registry.execute(call)

    assert result["isError"] is False
    assert result["content"][0]["text"] == "approved"
    assert executed == ["approved"]
    assert (await asyncio.wait_for(restarted_policy.pending_requests(), 10)) == []


@pytest.mark.asyncio
async def test_ask_resolution_deny_returns_error_result(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(default="ask", store=store)
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        approval_store=store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    registry.register("echo", lambda arguments: "must not run")
    call = ToolCall("call-1", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    approval_started = asyncio.Event()
    task = asyncio.create_task(
        registry.execute(
            call,
            _lifecycle_sink=_approval_started_sink(approval_started),
        )
    )

    await asyncio.wait_for(approval_started.wait(), timeout=10)
    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == [ApprovalRequest(call.id, call)]
    assert not task.done()
    assert policy.deny(call.id)

    result = await asyncio.wait_for(task, 10)
    assert result["isError"] is True
    assert result["content"][0]["text"] == "tool execution denied"


@pytest.mark.asyncio
async def test_deny_returns_error_and_loop_continues(tmp_path: Path) -> None:
    call = ToolCall("call-1", "danger", {})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("danger", lambda arguments: "must not run")

    await collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            approval_policy=ApprovalPolicy(always_deny={"danger"}),
skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result == ToolResult(call.id, "tool execution denied", True)
    assert branch_messages(store)[-1].content[0].text == "done"


@pytest.mark.asyncio
async def test_abort_pending_request_cancels_and_closes_tool_call_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ToolCall("call-1", "step", {})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(default="ask")
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("step", lambda arguments: "ran")
    approval_published = asyncio.Event()
    append_with_approvals = store.append_message_with_approval_requests_async

    async def publish_approval(*args: object, **kwargs: object) -> object:
        result = await append_with_approvals(*args, **kwargs)
        approval_published.set()
        return result

    monkeypatch.setattr(
        store, "append_message_with_approval_requests_async", publish_approval
    )
    task = asyncio.create_task(
        collect(
            AgentLoop(
                backend,
                store,
                registry=registry,
                approval_policy=policy,
skill_catalog=SkillCatalog.empty(),
            ).run_turn("start", origin=MessageOrigin.USER)
        )
    )

    await asyncio.wait_for(approval_published.wait(), timeout=10)
    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == [ApprovalRequest(call.id, call)]
    assert not task.done()
    registry.abort()
    events = await asyncio.wait_for(task, timeout=10)

    results = [message.tool_result for message in branch_messages(store) if message.tool_result]
    assert results == [ToolResult(call.id, "tool execution canceled", True)]
    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
    assert events[-1].type.value == "agent_end"
    assert [message.role for message in branch_messages(store)] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL_RESULT,
        MessageRole.ASSISTANT,
    ]


@pytest.mark.asyncio
async def test_approval_and_pre_execution_hook_compose(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(always_allow={"echo"}, store=store)
    seen: list[str] = []

    def hook(name: str, arguments: dict[str, object]) -> bool:
        seen.append(name)
        return False

    registry = ToolRegistry(
        tmp_path,
        pre_execute_hook=hook,
        approval_policy=policy,
        approval_store=store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    registry.register("echo", lambda arguments: "ran")

    result = await registry.execute(ToolCall("call-1", "echo", {}))

    assert result["isError"] is True
    assert result["content"][0]["text"] == "tool execution denied by hook"
    assert seen == ["echo"]


@pytest.mark.asyncio
async def test_torn_request_write_does_not_leave_a_tool_call_or_start_event(
    approval_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ToolCall("call-1", "echo", {})
    store = ConversationStore(approval_root)
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    policy = ApprovalPolicy(default="ask", store=store)
    registry = ToolRegistry(approval_root, approval_policy=policy, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("echo", lambda arguments: "must not run")
    original_write = ConversationStore._write_line

    def torn_write(writer: ConversationStore, line: bytes) -> None:
        # The approval append runs on the store's off-loop durable writer.
        row = json.loads(line)
        if row.get("type") == "message" and row.get("data", {}).get(
            "approval_requests"
        ):
            with writer.path.open("ab") as handle:
                handle.write(b'{"seq":2,"id":"torn"')
                handle.flush()
            raise RuntimeError("simulated crash")
        original_write(writer, line)

    # test-contract: durability tear the request row on the off-loop writer
    monkeypatch.setattr(ConversationStore, "_write_line", torn_write)
    events: list[StreamEvent] = []
    with pytest.raises(RuntimeError, match="simulated crash"):
        async for event in AgentLoop(
            backend,
            store,
            registry=registry,
            approval_policy=policy,
skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER):
            events.append(event)

    restarted = ConversationStore(approval_root, session_id=store.session_id)
    assert not any(event.type is StreamEventType.TOOL_EXECUTION_START for event in events)
    assert all(
        not any(isinstance(block, ToolUseContent) for block in message.content)
        for message in branch_messages(restarted)
    )
    assert (await ApprovalPolicy(default="ask", store=restarted).pending_requests()) == []


def test_resolution_rejects_a_parent_outside_the_request_ancestry(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="invalid-resolution-parent")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    seed_approval_request(
        store,
        "call-1",
        ToolCall("call-1", "echo", {}),
        parent_id=root.id,
    )

    with pytest.raises(ConversationIntegrityError, match="parent"):
        store.append_approval_resolution(
            "call-1",
            "allow",
            parent_id=root.id,
        )

    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert not any(
        entry.type == "approval_resolution" for entry in resident_entries(reopened)
    )


def test_approval_resolution_reason_is_bounded_and_abort_only(approval_root: Path) -> None:
    store = ConversationStore(approval_root, session_id="reason")
    call = ToolCall("reason-call", "echo", {})
    seed_approval_request(store, call.id, call)
    store.append_approval_resolution(call.id, "abort", reason="controller_disconnected")
    assert resident_entries(store)[-1].data["reason"] == "controller_disconnected"
    with pytest.raises(ValueError):
        store.append_approval_resolution(call.id, "allow", reason="turn_canceled")


def test_unknown_approval_resolution_reason_is_rejected(approval_root: Path) -> None:
    store = ConversationStore(approval_root, session_id="unknown-reason")
    call = ToolCall("unknown-reason-call", "echo", {})
    seed_approval_request(store, call.id, call)
    with pytest.raises(ValueError):
        store.append_approval_resolution(call.id, "abort", reason="not-a-reason")


def test_two_stores_do_not_abort_a_request_before_atomic_anchor_append(
    approval_root: Path,
) -> None:
    store_a = ConversationStore(approval_root, session_id="cross-store-race")
    store_b = ConversationStore(approval_root, session_id="cross-store-race")
    root = store_a.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call = ToolCall("cross-store-call", "echo", {})
    original_append = store_a.append_message_with_approval_requests
    started = Event()
    release = Event()

    def delayed_append(*args: object, **kwargs: object):
        started.set()
        assert release.wait(timeout=1)
        return original_append(*args, **kwargs)

    store_a.append_message_with_approval_requests = delayed_append  # type: ignore[method-assign]
    with ThreadPoolExecutor(max_workers=1) as executor:
        append_task = executor.submit(
            store_a.append_message_with_approval_requests,
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            [(call.id, call)],
            parent_id=root.id,
        )
        assert started.wait(timeout=1)
        assert not store_b.resolve_approval(call.id, "abort")
        release.set()
        append_task.result(timeout=1)

    assert asyncio.run(store_a.approval_state(call.id)) == asyncio.run(
        store_b.approval_state(call.id)
    )
    assert asyncio.run(store_a.approval_state(call.id)) == (call, None)


def test_two_stores_dedupe_concurrent_duplicate_request_append(
    approval_root: Path,
) -> None:
    session_id = "cross-store-duplicate"
    store_a = ConversationStore(approval_root, session_id=session_id)
    root = store_a.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    store_b = ConversationStore(approval_root, session_id=session_id)
    call = ToolCall("duplicate-call", "echo", {})

    def append(store: ConversationStore) -> object:
        return store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            [(call.id, call)],
            parent_id=root.id,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        entries = list(executor.map(append, (store_a, store_b)))

    reopened = ConversationStore(approval_root, session_id=session_id)
    assert entries[0].id == entries[1].id
    assert asyncio.run(reopened.approval_state(call.id)) == (call, None)


@pytest.mark.asyncio
async def test_early_exit_paths_close_pending_requests(approval_root: Path) -> None:
    cases = ("unknown", "invalid", "pre-aborted")
    for case in cases:
        store = ConversationStore(approval_root, session_id=f"early-{case}")
        policy = ApprovalPolicy(default="ask", store=store)
        call = ToolCall(f"{case}-call", "echo", {})
        store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            [(call.id, call)],
        )
        signal = ToolAbortSignal()
        registry = ToolRegistry(
            approval_root,
            approval_policy=policy,
            approval_store=store,
            abort_signal=signal,
            register_builtin=False,
skill_catalog=SkillCatalog.empty(),
        )
        if case == "invalid":
            registry.register(
                "echo",
                lambda arguments: "must not run",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
            )
        if case == "pre-aborted":
            signal.abort()

        result = await registry.execute(call)

        assert result["isError"] is True
        assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
        assert (await asyncio.wait_for(store.approval_state(call.id), 10))[1] == "abort"


@pytest.mark.asyncio
async def test_abort_race_honors_an_approval_that_wins_atomically(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="abort-race")
    call = ToolCall("race-call", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(default="ask", store=store)
    signal = ToolAbortSignal()
    registry = ToolRegistry(
        approval_root,
        approval_policy=policy,
        approval_store=store,
        abort_signal=signal,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    executed: list[str] = []

    async def echo(arguments: dict[str, object], abort_signal: ToolAbortSignal) -> str:
        assert not abort_signal.is_set()
        executed.append("ran")
        return "ran"

    registry.register("echo", echo)
    original_resolve = store.resolve_approval

    def approve_when_abort_resolves(request_id: str, decision: str) -> bool:
        if decision == "abort":
            assert original_resolve(request_id, "allow")
            return False
        return original_resolve(request_id, decision)

    store.resolve_approval = approve_when_abort_resolves  # type: ignore[method-assign]
    approval_started = asyncio.Event()
    task = asyncio.create_task(
        registry.execute(
            call,
            _lifecycle_sink=_approval_started_sink(approval_started),
        )
    )
    await asyncio.wait_for(approval_started.wait(), timeout=10)
    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == [ApprovalRequest(call.id, call)]
    assert not task.done()
    signal.abort()

    result = await asyncio.wait_for(task, timeout=10)
    assert result["isError"] is False
    assert result["content"][0]["text"] == "ran"
    assert (await asyncio.wait_for(store.approval_state(call.id), 10))[1] == "allow"
    assert executed == ["ran"]


@pytest.mark.asyncio
async def test_second_abort_reaches_handler_after_approval_wins(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="second-abort")
    call = ToolCall("second-abort-call", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(default="ask", store=store)
    registry = ToolRegistry(
        approval_root,
        approval_policy=policy,
        approval_store=store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    started = asyncio.Event()
    observed_cancellation = asyncio.Event()

    async def echo(
        arguments: dict[str, object],
        abort_signal: ToolAbortSignal,
    ) -> str:
        del arguments
        started.set()
        await asyncio.wait_for(abort_signal.wait(), 10)
        observed_cancellation.set()
        return "canceled"

    registry.register("echo", echo)
    original_resolve = store.resolve_approval

    def approve_when_abort_resolves(request_id: str, decision: str) -> bool:
        if decision == "abort":
            assert original_resolve(request_id, "allow")
            return False
        return original_resolve(request_id, decision)

    store.resolve_approval = approve_when_abort_resolves  # type: ignore[method-assign]
    approval_started = asyncio.Event()
    task = asyncio.create_task(
        registry.execute(
            call,
            _lifecycle_sink=_approval_started_sink(approval_started),
        )
    )
    await asyncio.wait_for(approval_started.wait(), timeout=10)
    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == [ApprovalRequest(call.id, call)]
    assert not task.done()
    registry.abort()
    await asyncio.wait_for(started.wait(), timeout=10)
    assert not task.done()

    registry.abort()

    result = await asyncio.wait_for(task, timeout=10)
    assert result["isError"] is False
    assert result["content"][0]["text"] == "canceled"
    assert observed_cancellation.is_set()
    assert (await asyncio.wait_for(store.approval_state(call.id), 10))[1] == "allow"


@pytest.mark.asyncio
async def test_pre_aborted_approved_call_accepts_a_second_abort(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="pre-aborted-approved")
    call = ToolCall("pre-aborted-approved-call", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(default="ask", store=store)
    assert policy.approve(call.id)
    signal = ToolAbortSignal()
    signal.abort()
    registry = ToolRegistry(
        approval_root,
        approval_policy=policy,
        approval_store=store,
        abort_signal=signal,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    started = asyncio.Event()
    canceled = asyncio.Event()

    async def echo(
        arguments: dict[str, object],
        abort_signal: ToolAbortSignal,
    ) -> str:
        del arguments
        started.set()
        await abort_signal.wait()
        canceled.set()
        return "canceled"

    registry.register("echo", echo)
    task = asyncio.create_task(registry.execute(call))
    await asyncio.wait_for(started.wait(), timeout=1)
    assert not task.done()

    registry.abort()

    result = await asyncio.wait_for(task, timeout=1)
    assert result["isError"] is False
    assert result["content"][0]["text"] == "canceled"
    assert canceled.is_set()


@pytest.mark.asyncio
async def test_parallel_pre_aborted_approved_calls_share_one_abort_generation(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="parallel-pre-aborted")
    calls = [
        ToolCall("parallel-approved-a", "echo", {"call_id": "parallel-approved-a"}),
        ToolCall("parallel-approved-b", "echo", {"call_id": "parallel-approved-b"}),
    ]
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [*(ToolUseContent(call) for call in calls)]),
        [(call.id, call) for call in calls],
    )
    policy = ApprovalPolicy(default="ask", store=store)
    assert all(policy.approve(call.id) for call in calls)
    signal = ToolAbortSignal()
    signal.abort()
    registry = ToolRegistry(
        approval_root,
        approval_policy=policy,
        approval_store=store,
        abort_signal=signal,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    started = asyncio.Event()
    started_count = 0
    canceled: set[str] = set()

    async def echo(
        arguments: dict[str, object],
        abort_signal: ToolAbortSignal,
    ) -> str:
        nonlocal started_count
        call_id = str(arguments["call_id"])
        started_count += 1
        if started_count == len(calls):
            started.set()
        await asyncio.wait_for(abort_signal.wait(), 10)
        canceled.add(call_id)
        return "canceled"

    registry.register("echo", echo, parallel_safe=True)
    loop = AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )
    task = asyncio.create_task(
        collect(dispatch_tool_calls(ToolBatchOutcome(loop, calls, _validated_tool_result)))
    )
    await asyncio.wait_for(started.wait(), timeout=1)

    registry.abort()

    events = await asyncio.wait_for(task, timeout=1)
    results = [
        event.tool_result
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END
    ]
    assert [result.content for result in results if result is not None] == [
        "canceled",
        "canceled",
    ]
    assert all(result is not None and not result.is_error for result in results)
    assert canceled == {call.id for call in calls}


@pytest.mark.asyncio
async def test_parallel_pending_approval_abort_wakes_every_waiter(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="parallel-pending-abort")
    calls = [
        ToolCall("pending-parallel-a", "echo", {}),
        ToolCall("pending-parallel-b", "echo", {}),
    ]
    policy = ApprovalPolicy(default="ask", store=store)
    registry = ToolRegistry(
        approval_root,
        approval_policy=policy,
        approval_store=store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register("echo", lambda arguments: "must not run", parallel_safe=True)
    loop = AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )
    try:

        event_stream = dispatch_tool_calls(ToolBatchOutcome(loop, calls, _validated_tool_result))
        approval_events = [await anext(event_stream), await anext(event_stream)]
        assert {event.tool_call.id for event in approval_events if event.tool_call} == {
            call.id for call in calls
        }
        assert all(
            event.type is StreamEventType.TOOL_APPROVAL_START
            for event in approval_events
        )
        assert {request.request_id for request in (await asyncio.wait_for(policy.pending_requests(), 10))} == {
            call.id for call in calls
        }

        registry.abort()

        events = approval_events + await asyncio.wait_for(collect(event_stream), timeout=10)
        results = [
            event.tool_result
            for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END
        ]
        assert [result.content for result in results if result is not None] == [
            "tool execution canceled",
            "tool execution canceled",
        ]
        assert all(result is not None and result.is_error for result in results)
        assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_pending_request_wins_over_policy_change_after_restart(
    approval_root: Path,
) -> None:
    call = ToolCall("call-1", "echo", {})
    first_store = ConversationStore(approval_root, session_id="session")
    first_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )

    restarted_store = ConversationStore(approval_root, session_id="session")
    changed_policy = ApprovalPolicy(always_allow={"echo"}, store=restarted_store)
    registry = ToolRegistry(
        approval_root,
        approval_policy=changed_policy,
        approval_store=restarted_store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    executed: list[bool] = []
    registry.register("echo", lambda arguments: executed.append(True) or "ran")
    approval_claimed = asyncio.Event()
    task = asyncio.create_task(registry.execute(
        call, _lifecycle_sink=_approval_started_sink(approval_claimed),
    ))

    await asyncio.wait_for(approval_claimed.wait(), timeout=10)
    assert not task.done()
    assert executed == []
    assert (await asyncio.wait_for(changed_policy.pending_requests(), 10))

    assert changed_policy.approve(call.id)
    result = await asyncio.wait_for(task, timeout=10)
    assert result["isError"] is False
    assert result["content"][0]["text"] == "ran"
    assert executed == [True]


def test_abandoned_branch_approval_does_not_leak_into_active_branch(
    approval_root: Path,
) -> None:
    call = ToolCall("dead-call", "echo", {})
    store = ConversationStore(approval_root)
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    seed_approval_request(store, call.id, call, parent_id=root.id)
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("active")]), parent_id=root.id)

    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert asyncio.run(reopened.pending_approval_page()).items == ()
    assert asyncio.run(
        ApprovalPolicy(default="ask", store=reopened).pending_requests()
    ) == []


def test_append_superset_preserves_all_approval_requests(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-superset")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call_a = ToolCall("superset-a", "echo", {})
    call_b = ToolCall("superset-b", "echo", {})
    first = store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call_a)]),
        [(call_a.id, call_a)],
        parent_id=root.id,
    )

    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call_a), ToolUseContent(call_b)]),
        [(call_a.id, call_a), (call_b.id, call_b)],
        parent_id=first.id,
    )

    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert {
        rid for rid, _ in asyncio.run(reopened.pending_approval_page()).items
    } == {call_a.id, call_b.id}


def test_same_parent_superset_keeps_the_prior_request(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-same-parent")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call_a = ToolCall("same-parent-a", "echo", {})
    call_b = ToolCall("same-parent-b", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call_a)]),
        [(call_a.id, call_a)],
        parent_id=root.id,
    )

    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call_a), ToolUseContent(call_b)]),
        [(call_a.id, call_a), (call_b.id, call_b)],
        parent_id=root.id,
    )

    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert {
        rid for rid, _ in asyncio.run(reopened.pending_approval_page()).items
    } == {call_a.id, call_b.id}


def test_append_uses_the_target_parent_branch(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-target-branch")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call_a = ToolCall("target-a", "echo", {})
    call_b = ToolCall("target-b", "echo", {})
    target = seed_approval_request(store, call_a.id, call_a, parent_id=root.id)
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("active")]),
        parent_id=root.id,
    )

    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call_a), ToolUseContent(call_b)]),
        [(call_a.id, call_a), (call_b.id, call_b)],
        parent_id=target.id,
    )

    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert {
        rid for rid, _ in asyncio.run(reopened.pending_approval_page()).items
    } == {call_a.id, call_b.id}


def test_append_target_parent_ignores_active_child_requests(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-active-ancestor")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call = ToolCall("active-ancestor-call", "echo", {})
    target = store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("target")]),
        parent_id=root.id,
    )
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
        parent_id=target.id,
    )

    sibling = store.append_message_with_approval_requests(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("retry"), ToolUseContent(call)],
        ),
        [(call.id, call)],
        parent_id=target.id,
    )

    assert sibling.data["approval_requests"]
    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert {
        rid for rid, _ in asyncio.run(reopened.pending_approval_page()).items
    } == {call.id}


def test_abandoned_exact_sibling_is_not_deduped(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-exact-sibling")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call = ToolCall("exact-sibling-call", "echo", {})
    abandoned = seed_approval_request(store, call.id, call, parent_id=root.id)
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("active")]),
        parent_id=root.id,
    )

    current = seed_approval_request(store, call.id, call, parent_id=root.id)

    assert current.id != abandoned.id
    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert asyncio.run(reopened.approval_state(call.id)) == (call, None)


def test_off_branch_duplicate_request_is_not_reused(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-off-branch")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call = ToolCall("off-branch-call", "echo", {})
    abandoned = seed_approval_request(store, call.id, call, parent_id=root.id)
    active = store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("active")]),
        parent_id=root.id,
    )

    current = seed_approval_request(store, call.id, call, parent_id=active.id)

    assert current.id != abandoned.id
    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert asyncio.run(reopened.approval_state(call.id)) == (call, None)


def test_rewound_resolution_reopens_with_active_branch_scope(
    approval_root: Path,
) -> None:
    store = ConversationStore(approval_root, session_id="approval-rewind")
    root = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    call = ToolCall("rewound-call", "echo", {})
    request = seed_approval_request(store, call.id, call, parent_id=root.id)
    store.append_approval_resolution(call.id, "allow", parent_id=request.id)
    rewind = store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("rewound")]),
        parent_id=request.id,
    )

    store.append_approval_resolution(call.id, "deny", parent_id=rewind.id)

    reopened = ConversationStore(approval_root, session_id=store.session_id)
    assert asyncio.run(reopened.approval_state(call.id)) == (call, "deny")


def test_concurrent_approval_resolution_has_one_winner(approval_root: Path) -> None:
    call = ToolCall("call-1", "echo", {})
    store = ConversationStore(approval_root)
    policy = ApprovalPolicy(default="ask", store=store)
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda decision: policy.resolve(call.id, decision),
                ("allow", "deny"),
            )
        )

    assert sorted(results) == [False, True]
    resolutions = [
        entry
        for entry in resident_entries(store)
        if entry.type == "approval_resolution"
    ]
    assert len(resolutions) == 1
    assert resolutions[0].data["decision"] in {"allow", "deny"}


# --- ZETA-86: argument-scoped rules ---------------------------------------

ALLOW, DENY, ASK = ApprovalDecision.ALLOW, ApprovalDecision.DENY, ApprovalDecision.ASK
BUILTIN_SUBJECTS = {
    "bash": "command",
    "run_background": "command",
    "task_input": "data",
    "read": "path",
    "write": "path",
    "edit": "path",
    "search": "path",
    "fetch": "url",
    "websearch": "query",
    "session_push": "host",
}


def _scoped_policy(**kwargs: object) -> ApprovalPolicy:
    return ApprovalPolicy(**kwargs)  # type: ignore[arg-type]


def test_parse_approval_rule_accepts_bare_and_scoped_forms() -> None:
    assert parse_approval_rule("read") == ApprovalRule("read")
    assert parse_approval_rule("bash(git status*)") == ApprovalRule("bash", "git status*")
    # The pattern is verbatim: nested parentheses and spaces survive.
    assert parse_approval_rule("bash(echo (hi) )") == ApprovalRule("bash", "echo (hi) ")
    assert parse_approval_rule("srv:tool(x*)") == ApprovalRule("srv:tool", "x*")
    assert str(ApprovalRule("bash", "git status*")) == "bash(git status*)"
    assert str(ApprovalRule("read")) == "read"


@pytest.mark.parametrize(
    "text", ["", "bash(", "bash)", "(x)", "bash()", "a b", "bash(x)y", " read"]
)
def test_parse_approval_rule_rejects_malformed_text(text: str) -> None:
    with pytest.raises(ValueError, match="invalid approval rule"):
        parse_approval_rule(text)
    with pytest.raises(ValueError, match="invalid approval rule"):
        ApprovalPolicy(always_allow={text})


def test_scoped_deny_beats_scoped_ask_beats_scoped_allow() -> None:
    policy = _scoped_policy(
        always_allow={"bash(git *)"},
        always_ask={"bash(git push*)"},
        always_deny={"bash(git push --force*)"},
        default=DENY,
    )

    assert policy.decide(_capability("bash", {"command": "git status"})) is ALLOW
    assert policy.decide(_capability("bash", {"command": "git push origin main"})) is ASK
    assert policy.decide(_capability("bash", {"command": "git push --force"})) is DENY
    assert policy.decide(_capability("bash", {"command": "rm -rf /"})) is DENY


def test_bare_and_scoped_rules_keep_deny_ask_allow_precedence() -> None:
    bare_deny = _scoped_policy(always_deny={"bash"}, always_allow={"bash(git status*)"})
    assert bare_deny.decide(_capability("bash", {"command": "git status"})) is DENY

    scoped_deny = _scoped_policy(always_allow={"bash"}, always_deny={"bash(rm *)"})
    assert scoped_deny.decide(_capability("bash", {"command": "rm -rf /"})) is DENY
    assert scoped_deny.decide(_capability("bash", {"command": "ls"})) is ALLOW

    bare_ask = _scoped_policy(always_ask={"bash"}, always_allow={"bash(git status*)"})
    assert bare_ask.decide(_capability("bash", {"command": "git status"})) is ASK

    scoped_ask = _scoped_policy(always_allow={"bash"}, always_ask={"bash(git push*)"})
    assert scoped_ask.decide(_capability("bash", {"command": "git push"})) is ASK
    assert scoped_ask.decide(_capability("bash", {"command": "git status"})) is ALLOW


@pytest.fixture
async def bash_rule_registry(tmp_path: Path) -> AsyncIterator[ToolRegistry]:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        yield registry
    finally:
        await registry.close()


_GIT_STATUS = {"always_allow": {"bash(git status*)"}}
_GIT_PAIR = {"always_allow": {"bash(git status*)", "bash(git diff*)"}}
_ANY_BASH_SUBJECT = {"always_allow": {"bash(*)"}}
_BARE_BASH = {"always_allow": {"bash"}}
_RM_DENY = {"always_deny": {"bash(rm *)"}}


@pytest.mark.parametrize(
    ("command", "rules", "expected"),
    [
        pytest.param("git status", _GIT_STATUS, ALLOW, id="simple"),
        pytest.param("printf foreground", {"always_allow": {"bash(printf foreground)"}},
                     ALLOW, id="simple-printf"),
        pytest.param("cd sub", {"always_allow": {"bash(cd *)"}}, ALLOW, id="simple-cd"),
        pytest.param("git show HEAD~1", {"always_allow": {"bash(git show HEAD~1)"}},
                     ALLOW, id="simple-revision"),
        pytest.param("ls *.py", {"always_allow": {"bash(ls *.py)"}}, ALLOW, id="simple-glob"),
        pytest.param("git log --grep=#123", {"always_allow": {"bash(git log*)"}},
                     ALLOW, id="simple-hash"),
        pytest.param("git status # comment", _GIT_STATUS, ALLOW, id="simple-comment"),
        pytest.param('echo "a', _ANY_BASH_SUBJECT, ALLOW, id="simple-malformed-quote"),
        pytest.param("'' git status", _ANY_BASH_SUBJECT, ALLOW, id="simple-empty-executable"),
        pytest.param("git show HEAD~1 && ls *.py", {
            "always_allow": {"bash(git show HEAD~1)", "bash(ls *.py)"},
        }, ALLOW, id="compound-revision-and-glob"),
        pytest.param('true && "git" reset --hard HEAD~3', {
            "always_allow": {"bash(git *)", "bash(true)"},
            "always_deny": {"bash(git reset --hard HEAD~*)"},
        }, DENY, id="deny-compound-allow-spelling"),
        pytest.param("true && git 'push' origin HEAD~1", {
            "always_allow": {"bash(git *)", "bash(true)"},
            "always_ask": {"bash(git push origin HEAD~*)"},
        }, ASK, id="ask-compound-allow-spelling"),
        pytest.param("git status; git diff", _GIT_PAIR, ALLOW, id="semicolon"),
        pytest.param("git status && git diff", _GIT_PAIR, ALLOW, id="and"),
        pytest.param("git status || git diff", _GIT_PAIR, ALLOW, id="or"),
        pytest.param("git status | git diff", _GIT_PAIR, ALLOW, id="pipeline"),
        pytest.param("git status\ngit diff", _GIT_PAIR, ALLOW, id="newline"),
        pytest.param("git status; git diff", _GIT_STATUS, ASK, id="uncovered"),
        pytest.param("git status | rm -rf /", _GIT_STATUS | _RM_DENY, DENY, id="deny-stage"),
        pytest.param('cd /; "/bin/rm" -rf x', _BARE_BASH | _RM_DENY, DENY,
                     id="deny-parsed-basename"),
        pytest.param("cd / && rm -rf x $(true)", _RM_DENY, DENY, id="deny-fallback"),
        pytest.param("rm -rf x $(true)", _RM_DENY | {"default": ALLOW}, DENY, id="deny-yolo"),
        pytest.param("git status | cat", _ANY_BASH_SUBJECT | {
            "always_deny": {"bash(git status | cat)"},
        }, DENY, id="deny-raw"),
        pytest.param("git status && git push", {
            "always_allow": {"bash(git *)"}, "always_ask": {"bash(git push*)"},
        }, ASK, id="ask-stage"),
        pytest.param('"/usr/bin/git" push', _ANY_BASH_SUBJECT | {
            "always_ask": {"bash(git push*)"},
        }, ASK, id="ask-parsed-basename"),
        pytest.param('"git" status', _GIT_STATUS, ASK, id="quoted-executable-raw"),
        pytest.param("git\tstatus", _GIT_STATUS, ASK, id="inner-tab-raw"),
        pytest.param("/usr/bin/git status", _GIT_STATUS, ASK, id="absolute-executable"),
        pytest.param("./git status", _GIT_STATUS, ASK, id="relative-executable"),
        pytest.param("./git status", {"always_allow": {"bash(./git status*)"}}, ALLOW, id="named-path"),
        pytest.param(" \tgit status\t-s \n", _GIT_STATUS, ALLOW, id="outer-whitespace-and-tab"),
        pytest.param('echo "a b" && true', {"always_allow": {"bash(echo 'a b')", "bash(true)"}},
                     ALLOW, id="compound-quoted-arg"),
        pytest.param("echo *.txt ~", {"always_allow": {"bash(echo *)"}}, ALLOW, id="glob-tilde-args"),
        pytest.param("true && echo ok", {"always_allow": {"bash(true)", "bash(echo ok)"}},
                     ALLOW, id="pure-builtins"),
        pytest.param("test -v 'a[PATH=0]'; git status", {
            "always_allow": {"bash(test *)", "bash(git status)"},
        }, ASK, id="test-quoted-subscript"),
        pytest.param("test -v a[PATH=0]; git status", {
            "always_allow": {"bash(test *)", "bash(git status)"},
        }, ASK, id="test-unquoted-subscript"),
        pytest.param("[ -v 'a[PATH=0]' ]; git status", {
            "always_allow": {"bash('[[]' *)", "bash(git status)"},
        }, ASK, id="bracket-quoted-subscript"),
        pytest.param("[ -v a[PATH=0] ]; git status", {
            "always_allow": {"bash('[[]' *)", "bash(git status)"},
        }, ASK, id="bracket-unquoted-subscript"),
        pytest.param("trap 'printf HIDDEN' EXIT; true", {
            "always_allow": {"bash(trap *)", "bash(true)"},
        }, ASK, id="trap-exit"),
        pytest.param("trap 'printf HIDDEN' ERR; false", {
            "always_allow": {"bash(trap *)", "bash(false)"},
        }, ASK, id="trap-err"),
        pytest.param("trap 'printf HIDDEN' EXIT; true", _BARE_BASH, ALLOW, id="trap-bare"),
        pytest.param("trap 'printf HIDDEN' EXIT; true", {"default": ALLOW}, ALLOW, id="trap-yolo"),
        pytest.param("hash -p /tmp/x git; git status", {
            "always_allow": {"bash(hash *)", "bash(git status)"},
        }, ASK, id="hash-resolution"),
        pytest.param("declare -x PATH=/tmp:/usr/bin; git status", {
            "always_allow": {"bash(declare *)", "bash(git status)"},
        }, ASK, id="declare-path"),
        pytest.param("printf -v PATH /tmp:/usr/bin; git status", {
            "always_allow": {"bash(printf *)", "bash(git status)"},
        }, ASK, id="printf-path"),
        pytest.param("cd sub && ./x", {
            "always_allow": {"bash(cd sub)", "bash(./x)"},
        }, ASK, id="cd-resolution"),
        pytest.param("echo $(id)", _BARE_BASH, ALLOW, id="bare-unsupported"),
        pytest.param(None, _BARE_BASH, ALLOW, id="bare-legacy"),
        pytest.param(None, _GIT_STATUS, ASK, id="legacy-unreadable-allow"),
        pytest.param(None, _BARE_BASH | _RM_DENY, DENY, id="legacy-unreadable-deny"),
        pytest.param(None, _BARE_BASH | {"always_ask": {"bash(rm *)"}}, ASK, id="legacy-unreadable-ask"),
        pytest.param("echo $(date)", {"default": ALLOW}, ALLOW, id="yolo-unsupported"),
        pytest.param("git status; git diff", _GIT_STATUS | {"default": ALLOW}, ALLOW,
                     id="yolo-uncovered"),
        *[
            pytest.param(command, _ANY_BASH_SUBJECT, ASK, id=label)
            for label, command in [
                ("escape", r"git\ status"),
                ("compound-malformed-quote", 'true && echo "a'),
                ("whitespace-only", " \t\n"),
                ("quoted-punctuation", 'echo ";"'),
                ("quoted-newline", 'echo "a\nb"'),
                ("compound-comment", "true && git status # comment"),
                ("background", "git status &"),
                ("leading-separator", "; git status"),
                ("trailing-separator", "git status;"),
                ("repeated-separator", "git status ;; git diff"),
                ("compound-empty-executable", "true && '' git status"),
                ("output", "git status > out"),
                ("append", "git status >> out"),
                ("input", "git status < in"),
                ("read-write", "git status <> file"),
                ("fd", "git status 2> out"),
                ("fd-dup", "git status 2>&1"),
                ("heredoc", "cat <<EOF\na\nEOF"),
                ("herestring", "cat <<< a"),
                ("command-substitution", "echo $(id)"),
                ("process-substitution", "cat <(printf ok)"),
                ("backticks", "echo `id`"),
                ("parameter-expansion", "echo ${HOME}"),
                ("dollar-expansion", "echo $HOME"),
                ("subshell", "(git status)"),
                ("group", "{ git status; }"),
                ("function-definition", "f() { git status; }"),
                ("arithmetic-expression", "(( 1 ))"),
                ("find-exec", r"find . -exec rm {} \;"),
            ]
        ],
        *[
            pytest.param(f"true; {command}", _ANY_BASH_SUBJECT, ASK, id=label)
            for label, command in [
                ("test-expression", "[[ x ]]"),
                ("assignment", "FOO=x git status"),
                ("assignment-alone", "FOO=x"),
                ("dynamic-executable", "./g?t status"),
                ("brace-executable", "{git,cat} status"),
                ("tilde-executable", "~/bin/git status"),
                ("sh-c", "sh -c 'git status'"),
                ("bash-c", "bash -c 'git status'"),
                ("shell-combined-option", "/bin/zsh -lc 'git status'"),
                *[(name, f"{name} git status") for name in (
                    "if", "then", "else", "elif", "fi", "for", "while", "until", "case", "esac",
                    "in", "select", "do", "done", "function", "coproc", "!", "eval", ".", "source",
                    "sudo", "env", "command", "builtin", "exec", "nohup", "time", "xargs", "find",
                    "alias", "unalias", "set", "shopt",
                )],
            ]
        ],
        *[
            pytest.param(f"git status{chr(code)}-s", _GIT_STATUS, ASK, id=f"control-{code:02x}")
            for code in (*range(32), 127)
            if code not in (9, 10)  # tab and newline have their own cases
        ],
    ],
)
def test_bash_command_policy(
    bash_rule_registry: ToolRegistry,
    tmp_path: Path,
    command: str | None,
    rules: dict[str, Any],
    expected: ApprovalDecision,
) -> None:
    policy = ApprovalPolicy(**rules)
    arguments = {"command": command} if command is not None else {"cmd": "git status"}
    capability = bash_rule_registry.resolve_call("bash", arguments)

    assert policy.decide(capability) is expected


def test_bash_scoped_allow_subjects_are_also_veto_subjects() -> None:
    commands = (
        ("true", "true"),
        ('"git" show HEAD~1', "git show HEAD~1"),
        ('ls "*.py"', "ls *.py"),
        ("cat 'docs/résumé.md'", "cat docs/résumé.md"),
        ('echo "a b"', "echo 'a b'"),
        ("echo ''", "echo ''"),
        ("/bin/ls [ab].py", "/bin/ls [ab].py"),
    )
    rng = Random(7)
    cases = [(raw, [raw]) for raw, _ in commands]
    for _ in range(48):
        parts = rng.choices(commands, k=rng.choice((2, 3)))
        separator = rng.choice((" && ", " ; ", " || ", " | ", "\n"))
        cases.append((separator.join(raw for raw, _ in parts), [subject for _, subject in parts]))

    for command, subjects in cases:
        capability = _capability("bash", {"command": command})
        rules = {f"bash({re.sub(r'([*?\[])', r'[\1]', subject)})" for subject in subjects}
        assert ApprovalPolicy(always_allow=rules).decide(capability) is ALLOW, command
        for rule in rules:
            deny = ApprovalPolicy(always_allow=rules, always_deny={rule})
            ask = ApprovalPolicy(always_allow=rules, always_ask={rule})
            assert deny.decide(capability) is DENY, (command, rule)
            assert ask.decide(capability) is ASK, (command, rule)


def test_bash_command_policy_limits_parsing() -> None:
    prefix = "git status "
    command = prefix + "a" * (8192 - len(prefix))
    policy = ApprovalPolicy(**_GIT_STATUS)
    assert policy.decide(_capability("bash", {"command": command})) is ALLOW
    over_limit = _capability("bash", {"command": command + "a"})
    assert policy.decide(over_limit) is ASK
    assert ApprovalPolicy(**_BARE_BASH).decide(over_limit) is ALLOW
    assert ApprovalPolicy(default=ALLOW, **_GIT_STATUS).decide(over_limit) is ALLOW
    restricted = _capability("bash", {"command": command + "; /bin/rm x"})
    assert ApprovalPolicy(**(_BARE_BASH | _RM_DENY)).decide(restricted) is DENY
    assert ApprovalPolicy(default=ALLOW, always_ask={"bash(rm *)"}).decide(restricted) is ASK


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (r"\rm -rf x", DENY),
        ("command rm -rf x", DENY),
        ("sudo -u root env FOO=1 rm -rf x", DENY),
        ("echo \"a;b\" && 'rm' -rf x", ASK),
        ("x=rm; $x -rf x", ASK),
        ("bash -c 'rm -rf x'", ASK),
        ("eval rm -rf x", ASK),
        ("git status", ALLOW),
    ],
)
def test_bash_deny_rules_fail_toward_stricter_on_hidden_commands(
    command: str, expected: ApprovalDecision
) -> None:
    capability = _capability("bash", {"command": command})

    assert ApprovalPolicy(**(_BARE_BASH | _RM_DENY)).decide(capability) is expected
    assert ApprovalPolicy(default=ALLOW, **_RM_DENY).decide(capability) is expected
    # Without deny or ask rules nothing changes.
    assert ApprovalPolicy(**_BARE_BASH).decide(capability) is ALLOW


def test_bare_rules_still_match_any_valid_subject() -> None:
    policy = _scoped_policy(
        always_allow={"read"}, always_deny={"write"}, always_ask={"edit"}
    )

    assert policy.decide(_capability("read", {"path": "/etc/passwd"})) is ALLOW
    assert policy.decide(_capability("read", {})) is ASK
    assert policy.decide(_capability("read", {"path": 7})) is ASK
    assert policy.decide(_capability("write", {"path": "notes.md"})) is DENY
    assert policy.decide(_capability("edit", {"path": "notes.md"})) is ASK
    # Bare rules also keep working for tools without a subject.
    plain = ApprovalPolicy(always_allow={"read"}, always_deny={"delete"})
    assert plain.decide(_capability("read", {"path": "x"})) is ALLOW
    assert plain.decide(_capability("delete", {"value": 1})) is DENY


@pytest.mark.parametrize(
    ("tool", "rule", "hit", "miss"),
    [
        ("bash", "bash(git status*)", "git status --short", "git push"),
        ("read", "read(src/*)", "src/zeta/cli/main.py", "tests/test_cli.py"),
        ("write", "write(/tmp/scratch/*)", "/tmp/scratch/a.txt", "/etc/passwd"),
        ("edit", "edit(*.md)", "docs/design.md", "setup.py"),
        (
            "fetch",
            "fetch(https://docs.python.org/*)",
            "https://docs.python.org/3/",
            "http://docs.python.org/3/",
        ),
        ("websearch", "websearch(python *)", "python fnmatch", "rust fnmatch"),
    ],
)
def test_scoped_rules_glob_each_subject_kind(
    tool: str, rule: str, hit: str, miss: str
) -> None:
    policy = _scoped_policy(always_allow={rule}, default=ASK)
    subject = BUILTIN_SUBJECTS[tool]

    assert policy.decide(_capability(tool, {subject: hit}, subject=subject)) is ALLOW
    assert policy.decide(_capability(tool, {subject: miss}, subject=subject)) is ASK


@pytest.mark.parametrize(
    ("pattern", "hit", "other", "other_decision"),
    [
        ("*", "src/file.py", "", ASK),
        ("**", "src/nested/file.py", "", ASK),
        ("src/", "src/", "src", ALLOW),
        ("src/../tests/*", "src/../tests/test_x.py", "tests/test_x.py", ALLOW),
        (
            "/tmp/zeta-absolute/*",
            "/tmp/zeta-absolute/file",
            "tmp/zeta-absolute/file",
            ASK,
        ),
    ],
)
def test_parent_path_glob_matches_canonical_paths(
    pattern: str,
    hit: str,
    other: str,
    other_decision: ApprovalDecision,
) -> None:
    policy = _scoped_policy(always_allow={f"write({pattern})"})

    assert policy.decide(_capability("write", {"path": hit})) is ALLOW
    assert policy.decide(_capability("write", {"path": other})) is other_decision


@pytest.mark.parametrize("alias", ["parent-segment", "symlink"])
def test_parent_path_allow_cannot_leave_its_scope(tmp_path: Path, alias: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    if alias == "symlink":
        (workspace / "alias").symlink_to(other, target_is_directory=True)
        candidate = workspace / "alias" / "new.txt"
    else:
        candidate = workspace / ".." / "other" / "new.txt"
    policy = ApprovalPolicy(always_allow={f"write({workspace}/*)"})

    assert policy.decide(_capability("write", {"path": str(candidate)})) is ASK


@pytest.mark.parametrize("tier, decision", [("always_deny", DENY), ("always_ask", ASK)])
def test_parent_restrictive_path_rules_match_canonical_aliases(
    tmp_path: Path, tier: str, decision: ApprovalDecision
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    policy = ApprovalPolicy(always_allow={"write"}, **{tier: {f"write({target}/*)"}})

    capability = _capability("write", {"path": str(alias / "new.txt")})
    assert policy.decide(capability) is decision

    # Wildcard components can match an alias absent from the canonical path.
    policy = ApprovalPolicy(always_allow={"write"}, **{tier: {f"write({tmp_path}/ali*/*)"}})
    assert policy.decide(capability) is decision


@pytest.mark.parametrize("tier, decision", [("always_deny", DENY), ("always_ask", ASK)])
def test_parent_restrictive_path_rules_match_case_aliases(
    tmp_path: Path, tier: str, decision: ApprovalDecision
) -> None:
    rule = f"write({tmp_path}/CaseScope/Secret.txt)"
    alias = _capability("write", {"path": str(tmp_path / "casescope" / "secret.txt")})
    restricted = ApprovalPolicy(always_allow={"write"}, **{tier: {rule}})

    assert restricted.decide(alias) is decision
    normalized_alias = _capability(
        "write", {"path": str(tmp_path / "other" / ".." / "casescope" / "secret.txt")}
    )
    assert restricted.decide(normalized_alias) is decision

    allowed = ApprovalPolicy(always_allow={rule})
    exact = _capability("write", {"path": str(tmp_path / "CaseScope" / "Secret.txt")})
    assert allowed.decide(exact) is ALLOW
    assert allowed.decide(alias) is ASK


def test_parent_unresolvable_path_cannot_use_default_allow(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    policy = ApprovalPolicy(default=ALLOW)

    assert policy.decide(_capability("write", {"path": str(loop / "new.txt")})) is ASK


@pytest.mark.parametrize("tier", ["always_allow", "always_deny"])
def test_unresolvable_path_rule_keeps_default_deny(tmp_path: Path, tier: str) -> None:
    broken = tmp_path / "broken"
    broken.symlink_to(tmp_path / "nope" / "deeper")
    target = tmp_path / "f.txt"
    target.write_text("")
    capability = _capability("read", {"path": str(target)})

    assert ApprovalPolicy(default=DENY, **{tier: {f"read({broken}/*)"}}).decide(capability) is DENY
    assert ApprovalPolicy(default=ALLOW, **{tier: {f"read({broken}/*)"}}).decide(capability) is ASK


async def test_parent_relative_paths_use_live_session_cwd(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    policy = ApprovalPolicy(always_allow={"write(notes/*)"})
    registry = ToolRegistry(tmp_path, approval_policy=policy, skill_catalog=SkillCatalog.empty())
    try:
        await registry.update_bash_cwd(str(alias))
        capability = registry.resolve_call("write", {"path": str(target / "notes" / "new.txt")})
        assert policy.decide(capability) is ALLOW
        capability = registry.resolve_call("write", {"path": "./notes/new.txt"})
        assert policy.decide(capability) is ALLOW
        capability = registry.resolve_call("write", {"path": str(tmp_path / "notes" / "new.txt")})
        assert policy.decide(capability) is ASK
    finally:
        await registry.close()


def test_scoped_matching_is_case_sensitive() -> None:
    policy = _scoped_policy(always_allow={"bash(git status*)"})

    assert policy.decide(_capability("bash", {"command": "git status"})) is ALLOW
    assert policy.decide(_capability("bash", {"command": "Git status"})) is ASK


def test_scoped_rule_matches_only_the_resolved_capability_subject() -> None:
    policy = ApprovalPolicy(
        always_allow={"bash(git status*)"}, always_deny={"bash(rm *)"}
    )

    assert policy.decide(_capability("bash", {"command": "git status"})) is ALLOW
    assert policy.decide(_capability("bash", {"command": "rm -rf /"})) is DENY
    assert policy.decide(_capability("bash", {"cmd": "git status"})) is DENY


@pytest.mark.parametrize(
    "arguments",
    [{}, {"cmd": "git status"}, {"command": None}, {"command": 7}, {"command": ["git"]}],
)
def test_unreadable_subject_never_satisfies_an_allow_rule(
    arguments: dict[str, object],
) -> None:
    policy = _scoped_policy(always_allow={"bash(*)"})

    assert policy.decide(_capability("bash", arguments)) is ASK


def test_unreadable_subject_resolves_deny_and_ask_rules_closed() -> None:
    deny = _scoped_policy(always_deny={"bash(rm *)"}, default=ALLOW)
    assert deny.decide(_capability("bash", {"cmd": "ls"})) is DENY
    assert deny.decide(_capability("bash", {"command": "ls"})) is ALLOW

    ask = _scoped_policy(always_ask={"bash(git push*)"}, always_allow={"bash"})
    assert ask.decide(_capability("bash", {"cmd": "ls"})) is ASK
    assert ask.decide(_capability("bash", {"command": "ls"})) is ALLOW


def test_scoped_rule_for_subject_less_tool_is_dropped_with_notice(
    tmp_path: Path,
) -> None:
    policy = ApprovalPolicy(always_allow={"todo(*)", "read"})
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register("todo", lambda arguments: arguments, requires_approval=False)

    assert any("declares no approval subject" in notice for notice in policy.notices)
    assert policy.always_allow == {ApprovalRule("read")}
    assert policy.decide(_capability("todo", {"items": []})) is ASK


def test_registry_rule_resolver_refresh_preserves_other_tools(tmp_path: Path) -> None:
    policy = ApprovalPolicy(always_allow={"bash(git status*)", "read(src/*)"})
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register("bash", lambda arguments: arguments, approval_subject="command")
    registry.register(
        "read",
        lambda arguments, execution_context=None: arguments,
        approval_subject="path",
    )

    assert policy.decide(_capability("bash", {"command": "git status"})) is ALLOW
    assert policy.decide(_capability("read", {"path": "src/x.py"})) is ALLOW


def test_rule_set_assignment_parses_text_and_clears_scoped_rules() -> None:
    policy = ApprovalPolicy()

    policy.always_ask = frozenset({"bash(git push*)", ApprovalRule("read")})
    assert policy.always_ask == {ApprovalRule("bash", "git push*"), ApprovalRule("read")}
    policy.always_ask = frozenset()
    assert policy.always_ask == frozenset()


@pytest.mark.asyncio
async def test_registry_declares_subjects_and_gates_on_real_arguments(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(
        always_allow={"echo(hello*)"},
        always_deny={"echo(*bomb*)"},
        default="ask",
        store=store,
    )
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        approval_store=store,
        register_builtin=False,
skill_catalog=SkillCatalog.empty(),
    )
    registry.register(
        "echo",
        lambda arguments: arguments["text"],
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        approval_subject="text",
    )

    allowed = await registry.execute(ToolCall("c1", "echo", {"text": "hello world"}))
    assert allowed["isError"] is False
    assert allowed["content"][0]["text"] == "hello world"
    denied = await registry.execute(ToolCall("c2", "echo", {"text": "hello bomb"}))
    assert denied["isError"] is True
    assert denied["content"][0]["text"] == "tool execution denied"
    other = ToolCall("c3", "echo", {"text": "other"})
    assert await registry.prepare_approval(other) == ApprovalRequest(other.id, other)


def test_registry_drops_scoped_rule_for_a_tool_without_a_subject(
    tmp_path: Path,
) -> None:
    policy = ApprovalPolicy(always_allow={"echo(*)", "echo"})
    registry = ToolRegistry(tmp_path, approval_policy=policy, register_builtin=False, skill_catalog=SkillCatalog.empty())

    registry.register("echo", lambda arguments: "x")

    assert policy.always_allow == {ApprovalRule("echo")}
    assert len(policy.notices) == 1
    assert "echo(*)" in policy.notices[0]


def test_set_approval_policy_declares_every_registered_tool(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register(
        "echo",
        lambda arguments: "x",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        approval_subject="text",
    )
    registry.register("plain", lambda arguments: "y")
    policy = ApprovalPolicy(always_allow={"echo(a*)", "plain(*)"})

    registry.set_approval_policy(policy)

    assert policy.decide(_capability("echo", {"text": "abc"})) is ALLOW
    assert policy.decide(_capability("echo", {"text": "zzz"})) is ASK
    assert policy.always_allow == {ApprovalRule("echo", "a*")}
    assert len(policy.notices) == 1


def test_builtin_tools_declare_the_documented_subjects(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    declared = {
        name: definition.approval_subject
        for name, definition in registry.definitions_by_name.items()
        if definition.approval_subject is not None
    }

    assert declared == BUILTIN_SUBJECTS


@pytest.mark.parametrize("subject", ["", 5, "missing"])
def test_register_rejects_a_subject_that_is_not_a_parameter(
    tmp_path: Path, subject: object
) -> None:
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())

    with pytest.raises(ValueError, match="approval_subject"):
        registry.register(
            "echo",
            lambda arguments: "x",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
            approval_subject=subject,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_same_call_id_in_parent_and_child_approval_records_runs_both(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    call = ToolCall("same-call", "echo", {})
    for store in (parent_store, child_store):
        store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            [(call.id, call, {"action": None}, {})],
        )
        store.resolve_approval(call.id, "allow")
    parent = ToolRegistry(
        tmp_path,
        approval_policy=ApprovalPolicy(default="allow"),
        approval_store=parent_store,
        session_store=parent_store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    runs = 0

    async def run(_arguments: dict[str, object]) -> str:
        nonlocal runs
        runs += 1
        return "ok"

    parent.register("echo", run, binding="shared")
    child = parent.clone_for_session(child_store)
    try:
        results = await asyncio.wait_for(
            asyncio.gather(parent.execute(call), child.execute(call)), 10
        )

        assert runs == 2
        assert all(result["isError"] is False for result in results)
    finally:
        await asyncio.wait_for(child.close(), 10)
        await asyncio.wait_for(parent.close(), 10)
        child_store.close()
        parent_store.close()


@pytest.mark.parametrize("decision", ["allow", "deny"])
@pytest.mark.asyncio
async def test_terminal_approval_claims_do_not_accumulate_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    calls = [ToolCall(f"call-{index}", "echo", {}) for index in range(100)]
    backend = FakeBackend(
        [
            turn
            for call in calls
            for turn in (
                ScriptedTurn(tool_calls=[call]),
                ScriptedTurn(content=[TextContent("done")]),
            )
        ]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(default="ask")
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    registry.register("echo", lambda arguments: "ran")
    approval_published = asyncio.Event()
    append_with_approvals = store.append_message_with_approval_requests_async

    async def publish_approval(*args: object, **kwargs: object) -> object:
        result = await append_with_approvals(*args, **kwargs)
        if len(args) > 1 and args[1]:
            approval_published.set()
        return result

    monkeypatch.setattr(
        store, "append_message_with_approval_requests_async", publish_approval
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        for call in calls:
            task = asyncio.create_task(
                collect(loop.run_turn("next", origin=MessageOrigin.USER))
            )
            try:
                await asyncio.wait_for(approval_published.wait(), 10)
                approval_published.clear()
                resolve = policy.approve if decision == "allow" else policy.deny
                assert resolve(call.id)
                await asyncio.wait_for(task, 10)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.wait_for(
                        asyncio.gather(task, return_exceptions=True), 10
                    )
            assert store._pending_approval_executions == {}
    finally:
        await asyncio.wait_for(loop.close(), 10)
        store.close()


@pytest.mark.asyncio
async def test_terminal_finalizer_wakes_duplicate_while_owner_unwinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The duplicate claimant of an approved tool must wake with the single stored
    # result when the turn finalizer releases the claim, even while the owning
    # execution is still unwinding (its task is not done). Before the fix the
    # finalizer only woke the waiter when the claim owner was done, so a still
    # running owner left the waiter asleep forever.
    store = ConversationStore(tmp_path)
    call = ToolCall("call", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call, {"action": None}, {})],
    )
    store.resolve_approval(call.id, "allow")
    policy = ApprovalPolicy(default="ask", store=store)
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        approval_store=store,
        session_store=store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    executions = 0

    async def echo(_arguments: dict[str, object]) -> str:
        nonlocal executions
        executions += 1
        return "ran"

    registry.register("echo", echo)
    loop = AgentLoop(
        FakeBackend([]),
        store,
        registry=registry,
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    pending = (call.id, registry.approval_definition_identity(call.name))
    owner_claimed = asyncio.Event()
    release_owner = asyncio.Event()

    async def own_execution() -> None:
        nonlocal executions
        store.remember_pending_approval_execution(*pending)
        assert store.claim_pending_approval_execution(*pending) == "claimed"
        executions += 1
        owner_claimed.set()
        await await_or_fail(
            release_owner.wait(), timeout=30, what="execution owner release"
        )

    owner = asyncio.create_task(own_execution())
    waiter: asyncio.Task[object] | None = None
    try:
        await await_or_fail(owner_claimed.wait(), timeout=10, what="execution claim")

        waiter_started = asyncio.Event()
        real_wait = store.wait_pending_approval_execution

        async def tracking_wait(request_id: str) -> None:
            waiter_started.set()
            await real_wait(request_id)

        monkeypatch.setattr(store, "wait_pending_approval_execution", tracking_wait)
        waiter = asyncio.create_task(registry.execute(call))
        await await_or_fail(
            waiter_started.wait(), timeout=10, what="duplicate approval waiter start"
        )

        # The real turn finalizer: store one terminal result, then release the
        # claim through the same seam the turn uses, while the owner is not done.
        finalized = loop._finalize_tool_results([call], [None])
        assert len(finalized) == 1
        assert finalized[0].is_canceled
        waiter_result = await await_or_fail(
            waiter, timeout=10, what="duplicate approved tool execution"
        )

        assert executions == 1
        assert waiter_result["isError"] is True
        assert store.tool_result(call.id) is not None
    finally:
        release_owner.set()
        await await_or_fail(owner, timeout=10, what="execution owner cleanup")
        if waiter is not None and not waiter.done():
            waiter.cancel()
            await asyncio.wait_for(asyncio.gather(waiter, return_exceptions=True), 10)
        await asyncio.wait_for(loop.close(), 10)
        store.close()


@pytest.mark.asyncio
async def test_terminal_claim_blocks_a_delayed_loser_until_turn_end(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    first = ("first", ("host", None))
    second = ("second", ("host", None))
    try:
        store.remember_pending_approval_execution(*first)
        assert store.claim_pending_approval_execution(*first) == "claimed"
        store.complete_pending_approval_execution(first[0])
        store.remember_pending_approval_execution(*second)
        assert store.claim_pending_approval_execution(*second) == "claimed"
        store.complete_pending_approval_execution(second[0])

        async def delayed_claim() -> str:
            await asyncio.sleep(0)
            return store.claim_pending_approval_execution(*first)

        delayed = asyncio.create_task(delayed_claim())
        try:
            assert await asyncio.wait_for(delayed, 10) == "duplicate"
        finally:
            if not delayed.done():
                delayed.cancel()
                await asyncio.wait_for(
                    asyncio.gather(delayed, return_exceptions=True), 10
                )
        assert len(store._pending_approval_executions) == 2

        store.retire_terminal_approval_executions()
        assert store._pending_approval_executions == {}
    finally:
        store.close()


@pytest.mark.parametrize(
    ("approved", "current"),
    [("host", "mcp"), ("mcp", "host"), ("page", "other")],
)
@pytest.mark.asyncio
async def test_approved_tool_rejects_a_different_definition_kind(
    tmp_path: Path, approved: str, current: str
) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("changed-call", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call, {"action": None}, {})],
    )
    store.resolve_approval(call.id, "allow")
    policy = ApprovalPolicy(default="ask", store=store)
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        approval_store=store,
        session_store=store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    runs = 0

    async def run(_arguments: dict[str, object]) -> str:
        nonlocal runs
        runs += 1
        return "wrong"

    registry.register("echo", run)
    if approved != "host":
        store.remember_pending_approval_execution(call.id, ("mcp", approved))
    else:
        store.remember_pending_approval_execution(call.id, ("host", None))
    if current != "host":
        registry._mcp_owned["echo"] = (  # test-contract: replace the approved actor
            type("Owner", (), {"config": type("Config", (), {"name": current})()})(),
            1,
        )

    try:
        result = await registry.execute(call)

        assert runs == 0
        assert result["isError"] is True
        assert "tool changed after approval" in result["content"][0]["text"]
    finally:
        await asyncio.wait_for(registry.close(), 10)
        store.close()


class _StopTool:
    """One tool call whose state is fixed when its batch is stopped."""

    def __init__(self, mode: str) -> None:
        self.mode = mode  # "value", "raise", "wait", or "slow-cancel"
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()
        self.on_return: Callable[[], None] = lambda: None

    async def __call__(self, arguments, abort_signal, stream_publisher) -> str:
        del arguments, abort_signal
        self.started.set()
        stream_publisher.publish("progress\n", "stdout")
        if self.mode == "value":
            self.on_return()
            return "ran"
        if self.mode == "raise":
            self.on_return()
            raise ValueError("boom")
        try:
            # 30 s, so the row-level 10 s guards fire first
            await asyncio.wait_for(asyncio.Event().wait(), 30)
            return "unreachable"
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.mode == "slow-cancel":
                await asyncio.wait_for(self.release.wait(), 10)
            raise


def _saved_results(store: ConversationStore, calls: list[ToolCall]) -> list[list[str]]:
    def summary(result: ToolResult) -> str:
        if result.is_canceled:
            return "canceled"
        return f"error:{result.content}" if result.is_error else result.content

    return [
        [
            summary(message.tool_result)
            for message in branch_messages(store)
            if message.tool_result is not None and message.tool_result.tool_call_id == call.id
        ]
        for call in calls
    ]


async def _stop_turn(tmp_path: Path, route: str, tools: list[_StopTool]) -> list[list[str]]:
    """Stop run_turn by closing it at a yield or by cancelling its task."""
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    calls = []
    for index, tool in enumerate(tools):
        registry.register(f"work{index}", tool, requires_approval=False)
        calls.append(ToolCall(f"stop-call-{index}", f"work{index}", {}))
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=calls), ScriptedTurn([TextContent("after")])]),
        store,
        registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )
    turn = loop.run_turn("start", origin=MessageOrigin.USER)
    first = tools[0]
    try:
        if route == "close":
            returned = asyncio.Event()
            first.on_return = returned.set
            try:
                async for event in turn:
                    if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
                        if first.mode in {"value", "raise"}:
                            # the tool ends while its update is held here
                            await await_or_fail(returned.wait(), what="tool returned")
                        break
            finally:
                await asyncio.wait_for(turn.aclose(), 10)
        elif route == "close, then cancel the close":
            async for event in turn:
                if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
                    break
            close = asyncio.create_task(turn.aclose())
            await await_or_fail(first.cancelled.wait(), what="tool sees its cancel")
            close.cancel()
            first.release.set()
            await await_or_fail(asyncio.wait({close}), what="close ends")
        else:
            consumer = asyncio.create_task(collect(turn))

            def stop() -> None:
                for _ in range(2 if route == "cancel twice" else 1):
                    consumer.cancel()

            if first.mode in {"value", "raise"}:
                first.on_return = stop
            else:
                await await_or_fail(first.started.wait(), what="tool started")
                stop()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(consumer, 10)
        return _saved_results(store, calls)
    finally:
        await asyncio.wait_for(loop.close(), 10)
        store.close()


async def _abort_resumed_tool(tmp_path: Path, tool: _StopTool) -> list[list[str]]:
    """Abort an approved durable request through the submission pipeline."""
    from types import SimpleNamespace

    from zeta.core.session import SessionManager
    from zeta.submission.pipeline import SubmissionPipeline

    opened = await asyncio.to_thread(
        SessionManager(tmp_path / "zeta-home").create,
        provider="codex",
        model="offline",
        cwd=tmp_path,
    )
    store = opened.store
    policy = ApprovalPolicy(store=store)
    loop = AgentLoop(
        FakeBackend([]),
        store,
        tools={"work0": tool},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    host = SimpleNamespace(
        loop=loop,
        _approval_policy=policy,
        _print_system=lambda _text: None,
        _print_unit=lambda _row: None,
        _echo_in_child_view=lambda _text: None,
        _present_pending_approvals=lambda: None,
        _invalidate_prompt=lambda: None,
        _handle_tool_event=lambda _event: None,
    )
    pipeline = SubmissionPipeline(host)
    call = ToolCall("stop-call-0", "work0", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    try:
        if tool.mode == "not started":
            approve = asyncio.create_task(
                pipeline.approval_action_wait(ApprovalDecision.ALLOW, call.id)
            )
            await asyncio.sleep(0)
            # queued behind the approval: the consumer drains both in one pass,
            # so the abort cancels the resume task before its first step
            pipeline.abort()
            await await_or_fail(approve, what="approval")
            assert not tool.started.is_set()
        else:
            tool.on_return = pipeline.abort
            await await_or_fail(
                pipeline.approval_command(ApprovalDecision.ALLOW, call.id), what="approval"
            )
            if tool.mode == "wait":
                await await_or_fail(tool.started.wait(), what="tool started")
                pipeline.abort()
        # the pipeline forgets the resume task once its end is processed
        resume = pipeline._durable_tasks.get(call.id)
        if resume is not None:
            await await_or_fail(asyncio.wait({resume}), what="resume ends")
        return _saved_results(store, [call])
    finally:
        await asyncio.wait_for(pipeline.close(), 10)
        await asyncio.wait_for(loop.close(), 10)
        store.close()


async def _cancel_serve_resume_before_first_step(tmp_path: Path) -> list[list[str]]:
    from tests.support.serve_close import close_serve
    from tests.test_server_approval_reservation import (
        _approval_server,
        _decide,
        _start_event,
    )

    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        control = server.controllers.attached().control
        store = server.controllers.attached().runtime.opened.store
        await control._event(_start_event(call))
        await _decide(server, "approve", call.id)
        resume = control._turn_task
        assert resume is not None
        resume.cancel()
        await await_or_fail(asyncio.wait({resume}), what="resume ends")
        return _saved_results(store, [call])
    finally:
        await close_serve(server, writer)


_STOP_ROWS = [
    pytest.param("close", ("value",), [["ran"]], id="close-finished"),
    pytest.param("close", ("wait",), [["canceled"]], id="close-running"),
    pytest.param("close", ("wait", "value"), [["canceled"], ["canceled"]], id="close-not-started"),
    pytest.param("close", ("raise",), [["error:boom"]], id="close-raised"),
    pytest.param("cancel", ("value",), [["ran"]], id="cancel-finished"),
    pytest.param("cancel", ("wait",), [["canceled"]], id="cancel-running"),
    pytest.param("cancel", ("wait", "value"), [["canceled"], ["canceled"]], id="cancel-not-started"),
    pytest.param("cancel", ("raise",), [["error:boom"]], id="cancel-raised"),
    pytest.param("pipeline", ("value",), [["ran"]], id="pipeline-abort-finished"),
    pytest.param("pipeline", ("wait",), [["canceled"]], id="pipeline-abort-running"),
    pytest.param("pipeline", ("not started",), [["canceled"]], id="pipeline-abort-before-first-step"),
    pytest.param("pipeline", ("raise",), [["error:boom"]], id="pipeline-abort-raised"),
    pytest.param("serve", (), [["canceled"]], id="serve-cancel-before-first-step"),
    pytest.param("close, then cancel the close", ("slow-cancel",), [["canceled"]], id="close-raises-on-second-cancel"),
    pytest.param("cancel twice", ("wait",), [["canceled"]], id="duplicate-stop"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "modes", "expected"), _STOP_ROWS)
async def test_every_stop_route_records_one_real_outcome_per_tool_call(
    tmp_path: Path, route: str, modes: tuple[str, ...], expected: list[list[str]]
) -> None:
    tools = [_StopTool(mode) for mode in modes]
    try:
        if route == "pipeline":
            saved = await _abort_resumed_tool(tmp_path, tools[0])
        elif route == "serve":
            saved = await _cancel_serve_resume_before_first_step(tmp_path)
        else:
            saved = await _stop_turn(tmp_path, route, tools)
    finally:
        for tool in tools:
            tool.release.set()
    assert saved == expected
