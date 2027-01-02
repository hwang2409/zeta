
import asyncio
import fcntl
import gc
import json
import os
import re
import shlex
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, ExitStack
from dataclasses import replace
from functools import partial, wraps
from io import StringIO
from itertools import count, pairwise
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import create_autospec

import pytest
from rich.console import Console

import zeta.agent.background_lifecycle as agent_background_module
import zeta.agent.child_context as child_context_module
import zeta.agent.pending_delivery as pending_delivery_module
import zeta.agent.receipt as agent_receipt_module
import zeta.agent.run_consumer as run_consumer_module
import zeta.agent.runner as agent_runner_module
import zeta.core.store._log as store_log_module
import zeta.runtime.loop.agent as agent_loop_module
import zeta.tui.cards.agent as agent_card_module
from tests.support.agent_lifecycle import (
    wait_background_owner,
    watch_delegated_registrations,
)
from tests.support.branch_reads import branch_entries, branch_messages, resident_entries
from tests.support.completion import completion_control
from tests.support.fake_backend import (
    FakeBackend,
    OfflineBackend,
    PerActorFakeBackend,
    ScriptedTurn,
)
from tests.support.notification_fixtures import (
    ORPHAN_NOTICE_KINDS,
    bind_notice_owner,
    publish_child_notice,
    seed_child_idle,
    seed_child_question,
    seed_completion,
    seed_completion_once,
)
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import SPAWN_DEADLINE_SECONDS, wait_for_path_command
from zeta.accounts import AccountCredentialLockTimeoutError, AccountId
from zeta.agent._delivery_notifications import _notification_message
from zeta.agent.adoption import adopt_agent_children
from zeta.agent.background_lifecycle import (
    finish_background_child,
    recover_agent_children,
)
from zeta.agent.background_owner import BackgroundAgentOwner, CancellationRequest
from zeta.agent.child_context import (
    _child_base_system_prompt,
    _compose_child_system_prompt,
)
from zeta.agent.child_run_owner import ChildRunTransitionOwner
from zeta.agent.conversation_channel import ConversationChannel, child_stalled_prefix
from zeta.agent.finish_gate import (
    FinishGateControl,
    FinishGateResult,
    FinishGateState,
)
from zeta.agent.pending_delivery import FollowUpQueued, send_to_run
from zeta.agent.presets import (
    AGENT_PRESETS,
    GENERAL_PRESET,
    AgentPreset,
)
from zeta.config.settings import SettingsError, load_settings
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.checkpoints import ConversationEntry
from zeta.core.context import ContextAssembler
from zeta.core.store import (
    MAX_AGENT_NOTIFICATION_TEXT,
    RECENT_ROW_WINDOW,
    ConversationStore,
    PendingPromptsClosedError,
)
from zeta.core.store import _step_delivery as step_delivery_store_module
from zeta.core.store._pending_prompts import PendingPromptLoopThreadLockError
from zeta.mcp import MCPMount
from zeta.protocol.types import (
    FAILED_TURN_ERROR,
    CompletionBackend,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
    with_message_origin,
)
from zeta.providers.codex import CodexStreamError
from zeta.providers.completion import owned_completion
from zeta.providers.ollama import OllamaBackend
from zeta.providers.transport import cleanup_transport
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop.empty_turn import empty_turn_tool_error
from zeta.runtime.loop.tool_schema import canonical_tool_schemas
from zeta.runtime.prompt import RuntimePrompt
from zeta.runtime.tool_setup import select_tool_registry
from zeta.skills import SkillCatalog, SkillMeta
from zeta.skills.agent_catalog import AgentCatalog, discover_session_agents
from zeta.storage_format import WRITER_EPOCH
from zeta.tools import ToolRegistry
from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability
from zeta.tools.agent import (
    ChildApprovalPolicy,
    agent_model_policy,
)
from zeta.tools.ask_parent import register_ask_parent
from zeta.tools.registry import _register_discovered_tools
from zeta.tui.agent_card import AgentRunCommandMixin
from zeta.tui.app import TUIApp
from zeta.tui.render import (
    project_agent_notification,
    render_approval_card,
    render_error_card,
    render_event,
)
from zeta.tui.session_prompt_history import SessionPromptHistory
from zeta.tui.todo import TodoWidget

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


async def _collect(events):
    return [event async for event in events]


async def _bounded_pending_watcher() -> None:
    await asyncio.wait_for(asyncio.Event().wait(), 10)


async def _bounded_event_wait(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True], ids=["abandoned", "closed"])
async def test_observed_completion_does_not_leave_a_producer_task(
    tmp_path: Path, close: bool
) -> None:
    from zeta.runtime.loop._completion import ObservedCompletion

    store = ConversationStore(tmp_path)
    store.queue_client_steering(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("steer")]), MessageOrigin.USER
        )
    )
    steering = store.claim_client_steering()
    assert steering is not None
    completion_closed = asyncio.Event()

    async def completion() -> AsyncIterator[StreamEvent]:
        try:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="reply")
            await await_or_fail(asyncio.Event().wait(), what="completion held open")
        finally:
            completion_closed.set()

    before = set(asyncio.all_tasks())
    stream = ObservedCompletion().events(completion(), lambda: store.deliver_client_steering(steering))
    event = await await_or_fail(anext(stream), what="first observed completion event")
    if close:
        await await_or_fail(stream.aclose(), what="observed completion close")

    assert event.delta == "reply"
    # test-contract: seam provider consumption must not create a detached task
    assert set(asyncio.all_tasks()) <= before
    assert completion_closed.is_set() is close
    store.close()


def _rendered_text(rendered: object) -> str:
    output = StringIO()
    Console(file=output, width=160, color_system=None).print(rendered)
    return output.getvalue()


def _finish_gate_hang_guard(test: Callable) -> Callable:
    @wraps(test)
    async def guarded(*args: object, **kwargs: object) -> None:
        try:
            await asyncio.wait_for(test(*args, **kwargs), timeout=hang_guard(20))
        except TimeoutError:
            pytest.fail(
                f"finish-gate scenario did not complete within {hang_guard(20):g} seconds"
            )

    return guarded


def _watch_finish_gate_completion(
    monkeypatch: pytest.MonkeyPatch, channel: ConversationChannel
) -> asyncio.Event:
    published = asyncio.Event()
    original_publish = channel.publish_completion

    async def publish_completion(**kwargs: object) -> ConversationEntry:
        result = await original_publish(**kwargs)
        published.set()
        return result

    monkeypatch.setattr(channel, "publish_completion", publish_completion)
    return published


class _ControlledFinishGateTimeout:
    def __init__(
        self,
        deadlines: "_HeldFinishGateTaskDeadlines",
        state: FinishGateState,
        timeout: asyncio.Timeout,
    ) -> None:
        self._deadlines = deadlines
        self._state = state
        self._timeout = timeout

    async def __aenter__(self) -> asyncio.Timeout:
        entered = await self._timeout.__aenter__()
        self._deadlines.activate(self._state, self._timeout)
        return entered

    async def __aexit__(self, *args: object) -> bool | None:
        self._deadlines.deactivate(self._state, self._timeout)
        return await self._timeout.__aexit__(*args)


class _HeldFinishGateTaskDeadlines:
    def __init__(self, *, hold_child_bound: bool) -> None:
        self.started: list[tuple[FinishGateState, float]] = []
        self.started_event = asyncio.Event()
        self._held: set[int] = set()
        self._child_held: set[int] = set()
        self._hold_child_bound = hold_child_bound
        self._active: dict[int, set[asyncio.Timeout]] = {}
        self._released: set[int] = set()
        self._arming: dict[asyncio.Task[object], FinishGateState] = {}
        self._wakes: dict[int, tuple[object, str | None]] = {}

    def hold(
        self,
        state: FinishGateState,
        configured_timeout: float,
        child_loop: AgentLoop,
    ) -> None:
        self.started.append((state, configured_timeout))
        self.started_event.set()
        self._held.add(id(state))
        if self._hold_child_bound:
            self._child_held.add(id(state))
        self._wakes[id(state)] = (
            child_loop._background_owner.conversation_channel,
            child_loop.agent_instance_id,
        )

    def deadline(self, state: FinishGateState, fallback: float) -> float:
        return float("inf") if id(state) in self._held else fallback

    def child_deadline(self, state: FinishGateState, fallback: float) -> float:
        return float("inf") if id(state) in self._child_held else fallback

    def arm(self, state: FinishGateState) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._arming[task] = state

    def disarm(self, state: FinishGateState) -> None:
        task = asyncio.current_task()
        if task is not None and self._arming.get(task) is state:
            self._arming.pop(task)

    def timeout_at(
        self,
        deadline: float | None,
        original_timeout_at: Callable[[float | None], asyncio.Timeout],
    ) -> asyncio.Timeout | _ControlledFinishGateTimeout:
        task = asyncio.current_task()
        state = self._arming.pop(task, None) if task is not None else None
        if state is None or id(state) in self._released:
            return original_timeout_at(deadline)
        return _ControlledFinishGateTimeout(
            self, state, original_timeout_at(float("inf"))
        )

    def activate(self, state: FinishGateState, timeout: asyncio.Timeout) -> None:
        self._active.setdefault(id(state), set()).add(timeout)

    def deactivate(self, state: FinishGateState, timeout: asyncio.Timeout) -> None:
        active = self._active.get(id(state))
        if active is None:
            return
        active.discard(timeout)
        if not active:
            self._active.pop(id(state))

    def expire_model_bound(self, state: FinishGateState) -> None:
        # only the running turn expires; a later turn stays held, so a slow
        # runner cannot hit its real model bound
        now = asyncio.get_running_loop().time()
        state.child_deadline = now
        self._expire_active(state, now=now)

    def expire_child_bound(self, state: FinishGateState) -> None:
        self._released.add(id(state))
        self._child_held.remove(id(state))
        now = asyncio.get_running_loop().time()
        state.child_deadline = now
        self._expire_active(state, now=now)
        channel, instance_id = self._wakes[id(state)]
        channel.wake(instance_id)

    def expire(self, state: FinishGateState) -> None:
        self._released.add(id(state))
        self._held.remove(id(state))
        # a zero bound puts every running task past its own bound now
        state.task_bound = 0
        self._expire_active(state)
        channel, instance_id = self._wakes[id(state)]
        channel.wake(instance_id)

    def _expire_active(
        self, state: FinishGateState, *, now: float | None = None
    ) -> None:
        deadline = asyncio.get_running_loop().time() if now is None else now
        for timeout in tuple(self._active.get(id(state), ())):
            timeout.reschedule(deadline)


def _hold_finish_gate_task_deadlines(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hold_child_bound: bool = False,
) -> _HeldFinishGateTaskDeadlines:
    deadlines = _HeldFinishGateTaskDeadlines(hold_child_bound=hold_child_bound)
    original_start = FinishGateState.start
    original_task_deadline = FinishGateState._task_deadline
    original_child_deadline = FinishGateState._child_deadline
    original_run_model_turn = FinishGateState.run_model_turn
    original_wait_transition = FinishGateState.wait_transition
    original_timeout_at = asyncio.timeout_at

    def start(state: FinishGateState, child_loop: AgentLoop) -> None:
        starting = state.control is None
        configured_timeout = child_loop._background_owner.finish_gate_task_timeout
        original_start(state, child_loop)
        if starting:
            deadlines.hold(state, configured_timeout, child_loop)

    def task_deadline(state: FinishGateState) -> float:
        return deadlines.deadline(state, original_task_deadline(state))

    def child_deadline(state: FinishGateState) -> float:
        return deadlines.child_deadline(state, original_child_deadline(state))

    async def run_model_turn(
        state: FinishGateState, *args: object, **kwargs: object
    ) -> FinishGateResult | None:
        deadlines.arm(state)
        try:
            return await original_run_model_turn(state, *args, **kwargs)
        finally:
            deadlines.disarm(state)

    async def wait_transition(
        state: FinishGateState, *args: object, **kwargs: object
    ) -> FinishGateResult | None:
        deadlines.arm(state)
        try:
            return await original_wait_transition(state, *args, **kwargs)
        finally:
            deadlines.disarm(state)

    monkeypatch.setattr(FinishGateState, "start", start)
    # test-contract: seam monkeypatch helper exposes injected deadline control
    monkeypatch.setattr(FinishGateState, "_task_deadline", task_deadline)
    monkeypatch.setattr(FinishGateState, "_child_deadline", child_deadline)
    monkeypatch.setattr(FinishGateState, "run_model_turn", run_model_turn)
    monkeypatch.setattr(FinishGateState, "wait_transition", wait_transition)
    monkeypatch.setattr(
        asyncio,
        "timeout_at",
        lambda deadline: deadlines.timeout_at(deadline, original_timeout_at),
    )
    return deadlines


def _approval_capability(name: str, arguments: dict[str, object]) -> ResolvedCapability:
    subject = "path" if name in {"read", "write", "edit"} else "command"
    binding = ApprovalBinding.PATH if subject == "path" else ApprovalBinding.CWD
    return ResolvedCapability(
        name,
        None,
        True,
        subject,
        arguments.get(subject),
        binding,
        None,
        arguments,
    )


_approval_probe_ids = count()


async def _child_approval_decision(
    policy: ChildApprovalPolicy, capability: ResolvedCapability,
) -> ApprovalDecision | None:
    call = ToolCall(f"probe-{next(_approval_probe_ids)}", capability.tool, dict(capability.arguments))
    if await asyncio.wait_for(policy.prepare(call, capability=capability), 10) is not None:
        policy.discard_authorization(call.id)
        return ApprovalDecision.ASK
    return await asyncio.wait_for(policy.authorize(
        call, AbortGenerationRegistry().new_generation(), capability=capability,
    ), 10)


@pytest.mark.parametrize("error_event", [False, True])
@pytest.mark.asyncio
async def test_context_overflow_compacts_and_retries_same_turn(
    tmp_path: Path, error_event: bool
) -> None:
    class ContextLimitBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                if error_event:
                    yield StreamEvent(
                        StreamEventType.ERROR,
                        error=ErrorInfo("context_length_exceeded", "stream error"),
                    )
                    return
                error = RuntimeError("context_length_exceeded: stream error")
                error.code = "context_length_exceeded"
                raise error
            answer = "summary" if not tool_schemas else "done"
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent(answer)]),
            )

    backend = ContextLimitBackend()
    store = ConversationStore(tmp_path)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("old reasoning " * 100), TextContent("old work")],
        )
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        token_budget=10_000,
        retained_tail=1,
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("current request", origin=MessageOrigin.USER))

    assert len(backend.calls) == 2
    assert store.compaction_marker_count() == 1
    assert sum(event.type is StreamEventType.TURN_START for event in events) == 1
    assert sum(event.type is StreamEventType.TURN_END for event in events) == 1
    assert any(event.type is StreamEventType.RETRY for event in events)
    assert not any(event.type is StreamEventType.ERROR for event in events)
    assert not any(message.metadata.get("turn_failed") for message in branch_messages(store))
    await loop.close()


@pytest.mark.asyncio
async def test_context_overflow_forces_emergency_eviction_and_retries_once(
    tmp_path: Path,
) -> None:
    class ContextLimitBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                error = RuntimeError("prompt is too long: 120 tokens > 100 maximum")
                error.code = "context_length_exceeded"
                error.provider_prompt_tokens = 120
                raise error
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("recovered")]),
            )

    store = ConversationStore(tmp_path)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("old reasoning " * 100), TextContent("old result")],
        )
    )
    backend = ContextLimitBackend()
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        backend=backend,
        token_counter=lambda message: (
            1 if message.metadata.get("context_evicted") else 40
        ),
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        context_assembler=assembler,
        tool_schemas=[],
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("current request", origin=MessageOrigin.USER))

    assert len(backend.calls) == 2
    assert sum(map(assembler.token_counter, backend.calls[1])) <= 50
    assert sum(map(assembler.token_counter, backend.calls[1])) < sum(
        map(assembler.token_counter, backend.calls[0])
    )
    assert assembler.calibration_ratio == pytest.approx(1.5)
    completed = branch_messages(store)[-1]
    assert completed.metadata["context_calibration_ratio"] == pytest.approx(1.5)
    assert not any(event.type is StreamEventType.ERROR for event in events)
    await loop.close()


# provider/estimator ratio x provider count x real limit, with a configured window
# of 1000; the first request is 13 rows (520), so ratio 1 at limit 1000 never
# overflows and is left out; the floor is the request (40) plus one range stub (1),
# and at limit 200 5x or 8x of that is above the limit, so no retry can fit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ratio", "reports_count", "real_limit"),
    [
        (ratio, reports_count, real_limit)
        for ratio in (1, 2, 3, 5, 8)
        for reports_count in (True, False)
        for real_limit in (1_000, 200)
        if not (real_limit == 1_000 and ratio == 1)
        and not (real_limit == 200 and ratio >= 5)
    ],
)
async def test_overflow_retry_fits_the_limit_the_overflow_proved(
    tmp_path: Path, ratio: int, reports_count: bool, real_limit: int
) -> None:
    # the configured window (1000) or the clamped calibration overstates what the
    # provider takes; the one retry must still fit, or the session stays stuck
    def count(message: Message) -> int:
        return 1 if message.metadata.get("context_evicted") else 40

    class WindowBackend(CompletionBackend):
        def __init__(self) -> None:
            self.provider_tokens: list[int] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            tokens = ratio * sum(map(count, messages))
            self.provider_tokens.append(tokens)
            if tokens > real_limit:
                error = RuntimeError(
                    f"prompt is too long: {tokens} tokens > {real_limit} maximum"
                )
                error.code = "context_length_exceeded"
                if reports_count:
                    error.provider_prompt_tokens = tokens
                raise error
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("recovered")]),
            )

    store = ConversationStore(tmp_path)
    for index in range(12):
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"old answer {index}")])
        )
    backend = WindowBackend()
    assembler = ContextAssembler(
        store, token_budget=1_000, retained_tail=1, backend=backend, token_counter=count
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        context_assembler=assembler,
        tool_schemas=[],
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = await _collect(
            loop.run_turn("current request", origin=MessageOrigin.USER)
        )

        assert backend.provider_tokens[0] > real_limit, backend.provider_tokens
        assert backend.provider_tokens[-1] <= real_limit, backend.provider_tokens
        assert not any(event.type is StreamEventType.ERROR for event in events)
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_provider_output_usage_is_persisted_on_assistant_message(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                [TextContent("done")],
                usage={
                    "input_tokens": 12,
                    "output_tokens": 7,
                    "reasoning_output_tokens": 3,
                },
            )
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    try:
        await _collect(loop.run_turn("current request", origin=MessageOrigin.USER))

        completed = branch_messages(store)[-1]
        assert completed.metadata["provider_usage"]["output_tokens"] == 7
        assert completed.metadata["provider_usage"]["reasoning_output_tokens"] == 3
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_context_overflow_retry_failure_persists_turn_once(
    tmp_path: Path,
) -> None:
    class AlwaysOverflowBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append(list(messages))
            error = RuntimeError("prompt is too long: 120 tokens > 100 maximum")
            error.code = "context_length_exceeded"
            error.provider_prompt_tokens = 120
            raise error
            yield  # pragma: no cover

    store = ConversationStore(tmp_path)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("old reasoning " * 100), TextContent("old result")],
        )
    )
    backend = AlwaysOverflowBackend()
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        token_counter=lambda message: (
            1 if message.metadata.get("context_evicted") else 40
        ),
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        context_assembler=assembler,
        tool_schemas=[],
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("current request", origin=MessageOrigin.USER))

    assert len(backend.calls) == 2
    messages = branch_messages(store)
    assert (
        sum(
            message.role is MessageRole.USER
            and message.content == [TextContent("current request")]
            for message in messages
        )
        == 1
    )
    failed = [
        message
        for message in messages
        if message.role is MessageRole.ASSISTANT and message.metadata.get("turn_failed")
    ]
    assert len(failed) == 1
    assert not any(message.role is MessageRole.TOOL_RESULT for message in messages)
    assert sum(event.type is StreamEventType.RETRY for event in events) == 1
    await loop.close()


@pytest.mark.asyncio
async def test_overflow_without_reduction_fails_with_diagnostic(tmp_path: Path) -> None:
    class AlwaysOverflowBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls += 1
            error = RuntimeError("prompt is too long: 220 tokens > 200 maximum")
            error.code = "context_length_exceeded"
            raise error
            yield  # pragma: no cover

    backend = AlwaysOverflowBackend()
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("old request")]),
            MessageOrigin.USER,
        )
    )
    assembler = ContextAssembler(
        store,
        token_budget=200,
        retained_tail=1,
        system_prompt="",
        token_counter=lambda _: 1,
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        context_assembler=assembler,
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("only request", origin=MessageOrigin.USER))

    errors = [event.error for event in events if event.type is StreamEventType.ERROR]
    assert backend.calls == 1
    assert errors and "could not reduce" in errors[0].message
    assert "raise --token-budget" in errors[0].message
    await loop.close()


@pytest.mark.asyncio
async def test_agent_loop_uses_fallback_after_empty_summary_retries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("old request")]), MessageOrigin.USER
        )
    )
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent(" ")]),
            ScriptedTurn(),
            ScriptedTurn([TextContent("\n")]),
            ScriptedTurn([TextContent("done")]),
        ]
    )

    def token_count(message: Message) -> int:
        if message.role in {
            MessageRole.SYSTEM,
            MessageRole.COMPACTION,
        } or message.metadata.get("compaction_summary"):
            return 1
        return 30

    assembler = ContextAssembler(
        store,
        token_budget=40,
        retained_tail=1,
        system_prompt="",
        backend=backend,
        token_counter=token_count,
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        context_assembler=assembler,
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("current request", origin=MessageOrigin.USER))

    assert len(backend.calls) == 4
    assert not any(event.type is StreamEventType.ERROR for event in events)
    assert any(event.type is StreamEventType.TURN_END for event in events)
    marker = next(entry for entry in resident_entries(store) if entry.type == "compaction")
    assert marker.data["summary"].startswith(
        "[automatic fallback summary: model returned no summary]"
    )
    assert "user: old request" in marker.data["summary"]
    assert assembler.last_compaction_telemetry["fallback_count"] == 1
    assert assembler.last_compaction_telemetry["retries"] == 2
    assert "model returned no summary" in caplog.text
    await loop.close()


@pytest.mark.asyncio
async def test_agent_loop_compacts_oversized_tool_output_instead_of_failing(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("inspect the output")]),
            MessageOrigin.USER,
        )
    )
    call = ToolCall("call-noisy", "bash", {"command": "print lots"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(call.id, "noisy output\n" * 8_000),
        )
    )
    backend = FakeBackend(
        [ScriptedTurn([TextContent("The noisy command completed.")]) for _ in range(40)]
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        token_budget=10_000,
        retained_tail=8,
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("continue", origin=MessageOrigin.USER))

    assert any(event.type is StreamEventType.TURN_END for event in events)
    assert not any(event.type is StreamEventType.ERROR for event in events)
    assert store.compaction_marker_count() == 1
    assert backend.calls[-1][0][-1].content == [TextContent("continue")]
    await loop.close()


@pytest.mark.asyncio
async def test_context_overflow_after_partial_output_is_not_retried(
    tmp_path: Path,
) -> None:
    class PartialBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls += 1
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE, content=TextContent("partial")
            )
            error = RuntimeError("context_length_exceeded: stream error")
            error.code = "context_length_exceeded"
            raise error

    backend = PartialBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    events = await _collect(loop.run_turn("current request", origin=MessageOrigin.USER))

    assert backend.calls == 1
    assert store.compaction_marker_count() == 0
    assert any(
        event.type is StreamEventType.ERROR
        and event.error is not None
        and event.error.code == "context_length_exceeded"
        for event in events
    )
    await loop.close()


@pytest.mark.asyncio
async def test_background_owner_waits_for_child_close_before_unregister(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    call = _agent_call()
    parent_store.register_agent_child(
        call,
        child_session_path=str(child_store.session_dir),
        description="task research",
    )
    child_store.mark_agent_parent(call.id)
    owner = BackgroundAgentOwner(parent_store)
    owner.conversation_channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(parent_store)
    )
    owner.conversation_channel.register_delivery_flow(
        "child-1", pending_delivery_module.StepDeliveryFlow(child_store)
    )
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    cleanup_called = asyncio.Event()
    completion_published = asyncio.Event()
    close_calls = 0

    async def close_child(_cause: str) -> tuple[str, ...]:
        nonlocal close_calls
        close_calls += 1
        # test-contract: durability block the final close after receipt publication.
        if close_calls == 2:
            close_started.set()
            await asyncio.wait_for(release_close.wait(), 10)
        return ()

    def cleanup() -> None:
        cleanup_called.set()
        owner.unregister("child-1")

    run_owner = bind_notice_owner(owner, child_store, "child-1")
    watcher = asyncio.create_task(
        finish_background_child(
            run_owner=run_owner,
            child_task=asyncio.create_task(
                asyncio.sleep(
                    0,
                    result={
                        "content": [{"text": "done"}],
                        "isError": False,
                    },
                )
            ),
            child_store=child_store,
            parent_store=parent_store,
            tool_call=call,
            child_instance_id="child-1",
            child_path=str(child_store.session_dir),
            description="task research",
            child_turns=lambda: 0,
            build_result=lambda text, error, status: {
                "content": [{"text": text}],
                "isError": error,
                "structuredContent": {"status": status},
            },
            validate_result=lambda result, tool_call_id: ToolResult(
                tool_call_id,
                result["content"][0]["text"],
                is_error=result["isError"],
                structured_content=result["structuredContent"],
            ),
            publish_event=lambda event: completion_published.set(),
            cleanup=cleanup,
            close_child=close_child,
            error_message=lambda exc: str(exc),
            background_owner=owner,
        )
    )
    owner.register("child-1", lambda: None, watcher, parent_store)

    await asyncio.wait_for(close_started.wait(), 10)
    wait_started = asyncio.Event()

    async def wait_for_owner() -> None:
        wait_started.set()
        await asyncio.wait_for(owner.wait(), timeout=10)

    waiting = asyncio.create_task(wait_for_owner())
    try:
        await asyncio.wait_for(wait_started.wait(), timeout=10)
        assert completion_published.is_set()
        # test-contract: durability the completion receipt precedes final store close.
        assert _board_only_completion(parent_store).data["status"] == "completed"
        assert not waiting.done()
        assert not cleanup_called.is_set()
    finally:
        release_close.set()
        await asyncio.wait_for(watcher, timeout=10)
        await asyncio.wait_for(waiting, timeout=10)
        child_store.close()
        parent_store.close()
    assert cleanup_called.is_set()


@pytest.mark.asyncio
async def test_finalization_cancel_completes_commit_adopt_publish_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    grandchild_store = ConversationStore(tmp_path / "grandchild")
    call = _agent_call("child-call")
    grandchild_call = _agent_call("grandchild-call")
    parent_store.register_agent_child(
        call,
        child_session_path=str(child_store.session_dir),
        description="child",
        child_instance_id="child-1",
    )
    child_store.mark_agent_parent(call.id)
    child_store.register_agent_child(
        grandchild_call,
        child_session_path=str(grandchild_store.session_dir),
        description="grandchild",
        child_instance_id="grandchild-1",
    )
    child_store.start_agent_lifecycle(
        model="offline", handle="child-1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="child",
    )
    owner = BackgroundAgentOwner(parent_store)
    owner.conversation_channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(parent_store)
    )
    owner.conversation_channel.register_delivery_flow(
        "child-1", pending_delivery_module.StepDeliveryFlow(child_store)
    )
    finalization_committed = asyncio.Event()
    release_finalization = threading.Event()
    loop = asyncio.get_running_loop()
    main_thread = threading.current_thread()
    original_write_lifecycle = type(child_store)._write_agent_lifecycle

    def pause_after_finalization_commit(self) -> None:
        original_write_lifecycle(self)
        loop.call_soon_threadsafe(finalization_committed.set)
        if threading.current_thread() is not main_thread:
            assert release_finalization.wait(10)

    # test-contract: seam force cancellation after the durable commit
    monkeypatch.setattr(
        type(child_store), "_write_agent_lifecycle", pause_after_finalization_commit
    )
    publish_entered = asyncio.Event()
    release_publish = asyncio.Event()
    original_publish = owner.conversation_channel.publish_completion

    async def pause_publish(**kwargs):
        publish_entered.set()
        await asyncio.wait_for(release_publish.wait(), 10)
        return await original_publish(**kwargs)

    monkeypatch.setattr(owner.conversation_channel, "publish_completion", pause_publish)
    release_grandchild_registration = asyncio.Event()
    grandchild_watcher = asyncio.create_task(
        asyncio.wait_for(release_grandchild_registration.wait(), 10)
    )

    async def child_result() -> dict[str, object]:
        return {"content": [{"text": "done"}], "isError": False}

    async def close_child(_cause: str) -> tuple[()]:
        return ()

    run_owner = bind_notice_owner(owner, child_store, "child-1")
    watcher = asyncio.create_task(
        finish_background_child(
            run_owner=run_owner,
            child_task=asyncio.create_task(child_result()),
            child_store=child_store,
            parent_store=parent_store,
            tool_call=call,
            child_instance_id="child-1",
            child_path=str(child_store.session_dir),
            description="child",
            child_turns=lambda: 1,
            build_result=lambda text, error, status: {
                "content": [{"text": text}],
                "isError": error,
                "structuredContent": {"status": status},
            },
            validate_result=lambda result, tool_call_id: ToolResult(
                tool_call_id,
                result["content"][0]["text"],
                is_error=result["isError"],
                structured_content=result["structuredContent"],
            ),
            publish_event=lambda event: None,
            cleanup=lambda: owner.unregister("child-1"),
            close_child=close_child,
            error_message=str,
            background_owner=owner,
        )
    )
    # A parent registers before its child, as in a live spawn.
    owner.register("child-1", watcher.cancel, watcher, parent_store)
    owner.register(
        "grandchild-1",
        grandchild_watcher.cancel,
        grandchild_watcher,
        child_store,
        parent_instance_id="child-1",
    )

    await asyncio.wait_for(finalization_committed.wait(), 10)
    watcher.cancel()
    release_finalization.set()
    await asyncio.wait_for(publish_entered.wait(), 10)
    release_publish.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(watcher, 10)

    assert not child_store.agent_children()
    assert "grandchild-1" in parent_store.agent_children()
    durable_parent = parent_store.agent_children()["grandchild-1"]
    memory_parent = owner.parent_edge("grandchild-1", child_store)
    assert durable_parent["child_instance_id"] == "grandchild-1"
    assert memory_parent[0] is parent_store
    assert child_store.agent_lifecycle()["state"] == "completed"
    completions = parent_store.agent_notifications(pending_only=False)
    assert len(completions) == 1

    release_grandchild_registration.set()
    await asyncio.wait_for(grandchild_watcher, 10)
    owner.unregister("grandchild-1")
    grandchild_store.close()
    child_store.close()
    parent_store.close()


async def _assert_failed_child_waits_for_owned_descendant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    terminal_path: str,
    explicit_finish: bool = False,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    grandchild_store = ConversationStore(tmp_path / "grandchild")
    call = _agent_call("child-call")
    grandchild_call = _agent_call("grandchild-call")
    parent_store.register_agent_child(
        call,
        child_session_path=str(child_store.session_dir),
        description="child",
        child_instance_id="child-1",
    )
    child_store.register_agent_child(
        grandchild_call,
        child_session_path=str(grandchild_store.session_dir),
        description="grandchild",
        child_instance_id="grandchild-1",
    )
    child_store.start_agent_lifecycle(
        model="offline", handle="child-1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="child",
    )
    owner = BackgroundAgentOwner(parent_store)
    owner.conversation_channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(parent_store)
    )
    owner.conversation_channel.register_loop("child-1")
    child_loop = AgentLoop(
        BackgroundBackend([]),
        child_store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
        agent_depth=1,
        agent_instance_id="child-1",
    )
    release_grandchild = asyncio.Event()
    grandchild_watcher = asyncio.create_task(await_or_fail(
        release_grandchild.wait(), what="release grandchild watcher",
    ))
    drain_entered = asyncio.Event()
    completion_published = asyncio.Event()
    original_wait = owner.conversation_channel.wait
    original_publish = owner.conversation_channel.publish_completion

    async def observe_wait(parent_instance_id: str) -> None:
        drain_entered.set()
        await original_wait(parent_instance_id)

    async def observe_publish(**kwargs):
        completion_published.set()
        return await original_publish(**kwargs)

    monkeypatch.setattr(owner.conversation_channel, "wait", observe_wait)
    monkeypatch.setattr(
        owner.conversation_channel, "publish_completion", observe_publish
    )

    async def child_result() -> dict[str, object]:
        if terminal_path == "runtime_exception":
            raise RuntimeError("unexpected child-task failure")
        text = {
            "provider_failure": "agent error: provider failed",
            "empty_response": "agent error: child returned an empty final assistant message",
            "no_final_response": "agent error: child ended without a final response",
        }[terminal_path]
        return {"content": [{"text": text}], "isError": True}

    async def close_child(_cause: str) -> tuple[()]:
        return ()

    finish_kwargs = {
        "child_task": asyncio.create_task(child_result()),
        "child_store": child_store,
        "parent_store": parent_store,
        "tool_call": call,
        "child_instance_id": "child-1",
        "child_path": str(child_store.session_dir),
        "description": "child",
        "child_turns": lambda: 1,
        "build_result": lambda text, error, status: {
            "content": [{"text": text}],
            "isError": error,
            "structuredContent": {"status": status},
        },
        "validate_result": lambda result, tool_call_id: ToolResult(
            tool_call_id,
            result["content"][0]["text"],
            is_error=result["isError"],
            structured_content=result["structuredContent"],
        ),
        "publish_event": lambda event: None,
        "cleanup": lambda: owner.unregister("child-1"),
        "close_child": close_child,
        "error_message": str,
        "child_loop": child_loop,
        "background_owner": owner,
        "run_owner": ChildRunTransitionOwner(child_store, call.id, explicit_finish=explicit_finish),
    }
    if "child_loop" not in finish_background_child.__code__.co_varnames:
        finish_kwargs.pop("child_loop")
    finish_kwargs["run_owner"].run_id = "child-1"
    owner._runs["child-1"] = finish_kwargs["run_owner"]
    watcher = asyncio.create_task(finish_background_child(**finish_kwargs))
    # A parent registers before its child, as in a live spawn.
    owner.register("child-1", watcher.cancel, watcher, parent_store)
    owner.register(
        "grandchild-1",
        grandchild_watcher.cancel,
        grandchild_watcher,
        child_store,
        parent_instance_id="child-1",
    )

    drain_wait = asyncio.create_task(await_or_fail(
        drain_entered.wait(), what="owned-work drain",
    ))
    completion_wait = asyncio.create_task(await_or_fail(
        completion_published.wait(), what="completion publication",
    ))
    done, _pending = await asyncio.wait(
        {drain_wait, completion_wait}, timeout=10, return_when=asyncio.FIRST_COMPLETED
    )
    assert drain_wait in done
    assert completion_wait not in done

    child_store.finish_agent_child("grandchild-1")
    owner.unregister("grandchild-1")
    owner.conversation_channel.wake("child-1")
    release_grandchild.set()
    await asyncio.wait_for(grandchild_watcher, 10)
    result = await asyncio.wait_for(watcher, 10)
    assert result is None
    assert len(parent_store.agent_notifications(pending_only=False)) == 1
    assert (
        parent_store.agent_notifications(pending_only=False)[0].data["status"]
        == "error"
    )
    assert child_store.agent_lifecycle()["state"] == "failed"
    completion_wait.cancel()
    await asyncio.wait_for(asyncio.gather(completion_wait, return_exceptions=True), 10)
    grandchild_store.close()
    child_store.close()
    parent_store.close()


@pytest.mark.asyncio
async def test_background_runtime_error_waits_for_owned_child_before_failed_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _assert_failed_child_waits_for_owned_descendant(
        tmp_path, monkeypatch, terminal_path="runtime_exception"
    )


@pytest.mark.asyncio
async def test_finish_gate_provider_failure_preserves_failure_while_draining_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _assert_failed_child_waits_for_owned_descendant(
        tmp_path, monkeypatch, terminal_path="provider_failure"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_path",
    ["provider_failure", "runtime_exception", "empty_response", "no_final_response"],
)
async def test_explicit_finish_non_finish_terminal_waits_for_owned_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_path: str,
) -> None:
    await _assert_failed_child_waits_for_owned_descendant(
        tmp_path,
        monkeypatch,
        terminal_path=terminal_path,
        explicit_finish=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["completed", "failed", "explicit_finish", "transfer"],
)
async def test_owned_work_terminal_outcomes_drain_without_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    if outcome == "completed":
        await test_child_finish_gate_waits_for_grandchild_and_merges_result(tmp_path)
    elif outcome == "failed":
        await _assert_failed_child_waits_for_owned_descendant(
            tmp_path, monkeypatch, terminal_path="provider_failure"
        )
    elif outcome == "explicit_finish":
        await test_explicit_finish_refuses_owned_work_until_clear(tmp_path)
    else:
        await test_child_finish_gate_explicit_handoff_adopts_grandchild(tmp_path)


@pytest.mark.asyncio
async def test_background_completion_truncates_long_killed_task_id(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    call = _agent_call("long-task-id")
    parent_store.register_agent_child(
        call,
        child_session_path=str(child_store.session_dir),
        description="task research",
    )
    long_task_id = "task-" + "x" * 80
    owner = BackgroundAgentOwner(parent_store)
    owner.conversation_channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(parent_store)
    )
    owner.conversation_channel.register_delivery_flow(
        "child-1", pending_delivery_module.StepDeliveryFlow(child_store)
    )

    run_owner = bind_notice_owner(owner, child_store, "child-1")
    await finish_background_child(
        run_owner=run_owner,
        child_task=asyncio.create_task(
            asyncio.sleep(
                0,
                result={"content": [{"text": "done"}], "isError": False},
            )
        ),
        child_store=child_store,
        parent_store=parent_store,
        tool_call=call,
        child_instance_id="child-1",
        child_path=str(child_store.session_dir),
        description="task research",
        child_turns=lambda: 0,
        build_result=lambda text, error, status: {
            "content": [{"text": text}],
            "isError": error,
            "structuredContent": {"status": status},
        },
        validate_result=lambda result, tool_call_id: ToolResult(
            tool_call_id,
            result["content"][0]["text"],
            is_error=result["isError"],
            structured_content=result["structuredContent"],
        ),
        publish_event=lambda event: None,
        cleanup=lambda: None,
        close_child=lambda _cause: asyncio.sleep(0, result=(long_task_id,)),
        error_message=str,
        background_owner=owner,
    )

    notification = _board_only_completion(parent_store)
    assert notification.data["killed_task_ids"] == [long_task_id[:64]]
    assert notification.data["killed_task_count"] == 1
    assert notification.data["killed_task_ids_truncated"] is True
    child_store.close()
    parent_store.close()


def _agent_call(call_id: str = "agent-1", agent_type: str | None = None) -> ToolCall:
    arguments = {"prompt": "inspect the task", "description": "task research"}
    if agent_type is not None:
        arguments["agent_type"] = agent_type
    return ToolCall(
        call_id,
        "agent",
        arguments,
    )


class ParallelChildrenBackend(OfflineBackend):
    def __init__(self, calls: Sequence[ToolCall]) -> None:
        self.parent_calls = list(calls)
        self.call_count = 0
        self.child_prompts = {
            call.arguments["prompt"] for call in calls if "prompt" in call.arguments
        }
        self.started_prompts: set[object] = set()
        self.children_started = asyncio.Event()
        self.release_children = {
            prompt: asyncio.Event() for prompt in self.child_prompts
        }
        self.children_completed = {
            prompt: asyncio.Event() for prompt in self.child_prompts
        }

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        self.call_count += 1
        if self.call_count == 1:
            blocks = [ToolUseContent(call) for call in self.parent_calls]
        else:
            prompt = next(
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            )
            self.started_prompts.add(prompt)
            if self.started_prompts == self.child_prompts:
                self.children_started.set()
            await self.release_children[prompt].wait()
            blocks = [TextContent(f"response for {prompt}")]
            self.children_completed[prompt].set()
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class ParallelApprovalBackend(OfflineBackend):
    def __init__(self, calls: Sequence[ToolCall]) -> None:
        self.parent_calls = list(calls)
        self.call_count = 0
        self.child_count = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.call_count += 1
        if self.call_count == 1:
            blocks = [ToolUseContent(call) for call in self.parent_calls]
        elif self.call_count <= 3:
            self.child_count += 1
            blocks = [
                ToolUseContent(
                    ToolCall(
                        f"child-bash-{self.child_count}",
                        "bash",
                        {"cmd": f"echo child-{self.child_count}"},
                    )
                )
            ]
        else:
            blocks = [TextContent(f"child-final-{self.call_count}")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


def _parallel_agent_calls() -> list[ToolCall]:
    return [
        ToolCall(
            f"agent-{index}",
            "agent",
            {"prompt": f"inspect {index}", "description": f"task {index}"},
        )
        for index in (1, 2)
    ]


class BackgroundBackend(OfflineBackend):
    def __init__(self, calls: Sequence[ToolCall]) -> None:
        self.calls = list(calls)
        self.child_text = "child complete"
        self.child_fails = False
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        if any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        ):
            blocks = [TextContent("parent reacted to completion")]
        elif last_user == "start":
            blocks = [ToolUseContent(call) for call in self.calls]
        elif last_user == "inspect the task":
            self.child_started.set()
            await await_or_fail(self.release_child.wait(), what="background child release")
            if self.child_fails:
                raise RuntimeError("child failed")
            blocks = [TextContent(self.child_text)]
        else:
            blocks = [TextContent("parent continued")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class NotificationWakeBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.wake_started = asyncio.Event()
        self.release_wake = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        self.calls.append(list(messages))
        is_notification = any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        )
        if is_notification:
            self.wake_started.set()
            await self.release_wake.wait()
        blocks = [TextContent("wake response" if is_notification else "user response")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[0])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class NestedBlockingBackend(OfflineBackend):
    def __init__(self) -> None:
        self.call_count = 0
        self.grandchild_started = asyncio.Event()
        self.release_grandchild = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.call_count += 1
        if self.call_count == 1:
            blocks = [ToolUseContent(_agent_call("child"))]
        elif self.call_count == 2:
            blocks = [ToolUseContent(_agent_call("grandchild"))]
        else:
            self.grandchild_started.set()
            await self.release_grandchild.wait()
            blocks = [TextContent("grandchild complete")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class NestedBackgroundBackend(OfflineBackend):
    def __init__(self) -> None:
        self.call_count = 0
        self.grandchild_started = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.call_count += 1
        if self.call_count == 1:
            blocks = [ToolUseContent(_background_agent_call("child"))]
        elif self.call_count == 2:
            nested = _background_agent_call("grandchild")
            nested.arguments["description"] = "grandchild"
            blocks = [ToolUseContent(nested)]
        else:
            self.grandchild_started.set()
            await asyncio.Event().wait()
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class IdleParentRoutingBackend(OfflineBackend):
    def __init__(self) -> None:
        self.calls = {"root": 0, "lead": 0, "worker": 0}
        self.release_worker_question = asyncio.Event()
        self.lead_follow_up_seen = asyncio.Event()
        self.lead_question_seen = asyncio.Event()
        self.lead_completion_seen = asyncio.Event()

    @staticmethod
    def _actor(messages: Sequence[Message]) -> str:
        prompts = [
            block.text
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]
        if "worker prompt" in prompts:
            return "worker"
        if "lead prompt" in prompts:
            return "lead"
        return "root"

    @staticmethod
    def _start_agent(call_id: str, prompt: str, description: str) -> list[ToolUseContent]:
        return [
            ToolUseContent(
                ToolCall(
                    call_id,
                    "agent",
                    {
                        "prompt": prompt,
                        "description": description,
                        "agent_type": "run",
                        "background": True,
                    },
                )
            )
        ]

    def _root_blocks(self, call: int) -> list[TextContent | ToolUseContent]:
        if call == 1:
            return self._start_agent("start-lead", "lead prompt", "lead")
        return []

    def _lead_blocks(
        self, call: int, messages: Sequence[Message]
    ) -> list[TextContent | ToolUseContent]:
        if call == 1:
            return self._start_agent("start-worker", "worker prompt", "worker")
        if call == 2:
            return [
                ToolUseContent(
                    ToolCall(
                        "refused-lead-finish",
                        "finish",
                        {"status": "done", "summary": "lead complete"},
                    )
                )
            ]
        question = self._has_notification(messages, "asks: should i continue?")
        completion = self._has_notification(messages, "worker complete")
        follow_up = any(
            isinstance(block, TextContent)
            and block.text in {"after refused finish", "follow up"}
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
        )
        if completion:
            self.lead_completion_seen.set()
        new_question = question and not self.lead_question_seen.is_set()
        if new_question:
            self.lead_question_seen.set()
        if follow_up:
            self.lead_follow_up_seen.set()
        return [TextContent("WAIT")] if call == 3 or new_question or follow_up else []

    async def _worker_blocks(self, call: int, messages: Sequence[Message]) -> list[TextContent | ToolUseContent]:
        if call == 1:
            await asyncio.wait_for(self.release_worker_question.wait(), 10)
            return [
                ToolUseContent(
                    ToolCall(
                        "ask-lead",
                        "ask_parent",
                        {"question": "should i continue?"},
                    )
                )
            ]
        if any(
            isinstance(block, TextContent) and block.text.startswith("Re ") and block.text.endswith(": continue")
            for message in messages if message.role is MessageRole.USER
            for block in message.content
        ):
            return [
                ToolUseContent(
                    ToolCall(
                        # A provider never reuses a call id; a reused id replays the stored result.
                        f"finish-worker-{call}",
                        "finish",
                        {"status": "done", "summary": "worker complete"},
                    )
                )
            ]
        return []

    @staticmethod
    def _has_notification(messages: Sequence[Message], text: str) -> bool:
        return any(
            message.metadata.get("zeta_event") == "agent_notifications"
            and any(
                isinstance(block, TextContent) and text in block.text
                for block in message.content
            )
            for message in messages
        )

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        actor = self._actor(messages)
        self.calls[actor] += 1
        call = self.calls[actor]
        if actor == "root":
            blocks = self._root_blocks(call)
        elif actor == "lead":
            blocks = self._lead_blocks(call, messages)
        else:
            blocks = await self._worker_blocks(call, messages)
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class CancelIdleTreeBackend(OfflineBackend):
    def __init__(self, *, with_grandchild: bool) -> None:
        self.with_grandchild = with_grandchild
        self.calls = {"root": 0, "child": 0, "grandchild": 0}
        self.child_idle = asyncio.Event()
        self.question_seen = asyncio.Event()
        self.follow_up_seen = asyncio.Event()

    @staticmethod
    def _actor(messages: Sequence[Message]) -> str:
        prompts = [
            block.text
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]
        if "grandchild prompt" in prompts:
            return "grandchild"
        if "child prompt" in prompts:
            return "child"
        return "root"

    @staticmethod
    def _start_agent(call_id: str, prompt: str, description: str) -> ToolUseContent:
        return ToolUseContent(
            ToolCall(
                call_id,
                "agent",
                {
                    "prompt": prompt,
                    "description": description,
                    "agent_type": "run",
                    "background": True,
                },
            )
        )

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        actor = self._actor(messages)
        self.calls[actor] += 1
        call = self.calls[actor]
        blocks: list[TextContent | ToolUseContent]
        if actor == "root":
            blocks = (
                [self._start_agent("start-child", "child prompt", "child")]
                if call == 1
                else []
            )
        elif actor == "child":
            if self.with_grandchild and call == 1:
                blocks = [
                    self._start_agent(
                        "start-grandchild", "grandchild prompt", "grandchild"
                    )
                ]
            else:
                if any(
                    isinstance(block, TextContent) and block.text == "wake child"
                    for message in messages
                    if message.role is MessageRole.USER
                    for block in message.content
                ):
                    self.follow_up_seen.set()
                if any(
                    message.metadata.get("zeta_event") == "agent_notifications"
                    and any(
                        isinstance(block, TextContent)
                        and "grandchild needs parent" in block.text
                        for block in message.content
                    )
                    for message in messages
                ):
                    self.question_seen.set()
                blocks = [TextContent("WAIT")]
        elif call == 1:
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "ask-child",
                        "ask_parent",
                        {"question": "grandchild needs parent"},
                    )
                )
            ]
        else:
            blocks = [TextContent("WAIT")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class ForegroundNestedBackgroundBackend(OfflineBackend):
    def __init__(self, *, background_child: bool = False) -> None:
        self.background_child = background_child
        self.child_nested = False
        self.notification_tool: ToolCall | None = None
        self.grandchild_started = asyncio.Event()
        self.release_grandchild = asyncio.Event()
        self.child_notification_started = asyncio.Event()
        self.release_child_notification = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        notification = any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        )
        if last_user == "start":
            child = (
                _background_agent_call("child")
                if self.background_child
                else _agent_call("child")
            )
            child.arguments["prompt"] = "child prompt"
            blocks = [ToolUseContent(child)]
        elif last_user == "child prompt" and not self.child_nested:
            self.child_nested = True
            grandchild = _background_agent_call("grandchild")
            grandchild.arguments["prompt"] = "grandchild prompt"
            grandchild.arguments["description"] = "grandchild"
            blocks = [ToolUseContent(grandchild)]
        elif last_user == "grandchild prompt":
            self.grandchild_started.set()
            await await_or_fail(self.release_grandchild.wait(), what="release grandchild")
            blocks = [TextContent("grandchild complete")]
        elif self.background_child and notification and (
            self.notification_tool is None or not self.child_notification_started.is_set()
        ):
            self.child_notification_started.set()
            await await_or_fail(self.release_child_notification.wait(), what="release child notification")
            blocks = [ToolUseContent(self.notification_tool)] if self.notification_tool else [TextContent("child complete")]
        else:
            blocks = [TextContent("child complete")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class FinishGateBackend(OfflineBackend):
    def __init__(
        self,
        gate_action: str,
        *,
        background_child: bool = False,
        hold_gate_check: bool = False,
    ) -> None:
        self.gate_action = gate_action
        self.background_child = background_child
        self.hold_gate_check = hold_gate_check
        self.grandchild_started = asyncio.Event()
        self.child_final_attempt_served = asyncio.Event()
        self.grandchild_completion_published = asyncio.Event()
        self.release_grandchild = asyncio.Event()
        self.child_turn_returned = asyncio.Event()
        self.gate_seen = asyncio.Event()
        self.gate_check_started = asyncio.Event()
        self.release_gate_check = asyncio.Event()
        self.gate_response_completed = asyncio.Event()
        self.model_bound_reached = asyncio.Event()
        self.child_final_responses: list[str] = []
        self.completion_notification_text: str | None = None
        self.gate_calls = 0
        self.invalid_handoff_sent = False
        self.handoff_schema_seen = False
        self.handoff_schema_seen_before_gate = False
        self.request_count = 0
        self.request_limit: int | None = None

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        self.request_count += 1
        if self.request_limit is not None and self.request_count > self.request_limit:
            raise AssertionError(
                f"finish-gate script exceeded {self.request_limit} model requests"
            )
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        gate = next(
            (
                message
                for message in reversed(messages)
                if message.metadata.get("zeta_event") == "agent_finish_gate"
            ),
            None,
        )
        notification = any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        )
        schema_names = {schema["name"] for schema in tool_schemas}
        if gate is None:
            self.handoff_schema_seen_before_gate |= "agent_handoff" in schema_names
        else:
            self.handoff_schema_seen |= "agent_handoff" in schema_names
        canceled = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "cancel-grandchild"
            for message in messages
        )
        root_child_done = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "child"
            for message in messages
        )
        grandchild_started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "grandchild"
            for message in messages
        )
        if root_child_done:
            blocks = [TextContent("root complete")]
        elif last_user == "start":
            child = (
                _background_agent_call("child")
                if self.background_child
                else _agent_call("child")
            )
            child.arguments["prompt"] = "child prompt"
            blocks = [ToolUseContent(child)]
        elif last_user == "grandchild prompt":
            self.grandchild_started.set()
            await await_or_fail(self.release_grandchild.wait(), what="self.release_grandchild.wait()")
            blocks = [TextContent("evidence ready")]
        elif grandchild_started and gate is None and not notification:
            self.child_final_attempt_served.set()
            blocks = [TextContent("premature child answer")]
        elif last_user == "child prompt" and gate is None:
            grandchild = _background_agent_call("grandchild")
            grandchild.arguments["prompt"] = "grandchild prompt"
            grandchild.arguments["description"] = "collect evidence"
            blocks = [ToolUseContent(grandchild)]
        elif canceled:
            blocks = [TextContent("child canceled unused work and finished")]
        elif gate is not None and not notification:
            self.gate_calls += 1
            if self.hold_gate_check and self.gate_calls == 1:
                self.gate_check_started.set()
                await await_or_fail(
                    self.release_gate_check.wait(),
                    what="self.release_gate_check.wait()",
                )
            self.gate_seen.set()
            gate_text = next(
                block.text for block in gate.content if isinstance(block, TextContent)
            )
            if self.gate_action == "cancel":
                handle = re.search(r"([\w-]+(?::\d+)+): collect evidence", gate_text)
                assert handle is not None
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "cancel-grandchild",
                            "agent_cancel",
                            {"handle": handle.group(1)},
                        )
                    )
                ]
            elif self.gate_action in {"handoff", "invalid_handoff"}:
                arguments = {
                    "reason": "This agent lacks the remaining context.",
                    "outputs": "The adopted child completion receipt in the parent session.",
                }
                if (
                    self.gate_action == "invalid_handoff"
                    and not self.invalid_handoff_sent
                ):
                    self.invalid_handoff_sent = True
                    arguments.pop("outputs")
                call_id = (
                    "handoff-valid"
                    if self.invalid_handoff_sent and "outputs" in arguments
                    else "handoff-grandchild"
                )
                blocks = [ToolUseContent(ToolCall(call_id, "agent_handoff", arguments))]
            elif self.gate_action == "text_handoff":
                blocks = [TextContent("HAND OFF: use the parent receipt")]
            elif self.gate_action == "poll":
                blocks = [
                    ToolUseContent(
                        ToolCall(f"poll-{self.gate_calls}", "agent_status", {})
                    )
                ]
            elif self.gate_action == "stall":
                await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")
            else:
                blocks = [TextContent("I will wait for the evidence.")]
        elif notification:
            self.grandchild_completion_published.set()
            notification_text = next(
                block.text
                for message in messages
                if message.metadata.get("zeta_event") == "agent_notifications"
                for block in message.content
                if isinstance(block, TextContent)
            )
            self.completion_notification_text = notification_text
            blocks = [TextContent(notification_text)]
        else:
            blocks = [TextContent("root complete")]
        for block in blocks:
            if isinstance(block, TextContent) and (
                "child" in block.text
                or "merged result" in block.text
                or block.text == self.completion_notification_text
            ):
                self.child_final_responses.append(block.text)
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        if last_user == "child prompt":
            self.child_turn_returned.set()
        # the completion owner closes the stream at MESSAGE_END; signal first.
        if gate is not None:
            self.gate_response_completed.set()
            if self.gate_calls == 3:
                self.model_bound_reached.set()
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class PostCapBudgetBackend(OfflineBackend):
    def __init__(self) -> None:
        self.release_grandchild = asyncio.Event()
        self.hold_post_cap = False
        self.hold_fresh_prompt = False
        self.release_post_cap = asyncio.Event()
        self.post_cap_exhausted = asyncio.Event()
        self.fresh_prompt_seen = asyncio.Event()
        self.release_fresh_prompt = asyncio.Event()
        self.fresh_requests: list[list[Message]] = []
        self.gate_calls = 0
        self.handoff_turns = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        gate = any(
            message.metadata.get("zeta_event") == "agent_finish_gate"
            for message in messages
        )
        child_done = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "child"
            for message in messages
        )
        grandchild_started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "grandchild"
            for message in messages
        )
        if last_user == "start" and not child_done:
            child = _background_agent_call("child")
            child.arguments.update(prompt="child prompt", description="worker")
            blocks: list = [ToolUseContent(child)]
        elif last_user == "child prompt" and not grandchild_started:
            grandchild = _background_agent_call("grandchild")
            grandchild.arguments.update(
                prompt="grandchild prompt", description="evidence"
            )
            blocks = [ToolUseContent(grandchild)]
        elif last_user == "grandchild prompt":
            await await_or_fail(self.release_grandchild.wait(), what="self.release_grandchild.wait()")
            blocks = [TextContent("grandchild complete")]
        elif last_user.startswith("edge prompt"):
            blocks = [TextContent("edge complete")]
        elif last_user == "fresh external prompt":
            self.fresh_requests.append(list(messages))
            self.handoff_turns += 1
            self.fresh_prompt_seen.set()
            if self.hold_fresh_prompt:
                await await_or_fail(
                    self.release_fresh_prompt.wait(),
                    what="release fresh prompt response",
                )
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "handoff-fresh",
                        "agent_handoff",
                        {"reason": "fresh prompt handled", "outputs": "done"},
                    )
                )
            ]
        elif grandchild_started and not gate:
            blocks = [TextContent("child ready")]
        elif gate:
            self.gate_calls += 1
            edge = _background_agent_call(f"post-cap-{self.gate_calls}")
            edge.arguments.update(
                prompt=f"edge prompt {self.gate_calls}",
                description=f"post-cap edge {self.gate_calls}",
            )
            blocks = [ToolUseContent(edge)]
        else:
            blocks = [TextContent("root complete")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        # the completion owner closes the stream at MESSAGE_END; signal first.
        if gate and self.gate_calls == 4:
            self.post_cap_exhausted.set()
            if self.hold_post_cap:
                await await_or_fail(
                    self.release_post_cap.wait(), what="release post-cap response"
                )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class FollowUpFinishGateBackend(OfflineBackend):
    def __init__(self) -> None:
        self.gate_started = asyncio.Event()
        self.release_gate_turn = asyncio.Event()
        self.follow_up_processed = asyncio.Event()
        self.follow_up_prompts: list[str] = []
        self.release_grandchild = asyncio.Event()
        self.gate_turns = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        gate = next(
            (
                message
                for message in reversed(messages)
                if message.metadata.get("zeta_event") == "agent_finish_gate"
            ),
            None,
        )
        child_started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "child"
            for message in messages
        )
        grandchild_started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "grandchild"
            for message in messages
        )
        if last_user == "start" and not child_started:
            child = _background_agent_call("child")
            child.arguments.update(prompt="child prompt", description="worker")
            blocks = [ToolUseContent(child)]
        elif last_user == "child prompt" and not grandchild_started:
            grandchild = _background_agent_call("grandchild")
            grandchild.arguments.update(
                prompt="grandchild prompt", description="evidence"
            )
            blocks = [ToolUseContent(grandchild)]
        elif last_user == "grandchild prompt":
            await self.release_grandchild.wait()
            blocks = [TextContent("grandchild evidence")]
        elif last_user.startswith("follow-up") and not self.follow_up_prompts:
            self.follow_up_prompts.append(last_user)
            self.follow_up_processed.set()
            blocks = [
                TextContent("processed follow-up"),
                ToolUseContent(
                    ToolCall(
                        "handoff-after-follow-up",
                        "agent_handoff",
                        {
                            "reason": "follow-up processed",
                            "outputs": "The grandchild result appears in the root.",
                        },
                    )
                ),
            ]
        elif grandchild_started and gate is None:
            blocks = [TextContent("child ready to finish")]
        elif gate is not None:
            self.gate_turns += 1
            self.gate_started.set()
            if self.gate_turns == 1:
                await self.release_gate_turn.wait()
                blocks = [TextContent("I will wait for my child.")]
            else:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "handoff-grandchild",
                            "agent_handoff",
                            {
                                "reason": "The follow-up is complete.",
                                "outputs": "The grandchild result appears in the root.",
                            },
                        )
                    )
                ]
        elif child_started:
            blocks = [TextContent("root complete")]
        else:
            blocks = [TextContent("unexpected turn")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class ConversationFinishGateBackend(OfflineBackend):
    def __init__(self) -> None:
        self.gate_seen = asyncio.Event()
        self.question_published = asyncio.Event()
        self.release_grandchild = asyncio.Event()
        self.notification_turn_started = asyncio.Event()
        self.release_notification_turn = asyncio.Event()
        self.notification_turns = 0
        self.gate_turns = 0
        self.follow_up_seen = False

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        gate_messages = [
            message
            for message in messages
            if message.metadata.get("zeta_event") == "agent_finish_gate"
        ]
        gate = gate_messages[-1] if gate_messages else None
        notification = any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        )
        child_started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "child"
            for message in messages
        )
        grandchild_started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "grandchild"
            for message in messages
        )
        question_asked = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "ask-parent"
            for message in messages
        )
        handoff_done = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id
            in {"handoff-grandchild", "handoff-after-follow-up"}
            for message in messages
        )
        if last_user == "start" and not child_started:
            child = _background_agent_call("child")
            child.arguments.update(prompt="child prompt", description="worker")
            blocks = [ToolUseContent(child)]
        elif last_user == "child prompt" and not grandchild_started:
            grandchild = _background_agent_call("grandchild")
            grandchild.arguments.update(
                prompt="grandchild prompt", description="evidence"
            )
            blocks = [ToolUseContent(grandchild)]
        elif last_user == "grandchild prompt" and not question_asked:
            await self.gate_seen.wait()
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "ask-parent",
                        "ask_parent",
                        {"question": "Which evidence should I collect?"},
                    )
                )
            ]
        elif question_asked:
            self.question_published.set()
            await self.release_grandchild.wait()
            blocks = [TextContent("grandchild complete")]
        elif grandchild_started and gate is None and not notification:
            blocks = [TextContent("child ready to finish")]
        elif last_user == "queued follow-up":
            self.follow_up_seen = True
            blocks = [TextContent("child processed follow-up")]
        elif notification and len(gate_messages) == 1 and not handoff_done:
            self.notification_turn_started.set()
            await self.release_notification_turn.wait()
            self.notification_turns += 1
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "handoff-grandchild",
                        "agent_handoff",
                        {
                            "reason": "The parent must answer the open question.",
                            "outputs": "The grandchild completion appears in the root.",
                        },
                    )
                )
            ]
        elif gate is not None:
            self.gate_turns += 1
            self.gate_seen.set()
            if self.gate_turns == 1:
                blocks = [TextContent("I will wait for my child.")]
            else:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "handoff-after-follow-up",
                            "agent_handoff",
                            {
                                "reason": "The queued follow-up is complete.",
                                "outputs": "The grandchild completion appears in root.",
                            },
                        )
                    )
                ]
        elif handoff_done:
            blocks = [TextContent("handoff complete")]
        elif child_started:
            blocks = [TextContent("root complete")]
        else:
            blocks = [TextContent("unexpected turn")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class ParallelNestedReadBackend(OfflineBackend):
    def __init__(self, count: int) -> None:
        self.calls = []
        for index in range(count):
            call = _agent_call(f"agent-{index}")
            call.arguments["prompt"] = f"inspect {index}"
            self.calls.append(call)
        self.seen_prompts: set[str] = set()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        if last_user == "start":
            blocks = [ToolUseContent(call) for call in self.calls]
        elif last_user not in self.seen_prompts:
            self.seen_prompts.add(last_user)
            blocks = [
                ToolUseContent(
                    ToolCall(
                        f"{last_user}-read",
                        "read",
                        {"path": "missing"},
                    )
                )
            ]
        else:
            blocks = [TextContent("child complete")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


def _board_only_completion(store: ConversationStore) -> ConversationEntry:
    """A root child's success or cancel is stored for the board and owes no model wake."""
    receipt = next(
        entry for entry in reversed(store.agent_notifications(pending_only=False))
        if entry.data.get("kind", "agent_completion") == "agent_completion"
    )
    assert receipt.data["child_disposition"] == "board_only"
    assert receipt.id not in {entry.id for entry in store.agent_notifications()}
    return receipt


def _background_agent_call(call_id: str = "background-1") -> ToolCall:
    return ToolCall(
        call_id,
        "agent",
        {
            "prompt": "inspect the task",
            "description": "background research",
            "background": True,
        },
    )


async def _wait_for_background_event(
    events: list[StreamEvent], event_type: StreamEventType, ready: asyncio.Event
) -> StreamEvent:
    while True:
        await asyncio.wait_for(ready.wait(), timeout=10)
        ready.clear()
        for event in events:
            if event.type is event_type and event.data.get("notification_id"):
                return event


async def _send_follow_up(loop: AgentLoop, handle: str, message: str) -> None:
    result = await loop.tool_registry.execute(
        ToolCall(
            f"send-{message}",
            "agent_send",
            {"child_instance_id": handle, "message": message},
        )
    )
    assert result["isError"] is False


def _probe_child_recovery_lease(child: ConversationStore) -> bool:
    script = """
import fcntl
import os
import sys
from pathlib import Path

fd = os.open(Path(sys.argv[1]) / sys.argv[2] / "runtime.lease", os.O_RDWR)
try:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("busy")
    else:
        print("acquired")
finally:
    os.close(fd)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(child.root_dir), child.session_id],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() == "acquired"


@pytest.mark.asyncio
async def test_live_child_holds_runtime_lease_until_store_close(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=5)
    child = next(iter(loop._agent_child_stores.values()))
    assert not await asyncio.to_thread(_probe_child_recovery_lease, child)

    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    assert await asyncio.to_thread(_probe_child_recovery_lease, child)
    await loop.close()


@pytest.mark.asyncio
async def test_background_agent_returns_handle_and_parent_continues(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["status"] == "running"
    assert result.structured_content["description"] == "background research"
    await asyncio.wait_for(backend.child_started.wait(), timeout=5)

    parent_events = await _collect(
        loop.run_turn("follow up", origin=MessageOrigin.USER)
    )
    assert any(event.type is StreamEventType.TURN_END for event in parent_events)
    assert store.agent_notifications() == []

    backend.release_child.set()
    await wait_background_owner(loop)
    notification = store.agent_notifications(pending_only=False)[-1]
    assert notification.data["status"] == "completed"
    assert notification.data["text"].startswith("child complete")
    assert not store.agent_children()
    await loop.close()


@pytest.mark.asyncio
async def test_background_completion_reaches_idle_root_board_without_wake(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    background_events: list[StreamEvent] = []
    wakes: list[None] = []
    loop.set_background_event_sink(background_events.append)
    loop.set_background_wake_callback(lambda: wakes.append(None))

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    backend.release_child.set()
    await wait_background_owner(loop)

    # The success is a board-only root fact: clients get the card, the model gets no turn.
    stored = _board_only_completion(store)
    terminal_index, terminal = next(
        (index, event) for index, event in enumerate(background_events)
        if event.type is StreamEventType.TOOL_EXECUTION_END
    )
    receipt_index, receipt = next(
        (index, event) for index, event in enumerate(background_events)
        if event.type is StreamEventType.AGENT_NOTIFICATION
    )
    assert terminal_index < receipt_index
    assert receipt.data["notification_id"] == stored.id
    assert receipt.row_seq == stored.seq
    assert receipt.data["child_disposition"] == "board_only"
    assert receipt.data["text"].startswith("child complete")
    assert receipt.data["text"].count("error=false") == 1
    assert receipt.data["text"].count("canceled=false") == 1
    rendered = render_event(receipt)
    assert rendered is not None
    rendered_text = _rendered_text(rendered)
    assert "background research :1 · completed" in rendered_text
    assert "error=false" not in rendered_text
    assert "canceled=false" not in rendered_text
    assert terminal.tool_result is not None
    assert terminal.tool_result.content.count("error=false") == 1
    assert wakes == []
    assert not any(
        message.metadata.get("zeta_event") == "agent_notifications"
        for message in branch_messages(store)
    )
    assert loop.store.agent_notifications() == []
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_user_submission_waits_behind_notification_wake(
    tmp_path: Path,
) -> None:
    backend = NotificationWakeBackend()
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    app = TUIApp(
        AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    app._submissions.wake()
    await await_or_fail(backend.wake_started.wait(), what="notification wake starts")
    app._submissions.submit("follow up")
    backend.release_wake.set()

    async with asyncio.timeout(5):
        while len(backend.calls) < 2 or app._submissions.active:
            await asyncio.sleep(0)

    assert len(backend.calls) == 2
    assert any(
        message.role is MessageRole.USER
        and any(
            isinstance(block, TextContent) and block.text == "follow up"
            for block in message.content
        )
        for message in backend.calls[1]
    )
    await app.close()


@pytest.mark.asyncio
async def test_notification_wake_waits_for_resumed_durable_tool(
    tmp_path: Path,
) -> None:
    from zeta.submission.pipeline import SubmissionPipeline, _DurableToolDone

    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    starts: list[bool] = []
    release = asyncio.Event()

    async def provider_turn() -> None:
        starts.append(True)
        await asyncio.wait_for(release.wait(), 10)

    host = SimpleNamespace(
        loop=loop,
        _approval_policy=None,
        _start_turn=lambda *_args, **_kwargs: asyncio.create_task(provider_turn()),
    )
    pipeline = SubmissionPipeline(host)
    durable = asyncio.create_task(asyncio.sleep(0))
    await asyncio.wait_for(durable, 10)
    pipeline._durable_tasks["approval-1"] = durable
    try:
        pipeline.wake()
        await asyncio.sleep(0)
        assert starts == []
        pipeline._send(_DurableToolDone("approval-1", durable))
        for _ in range(3):
            await asyncio.sleep(0)
        assert starts == [True]
    finally:
        release.set()
        await pipeline.close()
        await loop.close()


@pytest.mark.asyncio
async def test_cancel_before_tool_dispatch_persists_canceled_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [
        ToolCall("call-before-dispatch-1", "echo", {}),
        ToolCall("call-before-dispatch-2", "echo", {}),
    ]
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=store)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=calls)]),
        store,
        tools={"echo": lambda _: "must not run"},
        approval_policy=policy,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    assistant_persisted = asyncio.Event()
    original_append = store.append_message_with_approval_requests_async

    async def append_and_signal(message, approval_requests):
        entry = await original_append(message, approval_requests)
        assistant_persisted.set()
        return entry

    monkeypatch.setattr(
        store, "append_message_with_approval_requests_async", append_and_signal
    )

    async def stalled_dispatch(*args, **kwargs):
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        yield  # pragma: no cover

    monkeypatch.setattr(agent_loop_module, "dispatch_tool_calls", stalled_dispatch)
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(assistant_persisted.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)

    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
    messages = [
        message for message in branch_messages(store) if message.tool_result is not None
    ]
    assert len(messages) == len(calls)
    assert {message.tool_result.tool_call_id for message in messages} == {
        call.id for call in calls
    }
    assert all(message.tool_result.is_canceled for message in messages)
    store.close()
    reopened = ConversationStore(tmp_path)
    assert (await reopened.pending_approval_page()).items == ()
    await loop.close()
    reopened.close()


@pytest.mark.asyncio
async def test_generator_exit_before_tool_dispatch_persists_canceled_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [
        ToolCall("call-generator-exit-1", "echo", {}),
        ToolCall("call-generator-exit-2", "echo", {}),
    ]
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=store)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=calls)]),
        store,
        tools={"echo": lambda _: "must not run"},
        approval_policy=policy,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    class GeneratorExitDispatch:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise GeneratorExit

        async def aclose(self):
            return None

    monkeypatch.setattr(
        agent_loop_module,
        "dispatch_tool_calls",
        lambda *args, **kwargs: GeneratorExitDispatch(),
    )
    with pytest.raises(GeneratorExit):
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
    receipts = [
        message for message in branch_messages(store) if message.tool_result is not None
    ]
    assert len(receipts) == len(calls)
    assert {message.tool_result.tool_call_id for message in receipts} == {
        call.id for call in calls
    }
    assert all(message.tool_result.is_canceled for message in receipts)
    store.close()
    reopened = ConversationStore(tmp_path)
    assert (await reopened.pending_approval_page()).items == ()
    await loop.close()
    reopened.close()


@pytest.mark.asyncio
async def test_notification_batch_reaches_provider_context(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("follow up", origin=MessageOrigin.USER))

    assert any(
        message.metadata.get("zeta_event") == "agent_notifications"
        for message in backend.calls[0][0]
    )
    assert store.agent_notifications() == []
    await loop.close()


@pytest.mark.asyncio
async def test_aborted_notification_wake_keeps_unacknowledged_notifications_pending(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done 1",
    )
    loop = AgentLoop(
        FakeBackend([ScriptedTurn([TextContent("ack")])]),
        store,
        skill_catalog=SkillCatalog.empty(),
    )
    wake = asyncio.Event()
    loop.set_background_wake_callback(wake.set)

    appended_during_wake = False

    async def consume() -> None:
        nonlocal appended_during_wake
        task = asyncio.current_task()
        assert task is not None
        async for event in loop.run_notification_turn():
            if (
                event.type is StreamEventType.AGENT_NOTIFICATION
                and not appended_during_wake
            ):
                appended_during_wake = True
                seed_completion(store,
                    "child-2",
                    child_session_path="/tmp/child-2",
                    description="child",
                    status="completed",
                    text="done 2",
                )
                loop.notify_background_persisted()
                task.cancel()

    wake_task = asyncio.create_task(consume())
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(wake_task, 10)
    try:
        # the abort came after acceptance but before the acknowledgement
        assert [entry.data["text"] for entry in store.agent_notifications()] == [
            "done 1",
            "done 2",
        ]
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in branch_messages(store)
            )
            == 1
        )
        assert wake.is_set()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_failed_notification_wake_commits_durable_batch(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    loop = AgentLoop(
        FakeBackend([ScriptedTurn()], close_error=RuntimeError("boom")),
        store,
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_notification_turn())

    assert any(event.type is StreamEventType.ERROR for event in events)
    assert store.agent_notifications() == []
    assert (
        sum(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in branch_messages(store)
        )
        == 1
    )
    assert loop.notification_turn_state == "idle"
    await loop.close()


@pytest.mark.asyncio
async def test_notification_completion_during_wake_waits_for_next_idle_epoch(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="first",
    )
    serialized_calls = 0

    def serialize(
        _messages: Sequence[Message], _schemas: Sequence[ToolSchema]
    ) -> bytes:
        nonlocal serialized_calls
        serialized_calls += 1
        if serialized_calls == 1:
            seed_completion(store,
                "child-2",
                child_session_path="/tmp/child-2",
                description="child",
                status="completed",
                text="second",
            )
            loop.notify_background_persisted()
        return b"request"

    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first response")]),
            ScriptedTurn([TextContent("second response")]),
        ],
        request_serializer=serialize,
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    events = await _collect(loop.run_notification_turn())

    assert len(backend.calls) == 1
    assert [
        event.data["child_instance_id"]
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ] == ["child-1"]
    assert [
        entry.data["child_instance_id"] for entry in store.agent_notifications()
    ] == ["child-2"]
    assert not any(
        event.type is StreamEventType.ERROR
        and event.error is not None
        and event.error.code == "max_turns"
        for event in events
    )
    await loop.close()


@pytest.mark.asyncio
async def test_background_multibyte_receipt_fits_persisted_limit(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    backend.child_text = "😀" * 1_800
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    background_events: list[StreamEvent] = []
    background_event_ready = asyncio.Event()

    def record_background_event(event: StreamEvent) -> None:
        background_events.append(event)
        if event.type is StreamEventType.TOOL_EXECUTION_END:
            background_event_ready.set()

    loop.set_background_event_sink(record_background_event)

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    backend.release_child.set()
    terminal = await _wait_for_background_event(
        background_events, StreamEventType.TOOL_EXECUTION_END, background_event_ready
    )
    assert terminal.tool_result is not None
    assert terminal.tool_result.content.count("error=false") == 1
    assert terminal.tool_result.content.count("canceled=false") == 1
    notification = store.agent_notifications(pending_only=False)[0]
    notification_row = next(
        row
        for row in store.path.read_bytes().splitlines()
        if b'"type":"notification"' in row
    )
    assert len(notification_row) <= 10_000
    assert notification.data["text"].count("error=false") == 1
    assert notification.data["text"].count("canceled=false") == 1
    persisted = Message(
        MessageRole.TOOL_RESULT,
        [TextContent(terminal.tool_result.content)],
        tool_result=terminal.tool_result,
    )
    assert (
        len(json.dumps(persisted.to_dict(), ensure_ascii=False).encode("utf-8"))
        <= 10_000
    )
    await loop.close()


@pytest.mark.asyncio
async def test_background_large_configured_receipt_fits_notification_store(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    prioritized_tail = "reply-priority-tail"
    backend.child_text = "x" * 20_000 + prioritized_tail
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(
        tmp_path,
        max_output_chars=50_000,
        skill_catalog=SkillCatalog.empty(),
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    backend.release_child.set()
    await wait_background_owner(loop)
    notification = store.agent_notifications(pending_only=False)[-1]
    assert notification.data["status"] == "completed"

    text = notification.data["text"]
    assert len(text) <= MAX_AGENT_NOTIFICATION_TEXT
    assert prioritized_tail in text
    assert "[earlier report truncated]" in text
    assert text.count("error=false") == 1
    assert text.count("canceled=false") == 1
    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    assert reopened.agent_notifications(pending_only=False)[0].data["text"] == text
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    lifecycle = child.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["final_result"] == text
    child.close()
    reopened.close()
    await loop.close()


@pytest.mark.asyncio
async def test_notification_during_wake_setup_waits_for_next_delivery(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="first",
    )
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first response")]),
            ScriptedTurn([TextContent("second response")]),
        ]
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    async def delayed_setup() -> None:
        seed_completion(store,
            "child-2",
            child_session_path="/tmp/child-2",
            description="child",
            status="completed",
            text="second",
        )

    loop.ensure_mcp_servers_for_dispatch = delayed_setup
    events = await _collect(loop.run_notification_turn())

    notification_events_seen = [
        event.data["child_instance_id"]
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ]
    assert notification_events_seen == ["child-1"]
    assert len(backend.calls) == 1
    wake_batches = [
        [entry["child_instance_id"] for entry in message.metadata["notifications"]]
        for message in backend.calls[0][0]
        if message.metadata.get("zeta_event") == "agent_notifications"
    ]
    assert wake_batches == [["child-1"]]
    assert [row.data["child_instance_id"] for row in store.agent_notifications()] == ["child-2"]
    await loop.close()


@pytest.mark.asyncio
async def test_background_completion_during_setup_is_drained_at_turn_start(
    tmp_path: Path,
) -> None:
    # A failed child is urgent at root, so its completion still enters the turn.
    backend = BackgroundBackend([_background_agent_call()])
    backend.child_fails = True
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skip_mcp_mount=True,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    setup_started = asyncio.Event()

    committed = asyncio.Event()

    def watch_terminal(event: StreamEvent) -> None:
        # The terminal row carries the receipt id only after the receipt commits.
        if event.type is StreamEventType.TOOL_EXECUTION_END and event.data.get("notification_id"):
            committed.set()

    loop.set_background_event_sink(watch_terminal)

    async def delayed_setup() -> None:
        setup_started.set()
        backend.release_child.set()
        await await_or_fail(committed.wait(), what="failed child completion")

    loop.ensure_mcp_servers_for_dispatch = delayed_setup
    events = await await_or_fail(
        _collect(loop.run_turn("follow up", origin=MessageOrigin.USER)), what="follow-up turn"
    )

    assert setup_started.is_set()
    receipt = next(
        event for event in events if event.type is StreamEventType.AGENT_NOTIFICATION
    )
    assert receipt.data["status"] == "error"
    assert receipt.data["child_category"] == "failed"
    assert events[0].type is StreamEventType.AGENT_START
    assert store.agent_notifications() == []
    await loop.close()


@pytest.mark.asyncio
async def test_background_completion_leaves_no_pending_abort_waiter(
    tmp_path: Path,
) -> None:
    baseline = set(asyncio.all_tasks())
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    assert not [
        task for task in asyncio.all_tasks() if task not in baseline and not task.done()
    ]
    await loop.close()


@pytest.mark.asyncio
async def test_parent_abort_cancels_background_agent(tmp_path: Path) -> None:
    call = _background_agent_call()
    backend = BackgroundBackend([call])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    background_events: list[StreamEvent] = []
    background_event_ready = asyncio.Event()

    def record_background_event(event: StreamEvent) -> None:
        background_events.append(event)
        if event.type is StreamEventType.TOOL_EXECUTION_END:
            background_event_ready.set()

    loop.set_background_event_sink(record_background_event)

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    loop.abort()
    terminal = await _wait_for_background_event(
        background_events, StreamEventType.TOOL_EXECUTION_END, background_event_ready
    )
    notification = store.agent_notifications(pending_only=False)[-1]
    assert notification.data["status"] == "canceled"
    assert "parent session exited" not in notification.data["text"]
    # test-contract: durability the terminal receipt has one copy of each status flag.
    assert notification.data["text"].count("error=false") == 1
    assert notification.data["text"].count("canceled=true") == 1
    assert terminal.tool_result is not None
    assert terminal.tool_result.is_error is False
    assert terminal.tool_result.is_canceled is True
    rendered = render_event(terminal)
    assert rendered is not None
    assert "canceled" in rendered.plain
    assert "error=" not in rendered.plain
    assert "canceled=" not in rendered.plain
    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child_store.agent_canceled() == {
        "tool_call_id": call.id,
        "content": "tool execution canceled",
    }
    lifecycle = child_store.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["state"] == "canceled"
    assert lifecycle["final_result"] == notification.data["text"]
    assert lifecycle.get("final_result_is_receipt") is True
    await loop.close()


@pytest.mark.asyncio
async def test_abort_during_next_request_preparation_skips_provider_dispatch(
    tmp_path: Path,
) -> None:
    call = ToolCall("first-tool", "echo", {})
    next_reply = "the next run completed"
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn([TextContent(next_reply)]),
        ]
    )
    loop = AgentLoop(
        backend,
        ConversationStore(tmp_path),
        tools={"echo": lambda _: "done"},
        max_turns=2,
        skill_catalog=SkillCatalog.empty(),
    )
    request_preparation_started = asyncio.Event()
    allow_request_preparation = asyncio.Event()
    assemble_calls = 0
    original_assemble = loop.context_assembler.assemble

    async def pause_second_request(*args, **kwargs):
        nonlocal assemble_calls
        assemble_calls += 1
        if assemble_calls == 2:
            request_preparation_started.set()
            await asyncio.wait_for(allow_request_preparation.wait(), 10)
        return await original_assemble(*args, **kwargs)

    # test-contract: seam force abort after turn admission and before provider dispatch
    loop.context_assembler.assemble = pause_second_request  # type: ignore[method-assign]
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await asyncio.wait_for(request_preparation_started.wait(), 10)
        loop.abort()
        allow_request_preparation.set()
        await asyncio.wait_for(run, 10)
        assert len(backend.calls) == 1

        next_events = await _collect(
            loop.run_turn("after abort", origin=MessageOrigin.USER)
        )
        assert [
            event.type
            for event in next_events
            if event.type
            in {StreamEventType.TURN_START, StreamEventType.TURN_END}
        ] == [StreamEventType.TURN_START, StreamEventType.TURN_END]
        assert len(backend.calls) == 2
        assert next_reply in json.dumps(
            [message.to_dict() for message in branch_messages(loop.store)]
        )
    finally:
        allow_request_preparation.set()
        if not run.done():
            run.cancel()
        await asyncio.wait_for(asyncio.gather(run, return_exceptions=True), 10)
        await loop.close()


@pytest.mark.asyncio
async def test_parent_abort_cancels_background_grandchild(
    tmp_path: Path,
) -> None:
    backend = NestedBackgroundBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.grandchild_started.wait(), timeout=10)
    loop.abort()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "canceled"
    )

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    grandchild_store = ConversationStore(
        child_store.session_dir / "agents", session_id="1"
    )
    child_store.refresh()
    grandchild_store.refresh()
    child_notifications = child_store.agent_notifications(pending_only=False)
    assert child_notifications[0].data["status"] == "canceled"
    assert grandchild_store.agent_canceled() == {
        "tool_call_id": "grandchild",
        "content": "tool execution canceled",
    }
    assert not store.agent_children()
    await loop.close()


@pytest.mark.asyncio
async def test_parent_routing_lives_until_grandchild_cancellation_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = NestedBackgroundBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    owner = loop._background_owner
    parent_id = f"{store.session_id}:1"
    grandchild_id = f"{parent_id}:1"
    grandchild_publication_started = asyncio.Event()
    parent_waiting = asyncio.Event()
    release_grandchild_publication = asyncio.Event()
    original_publish = owner.conversation_channel.publish_completion
    original_wait = owner.wait_for_descendant_watchers

    async def hold_grandchild_publication(**kwargs):
        if kwargs["child_instance_id"] == grandchild_id:
            grandchild_publication_started.set()
            await await_or_fail(
                release_grandchild_publication.wait(), what="release grandchild publication"
            )
        return await original_publish(**kwargs)

    async def observe_parent_wait(instance_id: str) -> None:
        if instance_id == parent_id:
            parent_waiting.set()
        await original_wait(instance_id)

    monkeypatch.setattr(
        owner.conversation_channel, "publish_completion", hold_grandchild_publication
    )
    monkeypatch.setattr(owner, "wait_for_descendant_watchers", observe_parent_wait)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(backend.grandchild_started.wait(), what="grandchild start")
        loop.abort()
        await await_or_fail(
            grandchild_publication_started.wait(), what="grandchild publication start"
        )
        await await_or_fail(parent_waiting.wait(), what="parent waiting for descendants")
        # Watchers defer cancellation through publication. Release our gate
        # before waiting for them.
        release_grandchild_publication.set()
        await await_or_fail(owner.wait(), what="background watchers")

        child_store = ConversationStore(store.session_dir / "agents", session_id="1")
        try:
            notifications = child_store.agent_notifications(pending_only=False)
            assert [notification.data["status"] for notification in notifications] == [
                "canceled"
            ]
        finally:
            child_store.close()
    finally:
        release_grandchild_publication.set()
        await await_or_fail(loop.close(), what="agent loop close")


@pytest.mark.asyncio
async def test_foreground_cancel_cancels_owned_background_descendant_only(
    tmp_path: Path,
) -> None:
    backend = ForegroundNestedBackgroundBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )

    await asyncio.wait_for(backend.grandchild_started.wait(), timeout=10)
    sibling_done = asyncio.Event()
    sibling_task = asyncio.create_task(asyncio.wait_for(sibling_done.wait(), 10))
    loop._background_owner.register(
        "root:sibling",
        sibling_task.cancel,
        sibling_task,
        parent_store=store,
    )
    foreground_handle = f"{store.session_id}:1"
    loop._background_owner.cancel_subtree(foreground_handle)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    grandchild_store = ConversationStore(
        store.session_dir / "agents" / "1" / "agents", session_id="1"
    )
    assert grandchild_store.agent_canceled() == {
        "tool_call_id": "grandchild",
        "content": "tool execution canceled",
    }
    assert not sibling_task.done()
    loop._background_owner.cancel("root:sibling", "unspecified")
    await await_or_fail(
        asyncio.gather(sibling_task, return_exceptions=True),
        what="sibling task cleanup",
    )
    grandchild_store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_foreground_cancel_wins_when_child_finishes_before_cancel_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Forced order: the grandchild's cancel frees the child's finish gate, so the
    # child finishes normally before its own durable cancel write returns.
    child_returned = asyncio.Event()
    consume_child = agent_runner_module.consume_child

    async def tracked_consume(child_loop, *args, **kwargs):
        try:
            return await consume_child(child_loop, *args, **kwargs)
        finally:
            if child_loop.agent_depth == 1:
                child_returned.set()

    mark = ConversationStore.mark_agent_canceled_async

    async def held_mark(self, tool_call_id, **kwargs):
        if tool_call_id == "child":
            await await_or_fail(child_returned.wait(), what="foreground child return")
        await mark(self, tool_call_id, **kwargs)

    monkeypatch.setattr(agent_runner_module, "consume_child", tracked_consume)
    monkeypatch.setattr(ConversationStore, "mark_agent_canceled_async", held_mark)
    backend = ForegroundNestedBackgroundBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await await_or_fail(backend.grandchild_started.wait(), what="grandchild start")
        loop._background_owner.cancel_subtree(f"{store.session_id}:1")
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="canceled parent turn")
        result = store.tool_result("child")
        assert result is not None and "canceled=true" in result.content, result
    finally:
        task.cancel()
        await await_or_fail(
            asyncio.gather(task, return_exceptions=True), what="parent turn cleanup"
        )
        await loop.close()
        store.close()


async def _finish_gate_before_end_turn(
    backend: FinishGateBackend,
    gate_engaged: asyncio.Event,
    release_gate_engagement: asyncio.Event,
    task: asyncio.Task[list[object]],
    dump_order: Callable[[], str],
) -> None:
    await await_or_fail(backend.grandchild_started.wait(), what="grandchild start")
    await await_or_fail(
        backend.child_final_attempt_served.wait(), what="child final attempt"
    )
    await await_or_fail(gate_engaged.wait(), what="finish-gate engagement")
    backend.release_grandchild.set()
    release_gate_engagement.set()
    backend.release_gate_check.set()
    await await_or_fail(backend.gate_seen.wait(), what="finish-gate model turn")
    assert backend.gate_calls >= 1
    await await_or_fail(task, what=dump_order)


async def _finish_gate_before_gate(
    backend: FinishGateBackend,
    release_gate_engagement: asyncio.Event,
    task: asyncio.Task[list[object]],
    dump_order: Callable[[], str],
) -> None:
    await await_or_fail(backend.grandchild_started.wait(), what="grandchild start")
    backend.release_grandchild.set()
    await await_or_fail(
        backend.grandchild_completion_published.wait(),
        what="grandchild completion publication",
    )
    release_gate_engagement.set()
    backend.release_gate_check.set()
    await await_or_fail(task, what=dump_order)


async def _finish_gate_after_gate(
    backend: FinishGateBackend,
    gate_engaged: asyncio.Event,
    release_gate_engagement: asyncio.Event,
    task: asyncio.Task[list[object]],
) -> None:
    await await_or_fail(gate_engaged.wait(), what="finish-gate engagement")
    release_gate_engagement.set()
    await await_or_fail(
        backend.gate_check_started.wait(), what="finish-gate check"
    )
    assert not backend.gate_seen.is_set()
    backend.release_gate_check.set()
    await await_or_fail(backend.gate_seen.wait(), what="finish-gate model turn")
    assert not task.done()


async def _run_child_finish_gate_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch | None,
    release_order: str | None,
) -> None:
    if release_order is None:
        release_order = "before_gate"
    backend = FinishGateBackend("wait", hold_gate_check=monkeypatch is not None)
    backend.request_limit = 6
    original_finish_lifecycle = ConversationStore.finish_agent_lifecycle

    def finish_lifecycle_barrier(
        store: ConversationStore, state: str, **kwargs: object
    ) -> None:
        original_finish_lifecycle(store, state, **kwargs)
        if state == "completed":
            backend.grandchild_completion_published.set()

    if monkeypatch is not None:
        monkeypatch.setattr(
            ConversationStore,
            "finish_agent_lifecycle",
            finish_lifecycle_barrier,
        )
    gate_engaged = asyncio.Event()
    release_gate_engagement = asyncio.Event()
    if monkeypatch is None:
        gate_engaged.set()
        release_gate_engagement.set()
    original_run_finish_gate = agent_runner_module.run_finish_gate

    async def hold_gate_engagement(*args: object, **kwargs: object) -> FinishGateResult:
        gate_engaged.set()
        await await_or_fail(
            release_gate_engagement.wait(), what="release_gate_engagement.wait()"
        )
        return await original_run_finish_gate(*args, **kwargs)

    if monkeypatch is not None:
        monkeypatch.setattr(agent_runner_module, "run_finish_gate", hold_gate_engagement)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    child_store: ConversationStore | None = None
    expect_gate_call = release_order != "before_end_turn"

    def dump_order() -> str:
        if child_store is not None:
            child_store.refresh()
        print(
            "finish-gate order dump",
            release_order,
            "lifecycle=",
            child_store.agent_lifecycle() if child_store is not None else None,
            "task_done=",
            task.done(),
            "running_tasks=",
            loop.tool_registry.background_tasks.running_count,
            "registry=",
            loop.tool_registry.background_tasks.snapshot(),
            "grandchild_started=",
            backend.grandchild_started.is_set(),
            "gate_engaged=",
            gate_engaged.is_set(),
            "gate_seen=",
            backend.gate_seen.is_set(),
            "child_turn_returned=",
            backend.child_turn_returned.is_set(),
        )
        return "finish-gate order completion"

    try:
        if monkeypatch is None:
            backend.release_grandchild.set()
            await await_or_fail(task, what="finish-gate completion")
        elif release_order == "before_end_turn":
            await _finish_gate_before_end_turn(
                backend,
                gate_engaged,
                release_gate_engagement,
                task,
                dump_order,
            )
        elif release_order == "before_gate":
            await await_or_fail(gate_engaged.wait(), what="finish-gate engagement")
            await _finish_gate_before_gate(
                backend, release_gate_engagement, task, dump_order
            )
        else:
            await _finish_gate_after_gate(
                backend, gate_engaged, release_gate_engagement, task
            )
        child_store = ConversationStore(store.session_dir / "agents", session_id="1")
        if expect_gate_call:
            gate_message = next(
                message
                for message in branch_messages(child_store)
                if message.metadata.get("zeta_event") == "agent_finish_gate"
            )
            assert gate_message.metadata["zeta.origin"] == MessageOrigin.HARNESS_NUDGE.value
            assert "collect evidence" in next(
                block.text
                for block in gate_message.content
                if isinstance(block, TextContent)
            )

        child_store.close()
        child_store = None
        backend.release_grandchild.set()
        await await_or_fail(task, what="finish-gate completion")

        child_store = ConversationStore(store.session_dir / "agents", session_id="1")
        lifecycle = child_store.agent_lifecycle()
        assert lifecycle is not None
        assert backend.completion_notification_text is not None
        assert lifecycle["final_result"].startswith(
            backend.completion_notification_text
        )
        assert "Background updates only." in backend.completion_notification_text
        assert "evidence ready" in backend.completion_notification_text
        assert lifecycle["final_result"].count("evidence ready") == 1
        assert backend.child_final_responses.index("premature child answer") < (
            backend.child_final_responses.index(backend.completion_notification_text)
        )
        assert not store.agent_children()
    finally:
        if child_store is not None:
            child_store.close()
        if not task.done():
            task.cancel()
        await await_or_fail(
            asyncio.gather(task, return_exceptions=True),
            what="finish-gate task cleanup",
        )
        store.close()
        await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("release_order", ["before_end_turn", "before_gate", "after_gate"])
async def test_child_finish_gate_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_order: str
) -> None:
    await _run_child_finish_gate_order(tmp_path, monkeypatch, release_order)


@pytest.mark.asyncio
async def test_child_finish_gate_waits_for_grandchild_and_merges_result(
    tmp_path: Path,
) -> None:
    await _run_child_finish_gate_order(tmp_path, None, None)


@pytest.mark.asyncio
async def test_post_cap_question_answer_completion_uses_three_causal_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = ConversationFinishGateBackend()
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    terminal_published = asyncio.Event()
    event_loop = asyncio.get_running_loop()
    original_finish_lifecycle = ConversationStore.finish_agent_lifecycle
    background_events: list[StreamEvent] = []
    background_event_ready = asyncio.Event()

    def observe_terminal_lifecycle(store_self, *args, **kwargs):
        result = original_finish_lifecycle(store_self, *args, **kwargs)
        if store_self is not store:
            event_loop.call_soon_threadsafe(terminal_published.set)
        return result

    def record_background_event(event: StreamEvent) -> None:
        background_events.append(event)
        if event.type is StreamEventType.TOOL_EXECUTION_END:
            background_event_ready.set()

    observe_terminal_lifecycle.__name__ = "finish_agent_lifecycle"
    monkeypatch.setattr(
        ConversationStore, "finish_agent_lifecycle", observe_terminal_lifecycle
    )
    loop.set_background_event_sink(record_background_event)
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    # test-contract: seam placeholder task models live work
    gate_wait = asyncio.create_task(backend.gate_seen.wait())
    # test-contract: seam placeholder task models live work
    terminal_wait = asyncio.create_task(terminal_published.wait())
    done, pending = await asyncio.wait(
        {gate_wait, terminal_wait}, timeout=10, return_when=asyncio.FIRST_COMPLETED
    )
    assert gate_wait in done
    assert terminal_wait not in done
    for task in pending:
        task.cancel()
    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 10)
    # test-contract: seam placeholder task models live work
    question_wait = asyncio.create_task(backend.question_published.wait())
    # test-contract: seam placeholder task models live work
    terminal_wait = asyncio.create_task(terminal_published.wait())
    done, pending = await asyncio.wait(
        {question_wait, terminal_wait}, timeout=10, return_when=asyncio.FIRST_COMPLETED
    )
    assert question_wait in done
    assert terminal_wait not in done
    for task in pending:
        task.cancel()
    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 10)
    await asyncio.wait_for(backend.notification_turn_started.wait(), 10)
    child_handle = max(store.agent_children(), key=lambda handle: handle.count(":"))
    assert isinstance(await send_to_run(
        store,
        child_handle,
        "queued follow-up",
        owner=loop._background_owner,
        channel=loop._background_owner.conversation_channel,
    ), FollowUpQueued)
    backend.release_notification_turn.set()

    await _wait_for_background_event(
        background_events, StreamEventType.TOOL_EXECUTION_END, background_event_ready
    )
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    assert backend.notification_turns == 1
    assert backend.follow_up_seen
    assert backend.gate_turns == 1

    backend.release_grandchild.set()
    await wait_background_owner(loop)
    await loop.close()


@pytest.mark.asyncio
async def test_close_cancels_adopted_grandchild_after_child_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FinishGateBackend("handoff", background_child=True)
    # This test exercises cancel-on-close before the recovery epoch.
    tmp_path.mkdir(mode=0o700, exist_ok=True)

    (tmp_path / "storage-format.json").write_text('{"writer_epoch":12}\n')
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    owner = loop._background_owner
    completion_published = asyncio.Event()
    release_child_watcher = asyncio.Event()
    cancellation_requested = asyncio.Event()
    original_publish = owner.conversation_channel.publish_completion
    original_cancel_all = owner.cancel_all
    original_create_task = AgentLoop._create_task

    async def pause_after_publication(**kwargs):
        notification = await original_publish(**kwargs)
        if kwargs["child_instance_id"].count(":") == 1:
            completion_published.set()
            await await_or_fail(release_child_watcher.wait(), what="release child publication")
        return notification

    hold_child_loop = asyncio.Event()

    async def hold_child_loop_cancellation(coroutine):
        try:
            await await_or_fail(hold_child_loop.wait(), what="release child-local cleanup")
        finally:
            coroutine.close()

    def create_task(loop_self, coroutine):
        if loop_self.agent_depth == 1 and coroutine.cr_code.co_name in {
            "confirm_child_cancel",
            "cleanup_canceled_child",
        }:
            return original_create_task(
                loop_self, hold_child_loop_cancellation(coroutine)
            )
        return original_create_task(loop_self, coroutine)

    def signal_cancellation(*args, **kwargs) -> None:
        original_cancel_all(*args, **kwargs)
        cancellation_requested.set()

    monkeypatch.setattr(
        owner.conversation_channel, "publish_completion", pause_after_publication
    )
    monkeypatch.setattr(AgentLoop, "_create_task", create_task)
    monkeypatch.setattr(
        owner, "cancel_all", create_autospec(original_cancel_all, side_effect=signal_cancellation)
    )

    closing = None
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(completion_published.wait(), what="child publishes completion")
        grandchild_id, = (run_id for run_id in owner.active_instance_ids if run_id.count(":") == 2)
        assert owner.controls_child(store, grandchild_id)
        grandchild_store = owner._child_stores[grandchild_id]
        closing = asyncio.create_task(loop.close())

        # Watch close itself too, so a premature exception cannot look like a stuck wake.
        async def release_on_cancellation():
            await await_or_fail(cancellation_requested.wait(), what="root requested child cancellation")
            release_child_watcher.set()

        async with asyncio.TaskGroup() as group:
            group.create_task(release_on_cancellation())
            group.create_task(await_or_fail(closing, what="close joins adopted child"))
        assert grandchild_store.agent_lifecycle()["state"] == "canceled"
        assert grandchild_store.directory_fd == -1
        assert not owner.running
    finally:
        release_child_watcher.set()
        backend.release_grandchild.set()
        if closing is not None:
            await await_or_fail(
                asyncio.gather(closing, return_exceptions=True), what="drain root close task"
            )
        else:
            await await_or_fail(loop.close(), what="close after failed setup")
        await await_or_fail(owner.wait(), what="drain background owner")
        hold_child_loop.set()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["agent_cancel", "parent_abort", "close"])
async def test_owned_work_cancellation_controls_remain_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control: str,
) -> None:
    await test_child_finish_gate_model_bound_waits_for_grandchild(tmp_path / "model")
    control_path = tmp_path / "control"
    if control == "agent_cancel":
        await test_foreground_cancel_cancels_owned_background_descendant_only(
            control_path
        )
    elif control == "parent_abort":
        await test_parent_abort_cancels_background_grandchild(control_path)
    else:
        await test_close_cancels_adopted_grandchild_after_child_publication(
            control_path, monkeypatch
        )
    if control == "close":
        lifecycle_paths = tuple(control_path.rglob("agent_lifecycle.json"))
        assert lifecycle_paths
        assert any(
            json.loads(path.read_text()).get("final_result_is_receipt") is True
            for path in lifecycle_paths
        )


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_follow_up_wakes_worker_waiting_in_finish_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FollowUpFinishGateBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.gate_started.wait(), 10)
    waiting_for_follow_up = asyncio.Event()
    channel = loop._background_owner.conversation_channel
    completion_published = _watch_finish_gate_completion(monkeypatch, channel)
    original_wait = channel.wait

    async def wait_for_follow_up(instance_id: str) -> None:
        waiting_for_follow_up.set()
        await original_wait(instance_id)

    monkeypatch.setattr(channel, "wait", wait_for_follow_up)
    child_handle = next(iter(store.agent_children()))
    try:
        backend.release_gate_turn.set()
        await asyncio.wait_for(waiting_for_follow_up.wait(), 10)
        assert isinstance(await send_to_run(
            store,
            child_handle,
            "follow-up while waiting",
            owner=loop._background_owner,
            channel=channel,
        ), FollowUpQueued)

        await asyncio.wait_for(backend.follow_up_processed.wait(), 10)
        assert backend.follow_up_prompts == ["follow-up while waiting"]
        await asyncio.wait_for(completion_published.wait(), 10)
        assert _board_only_completion(store).data["status"] == "completed"
    finally:
        backend.release_grandchild.set()
        channel.wake(child_handle)
        try:
            await wait_background_owner(loop)
        finally:
            try:
                await loop.close()
            finally:
                store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_follow_up_after_finish_gate_queue_check_is_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FollowUpFinishGateBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.gate_started.wait(), 10)
    channel = loop._background_owner.conversation_channel
    completion_published = _watch_finish_gate_completion(monkeypatch, channel)
    child_handle = next(iter(store.agent_children()))
    flow = channel._delivery_targets[child_handle].flow
    original_admit_terminal = flow.admit_terminal
    queue_checked = asyncio.Event()
    release_queue_check = asyncio.Event()

    async def pause_after_empty_queue(
        intent: pending_delivery_module.TerminalIntent,
    ) -> pending_delivery_module.TerminalResult:
        result = await original_admit_terminal(intent)
        if intent == "finish_gate_wait" and not result.pending:
            queue_checked.set()
            await asyncio.wait_for(release_queue_check.wait(), 10)
        return result

    monkeypatch.setattr(flow, "admit_terminal", pause_after_empty_queue)
    try:
        backend.release_gate_turn.set()
        await asyncio.wait_for(queue_checked.wait(), 10)
        assert isinstance(await send_to_run(
            store,
            child_handle,
            "follow-up after queue check",
            owner=loop._background_owner,
            channel=channel,
        ), FollowUpQueued)
        release_queue_check.set()

        await asyncio.wait_for(backend.follow_up_processed.wait(), 10)
        assert backend.follow_up_prompts == ["follow-up after queue check"]
        await asyncio.wait_for(completion_published.wait(), 10)
        assert _board_only_completion(store).data["status"] == "completed"
    finally:
        backend.release_grandchild.set()
        release_queue_check.set()
        channel.wake(child_handle)
        try:
            await wait_background_owner(loop)
        finally:
            try:
                await loop.close()
            finally:
                store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_follow_up_between_gate_turns_is_delivered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FollowUpFinishGateBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    channel = loop._background_owner.conversation_channel
    completion_published = _watch_finish_gate_completion(monkeypatch, channel)
    before_wait = asyncio.Event()
    release_wait = asyncio.Event()
    original_wait = channel.wait

    async def pause_before_wait(instance_id: str) -> None:
        before_wait.set()
        await asyncio.wait_for(release_wait.wait(), 10)
        await original_wait(instance_id)

    monkeypatch.setattr(channel, "wait", pause_before_wait)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.gate_started.wait(), 10)
        child_handle = next(iter(store.agent_children()))
        backend.release_gate_turn.set()
        await asyncio.wait_for(before_wait.wait(), 10)
        assert isinstance(await send_to_run(
            store,
            child_handle,
            "follow-up between gate turns",
            owner=loop._background_owner,
            channel=channel,
        ), FollowUpQueued)
        release_wait.set()

        await asyncio.wait_for(backend.follow_up_processed.wait(), 10)
        await asyncio.wait_for(completion_published.wait(), 10)
        assert _board_only_completion(store).data["status"] == "completed"
        assert backend.follow_up_prompts == ["follow-up between gate turns"]
    finally:
        release_wait.set()
        backend.release_grandchild.set()
        channel.wake(next(iter(store.agent_children()), None))
        try:
            await wait_background_owner(loop)
        finally:
            try:
                await loop.close()
            finally:
                store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_pending_follow_up_is_processed_before_finish_gate_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FollowUpFinishGateBackend()
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_timeout=60)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )

    waiting_for_follow_up = asyncio.Event()
    channel = owner.conversation_channel
    completion_published = _watch_finish_gate_completion(monkeypatch, channel)
    original_wait = channel.wait

    async def wait_for_follow_up(instance_id: str) -> None:
        waiting_for_follow_up.set()
        await original_wait(instance_id)

    monkeypatch.setattr(channel, "wait", wait_for_follow_up)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.gate_started.wait(), 10)
        backend.release_gate_turn.set()
        # Send only once the child is waiting. Runner speed must not decide
        # whether the follow-up arrives before an artificially tiny deadline.
        await asyncio.wait_for(waiting_for_follow_up.wait(), 10)
        child_handle = next(iter(store.agent_children()))
        assert isinstance(await send_to_run(
            store,
            child_handle,
            "follow-up before bound",
            owner=owner,
            channel=channel,
        ), FollowUpQueued)

        await asyncio.wait_for(backend.follow_up_processed.wait(), 10)
        assert backend.follow_up_prompts == ["follow-up before bound"]
        await asyncio.wait_for(completion_published.wait(), 10)
        assert _board_only_completion(store).data["status"] == "completed"
    finally:
        backend.release_gate_turn.set()
        backend.release_grandchild.set()
        try:
            await wait_background_owner(loop)
        finally:
            try:
                await loop.close()
            finally:
                store.close()


@pytest.mark.asyncio
async def test_child_finish_gate_cancel_path(tmp_path: Path) -> None:
    backend = FinishGateBackend("cancel")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await asyncio.wait_for(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER)), timeout=2
    )

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    lifecycle = child_store.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["final_result"].startswith("child canceled unused work")
    assert not store.agent_children()
    child_store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_child_finish_gate_explicit_handoff_adopts_grandchild(
    tmp_path: Path,
) -> None:
    backend = FinishGateBackend("handoff")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await asyncio.wait_for(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER)), timeout=2
    )

    marker = next(iter(store.agent_children().values()))
    assert marker["description"] == "collect evidence"
    assert marker["child_session_path"] == str(
        store.session_dir / "agents" / "1" / "agents" / "1"
    )
    assert backend.handoff_schema_seen
    assert not backend.handoff_schema_seen_before_gate
    receipt = store.tool_result("child")
    assert receipt is not None
    assert "This agent lacks the remaining context." in receipt.content
    assert (
        "The adopted child completion receipt in the parent session." in receipt.content
    )
    backend.release_grandchild.set()
    await wait_background_owner(loop)
    notification = store.agent_notifications(pending_only=False)[-1]
    assert notification.data["status"] == "completed"
    assert notification.data["text"].startswith("evidence ready")
    assert notification.data["orphaned_from"] == f"{store.session_id}:1"
    await loop.close()


@pytest.mark.asyncio
async def test_background_nested_agent_handoff_finishes_without_channel_hold(
    tmp_path: Path,
) -> None:
    backend = FinishGateBackend("handoff", background_child=True)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    background_events: list[StreamEvent] = []
    background_event_ready = asyncio.Event()

    def record_background_event(event: StreamEvent) -> None:
        background_events.append(event)
        if event.type is StreamEventType.TOOL_EXECUTION_END:
            background_event_ready.set()

    loop.set_background_event_sink(record_background_event)
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await _wait_for_background_event(
        background_events, StreamEventType.TOOL_EXECUTION_END, background_event_ready
    )
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    marker = next(iter(store.agent_children().values()))
    assert marker["description"] == "collect evidence"

    backend.release_grandchild.set()
    await wait_background_owner(loop)
    await loop.close()


@pytest.mark.asyncio
async def test_child_finish_gate_handoff_requires_reason_and_outputs(
    tmp_path: Path,
) -> None:
    backend = FinishGateBackend("invalid_handoff")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await asyncio.wait_for(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER)), timeout=10
    )

    # The adopted grandchild no longer pins the finished child's store, so read it from disk.
    with ConversationStore(store.session_dir / "agents", session_id="1") as child_store:
        invalid = child_store.tool_result("handoff-grandchild")
    assert invalid is not None
    assert invalid.is_error
    assert "outputs" in invalid.content
    assert store.agent_children()
    backend.release_grandchild.set()
    await asyncio.wait_for(wait_background_owner(loop), timeout=10)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await asyncio.wait_for(loop.close(), timeout=10)


@pytest.mark.asyncio
async def test_child_finish_gate_text_handoff_is_not_control_signal(
    tmp_path: Path,
) -> None:
    backend = FinishGateBackend("text_handoff")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(backend.gate_seen.wait(), timeout=10)
    backend.release_grandchild.set()
    await asyncio.wait_for(task, timeout=10)

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    lifecycle = child_store.agent_lifecycle()
    assert lifecycle is not None
    assert "evidence ready" in lifecycle["final_result"]
    assert not store.agent_children()
    child_store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_finish_gate_cycles_cannot_bypass_model_cap(
    tmp_path: Path,
) -> None:
    backend = FinishGateBackend("poll")
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=3, finish_gate_timeout=60)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )

    root_run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await await_or_fail(
        backend.model_bound_reached.wait(), what="model-bound finish gate"
    )

    assert backend.gate_calls == 3
    assert not root_run.done()
    backend.release_grandchild.set()
    await await_or_fail(root_run, what="model-bound root turn")
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


async def _run_post_cap_tool_cycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    send_fresh_prompt: bool,
) -> PostCapBudgetBackend:
    deadlines = _hold_finish_gate_task_deadlines(
        monkeypatch, hold_child_bound=True
    )
    backend = PostCapBudgetBackend()
    backend.hold_post_cap = send_fresh_prompt
    backend.hold_fresh_prompt = send_fresh_prompt
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1, finish_gate_timeout=60)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        terminal_published = asyncio.Event()
        original_publish = owner.conversation_channel.publish_completion

        async def observe_publish(**kwargs):
            if kwargs["child_instance_id"].count(":") == 1:
                terminal_published.set()
            return await original_publish(**kwargs)

        monkeypatch.setattr(
            owner.conversation_channel, "publish_completion", observe_publish
        )
        await await_or_fail(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER)),
            what="root turn",
        )

        exhausted_wait = asyncio.create_task(
            asyncio.wait_for(backend.post_cap_exhausted.wait(), 10)
        )
        terminal_wait = asyncio.create_task(
            asyncio.wait_for(terminal_published.wait(), 10)
        )
        done, pending = await await_or_fail(
            asyncio.wait(
                {exhausted_wait, terminal_wait}, return_when=asyncio.FIRST_COMPLETED
            ),
            what="post-cap exhaustion or terminal publication",
        )
        assert exhausted_wait in done
        assert terminal_wait not in done
        for task in pending:
            task.cancel()
        await await_or_fail(
            asyncio.gather(*pending, return_exceptions=True),
            what="post-cap wait cleanup",
        )

        child_handle = max(store.agent_children(), key=lambda handle: handle.count(":"))
        if not send_fresh_prompt:
            backend.release_post_cap.set()
        if send_fresh_prompt:
            flow = owner.conversation_channel._delivery_targets[child_handle].flow
            prompt_suppressed = asyncio.Event()
            original_suppress = flow.suppress_pending

            def observe_suppression(staged_ids: tuple[str, ...]) -> None:
                prompt_suppressed.set()
                original_suppress(staged_ids)

            monkeypatch.setattr(flow, "suppress_pending", observe_suppression)
            fresh_response = asyncio.create_task(
                asyncio.wait_for(backend.fresh_prompt_seen.wait(), 10)
            )
            suppressed_response = asyncio.create_task(
                asyncio.wait_for(prompt_suppressed.wait(), 10)
            )
            assert (
                isinstance(await send_to_run(
                    store,
                    child_handle,
                    "fresh external prompt",
                    owner=owner,
                    channel=owner.conversation_channel,
                ), FollowUpQueued)
            )
            backend.release_post_cap.set()
            done, pending = await await_or_fail(
                asyncio.wait(
                    {fresh_response, suppressed_response},
                    return_when=asyncio.FIRST_COMPLETED,
                ),
                what="fresh prompt response or suppression",
            )
            for task in pending:
                task.cancel()
            await await_or_fail(
                asyncio.gather(*pending, return_exceptions=True),
                what="fresh prompt race cleanup",
            )
            assert fresh_response in done
            assert suppressed_response not in done
            # Force the late-edge order deterministically. While the handoff turn
            # is held, arm a notification edge on the child so it is pending the
            # instant the finish gate admits the handoff terminal. Unfixed,
            # run_consumer delivers that notification turn, which re-exposes the
            # already-consumed fresh prompt to the model and re-enters the
            # concluded gate; with the child bound held it never publishes the
            # terminal. The fix finalizes on the notification-only edge at once.
            await owner.conversation_channel.produce_to(
                child_handle, _task_exit_input("late-edge")
            )
            assert flow.has_pending_edge
            backend.release_fresh_prompt.set()

        if not send_fresh_prompt:
            state = next(
                state
                for state, _configured_timeout in deadlines.started
                if deadlines._wakes[id(state)][1] == child_handle
            )
            deadlines.expire_child_bound(state)
        await await_or_fail(
            terminal_published.wait(),
            what=(
                "terminal publication after fresh prompt"
                if send_fresh_prompt
                else "terminal publication after child deadline"
            ),
        )
        backend.release_grandchild.set()
        await await_or_fail(owner.wait(), what="background owner completion")
        return backend
    finally:
        backend.release_post_cap.set()
        backend.release_fresh_prompt.set()
        backend.release_grandchild.set()
        await await_or_fail(loop.close(), what="agent loop close")
        store.close()


@pytest.mark.asyncio
async def test_post_cap_tool_cycle_stops_at_three_causal_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = await _run_post_cap_tool_cycle(
        tmp_path, monkeypatch, send_fresh_prompt=False
    )
    assert backend.gate_calls == 4
    assert not backend.fresh_prompt_seen.is_set()


@pytest.mark.asyncio
async def test_exhausted_tool_edge_plus_fresh_prompt_starts_new_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = await _run_post_cap_tool_cycle(
        tmp_path, monkeypatch, send_fresh_prompt=True
    )
    assert backend.fresh_prompt_seen.is_set()
    # The fresh prompt is handled by exactly one model turn. A late pending edge
    # arriving at/after the finish-gate handoff terminal must not re-run the
    # finished segment (the re-exposed prompt loops and the terminal never
    # publishes).
    assert backend.handoff_turns == 1




_CAUSAL_HELD_TEXT = (
    "the budget of 3 automatic turns after the finish gate is used up. "
    "Input not delivered: it is held for the next message to this agent "
    "and is lost if the agent ends first."
)


def _durable_not_delivered_texts(store: ConversationStore) -> list[str]:
    return [
        entry.data["text"]
        for entry in store.agent_notifications(pending_only=False)
        if entry.data.get("display_only") is True
        and "not delivered" in entry.data.get("text", "")  # a compact completion mirror has no text
    ]


def _not_delivered_texts(events: Sequence[StreamEvent]) -> list[str]:
    return [
        event.data["text"]
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
        and event.data.get("display_only") is True
        and "not delivered" in str(event.data.get("text"))
    ]


@pytest.mark.asyncio
async def test_causal_budget_stop_shows_held_input_as_not_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The input the post-cap budget refuses is shown, wakes nothing, and rides the next message."""

    _hold_finish_gate_task_deadlines(monkeypatch, hold_child_bound=True)
    backend = PostCapBudgetBackend()
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1, finish_gate_timeout=60)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    root_events: list[StreamEvent] = []
    loop.set_background_event_sink(root_events.append)
    try:
        await await_or_fail(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER)),
            what="root turn",
        )
        await await_or_fail(
            backend.post_cap_exhausted.wait(), what="post-cap exhaustion"
        )
        child_handle = max(store.agent_children(), key=lambda handle: handle.count(":"))
        flow = owner.conversation_channel._delivery_targets[child_handle].flow
        suppressed = asyncio.Event()
        original_suppress = flow.suppress_pending

        def observe_suppression(staged_ids: tuple[str, ...]) -> None:
            original_suppress(staged_ids)
            if staged_ids:
                suppressed.set()

        monkeypatch.setattr(flow, "suppress_pending", observe_suppression)
        await await_or_fail(suppressed.wait(), what="causal budget suppression")
        await send_to_run(
            store,
            child_handle,
            "fresh external prompt",
            owner=owner,
            channel=owner.conversation_channel,
        )
        await await_or_fail(backend.fresh_prompt_seen.wait(), what="fresh prompt call")

        notices = _not_delivered_texts(root_events)
        assert notices == [_CAUSAL_HELD_TEXT]
        assert _durable_not_delivered_texts(store) == notices
        # the notice woke nothing: no automatic call after the stop.
        assert backend.gate_calls == 4
        # the held edge result rides the next real message, once.
        (request,) = backend.fresh_requests
        held = [
            message
            for message in request
            if message.metadata.get("zeta_event") == "agent_notifications"
            and "post-cap edge 4" in str(message.to_dict())
        ]
        assert len(held) == 1
    finally:
        backend.release_post_cap.set()
        backend.release_fresh_prompt.set()
        backend.release_grandchild.set()
        owner.cancel_all()
        await await_or_fail(owner.wait(), what="background owner completion")
        await await_or_fail(loop.close(), what="agent loop close")
        for owned_store in owner.conversation_stores():
            owned_store.close()
        store.close()


class CancelledBeforeAnswerBackend(CompletionBackend):
    """The first calls wait until the caller cancels them; later calls answer."""

    def __init__(self, cancelled_calls: int = 2) -> None:
        self.calls = 0
        self.cancelled_calls = cancelled_calls
        self.started = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.calls += 1
        self.started.set()
        if self.calls <= self.cancelled_calls:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("answered")]),
        )


@pytest.mark.asyncio
async def test_top_level_loop_stops_repeated_no_progress_notification_turns(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    backend = CancelledBeforeAnswerBackend()
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        for _ in range(2):
            backend.started.clear()
            run = asyncio.create_task(_collect(loop.run_notification_turn()))
            await await_or_fail(backend.started.wait(), what="provider call started")
            run.cancel()
            await await_or_fail(
                asyncio.gather(run, return_exceptions=True), what="cancelled turn"
            )
        events = await await_or_fail(
            _collect(loop.run_notification_turn()), what="third notification turn"
        )
        assert backend.calls == 2
        errors = [event.error for event in events if event.type is StreamEventType.ERROR]
        assert [error.code for error in errors] == ["no_progress_loop"]
        assert errors[0].message.endswith("it is held and goes with the next message.")
        assert len(store.agent_notifications()) == 1
        # the held notification rides the next real message, once.
        await await_or_fail(
            _collect(loop.run_turn("next", origin=MessageOrigin.USER)), what="next turn"
        )
        assert backend.calls == 3
        assert store.agent_notifications() == []
        assert sum(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in branch_messages(store)
        ) == 1
    finally:
        await await_or_fail(loop.close(), what="agent loop close")
        store.close()


@pytest.mark.asyncio
async def test_no_progress_dispatches_between_committed_items_never_stop(
    tmp_path: Path,
) -> None:
    """One cancelled call, then one saved item, for many cycles: the bound resets each time."""

    cycles = 20
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    backend = CancelledBeforeAnswerBackend(cancelled_calls=cycles)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        for cycle in range(cycles):
            backend.started.clear()
            run = asyncio.create_task(_collect(loop.run_notification_turn()))
            started = asyncio.create_task(
                await_or_fail(backend.started.wait(), what="provider call started")
            )
            await await_or_fail(
                asyncio.wait({run, started}, return_when=asyncio.FIRST_COMPLETED),
                what="provider call or turn end",
            )
            stopped_early = run.done() and not backend.started.is_set()
            run.cancel()
            started.cancel()
            results = await await_or_fail(
                asyncio.gather(run, started, return_exceptions=True),
                what="cancelled turn",
            )
            assert not stopped_early, (
                f"cycle {cycle} stopped: "
                f"{[e.error for e in results[0] if e.type is StreamEventType.ERROR]}"
            )
            store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"progress {cycle}")])
            )
        events = await await_or_fail(
            _collect(loop.run_notification_turn()), what="final notification turn"
        )
        assert [event.error for event in events if event.type is StreamEventType.ERROR] == []
        assert backend.calls == cycles + 1
        assert branch_messages(store)[-1].content == [TextContent("answered")]
    finally:
        await await_or_fail(loop.close(), what="agent loop close")
        store.close()


class _RetryableStall(Exception):
    is_stall = True


class _RetryableProviderError(Exception):
    retryable = True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [AccountCredentialLockTimeoutError, _RetryableStall, _RetryableProviderError],
    ids=["account_lock", "stall", "provider_error"],
)
async def test_completion_retries_do_not_count_as_no_progress_calls(
    tmp_path: Path, failure: type[Exception]
) -> None:
    class Backend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0
            self._completion_wait = no_wait

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            if self.calls <= 2:
                raise failure()
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("answered")]),
            )

    async def no_wait(_delay: float) -> None:
        return None

    backend = Backend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        events = await await_or_fail(
            _collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="turn"
        )
        assert backend.calls == 3
        assert not [event for event in events if event.type is StreamEventType.ERROR]
        assert branch_messages(store)[-1].content == [TextContent("answered")]
    finally:
        await await_or_fail(loop.close(), what="agent loop close")
        store.close()


class RepeatedTimeoutBackend(PostCapBudgetBackend):
    """Each fresh-prompt call outlives the gate's per-turn model bound."""

    def __init__(self) -> None:
        super().__init__()
        self.fresh_calls = 0
        self.third_fresh_call = asyncio.Event()
        self.on_fresh_call: Callable[[], bool] = lambda: False

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        if _user_texts(messages)[-1:] == ["fresh external prompt"]:
            self.fresh_calls += 1
            if self.fresh_calls == 3:
                self.third_fresh_call.set()
            if self.on_fresh_call():
                # the model bound expired before the provider sent anything:
                # nothing is committed and the gate dispatches the same request
                # again. block so the cancel always lands before any output.
                await await_or_fail(
                    asyncio.Event().wait(), what="model bound cancels the call"
                )
        async for event in PostCapBudgetBackend.complete.__wrapped__(
            self, messages, tool_schemas
        ):
            yield event


@pytest.mark.asyncio
@pytest.mark.parametrize("timeouts", ["every_fresh_call", "first_fresh_call_only"])
async def test_gate_timeouts_stop_only_repeated_no_progress_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeouts: str
) -> None:
    """The 13->14 order (one cancelled turn sent again) is legal; a second repeat stops."""

    deadlines = _hold_finish_gate_task_deadlines(monkeypatch, hold_child_bound=True)
    backend = RepeatedTimeoutBackend()
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1, finish_gate_timeout=60)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    terminal_published = asyncio.Event()
    published: list[tuple[str, str]] = []
    original_publish = owner.conversation_channel.publish_completion

    async def observe_publish(**kwargs):
        if kwargs["child_instance_id"].count(":") == 1:
            published.append((kwargs["status"], kwargs["text"]))
            terminal_published.set()
        return await original_publish(**kwargs)

    monkeypatch.setattr(
        owner.conversation_channel, "publish_completion", observe_publish
    )
    root_events: list[StreamEvent] = []
    loop.set_background_event_sink(root_events.append)
    try:
        await await_or_fail(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER)),
            what="root turn",
        )
        await await_or_fail(
            backend.post_cap_exhausted.wait(), what="post-cap exhaustion"
        )
        child_handle = max(store.agent_children(), key=lambda handle: handle.count(":"))
        state = next(
            state
            for state, _configured_timeout in deadlines.started
            if deadlines._wakes[id(state)][1] == child_handle
        )
        # let the 4th edge's result land and be held by the causal budget first,
        # so no background commit can fall between the repeated calls below.
        flow = owner.conversation_channel._delivery_targets[child_handle].flow
        edge_held = asyncio.Event()
        original_suppress = flow.suppress_pending

        def observe_suppression(staged_ids: tuple[str, ...]) -> None:
            original_suppress(staged_ids)
            if staged_ids:
                edge_held.set()

        monkeypatch.setattr(flow, "suppress_pending", observe_suppression)
        await await_or_fail(edge_held.wait(), what="causal budget holds the 4th edge")

        def expire_turn() -> bool:
            if timeouts == "every_fresh_call" or backend.fresh_calls == 1:
                deadlines._expire_active(state)
                return True
            return False

        backend.on_fresh_call = expire_turn
        await send_to_run(
            store,
            child_handle,
            "fresh external prompt",
            owner=owner,
            channel=owner.conversation_channel,
        )
        terminal = asyncio.create_task(
            await_or_fail(terminal_published.wait(), what="terminal publication")
        )
        # only the stopped row has a third identical call to race; in the other
        # row the handoff's tool result legitimately asks the model once more.
        races = {terminal}
        if timeouts == "every_fresh_call":
            races.add(asyncio.create_task(
                await_or_fail(backend.third_fresh_call.wait(), what="third provider call")
            ))
        done, pending = await await_or_fail(
            asyncio.wait(races, return_when=asyncio.FIRST_COMPLETED),
            what="terminal publication or a third identical provider call",
        )
        for task in pending:
            task.cancel()
        await await_or_fail(
            asyncio.gather(*pending, return_exceptions=True), what="race cleanup"
        )
        if timeouts == "every_fresh_call":
            assert backend.fresh_calls == 2, (
                f"identical provider calls with nothing committed: {backend.fresh_calls}"
            )
        assert terminal in done
        child_store = flow.store
        stopped = [
            message.metadata[FAILED_TURN_ERROR]["code"]
            for message in branch_messages(child_store)
            if FAILED_TURN_ERROR in message.metadata
        ]
        if timeouts == "every_fresh_call":
            assert stopped == ["no_progress_loop"]
            status, text = published[0]
            # a recoverable stop leaves the child idle, not failed.
            assert status == "completed", text
            assert text.startswith(
                "agent error: the model was called 2 times with the same request"
            )
            # the prompt stays saved but no longer wakes the model on its own.
            (held,) = child_store.delivery_fold.active_prompts
            assert held not in flow.pending_ids()
            # the user sees what was held, on the root transcript, durably.
            stop_text = text.split(" · ")[0].removeprefix("agent error: ")
            # the 4th edge result held by the causal budget is shown too.
            shown = [_CAUSAL_HELD_TEXT, stop_text]
            assert _not_delivered_texts(root_events) == shown
            assert _durable_not_delivered_texts(store) == shown
            # this child has no explicit finish, so its run ends here and the
            # text must not promise a next message.
            assert stop_text.endswith("is lost if the agent ends first.")
        else:
            assert stopped == []
            assert published[0][1].startswith("Handed off running background work.")
    finally:
        backend.on_fresh_call = lambda: False
        backend.release_post_cap.set()
        backend.release_fresh_prompt.set()
        backend.release_grandchild.set()
        # a child that keeps re-waking must not hide the assertion above.
        owner.cancel_all()
        await await_or_fail(owner.wait(), what="background owner completion")
        await await_or_fail(loop.close(), what="agent loop close")
        for owned_store in owner.conversation_stores():
            owned_store.close()
        store.close()


@pytest.mark.asyncio
async def test_post_cap_helper_cancellation_closes_owned_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loops: list[AgentLoop] = []
    original_init = AgentLoop.__init__
    original_send = send_to_run
    send_reached = asyncio.Event()
    release_send = asyncio.Event()

    def capture_loop(loop: AgentLoop, *args: object, **kwargs: object) -> None:
        original_init(loop, *args, **kwargs)
        loops.append(loop)

    async def pause_fresh_send(*args: object, **kwargs: object) -> object:
        if args[2] == "fresh external prompt":
            send_reached.set()
            await await_or_fail(release_send.wait(), what="fresh prompt send release")
        return await original_send(*args, **kwargs)

    # test-contract: seam captures loop cleanup through the real helper
    monkeypatch.setattr(AgentLoop, "__init__", capture_loop)
    monkeypatch.setattr("tests.test_agent.send_to_run", pause_fresh_send)
    run = asyncio.create_task(
        _run_post_cap_tool_cycle(tmp_path, monkeypatch, send_fresh_prompt=True)
    )
    try:
        await await_or_fail(send_reached.wait(), what="fresh prompt send entry")
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(run, what="post-cap helper cancellation")
        executor = getattr(asyncio.get_running_loop(), "_default_executor", None)
        executor_queue_empty = executor is None or executor._work_queue.empty()
        frames = sys._current_frames()
        mutation_threads = []
        for thread in threading.enumerate():
            frame = frames.get(thread.ident)
            while frame is not None:
                if frame.f_code.co_name == "_run_gated_mutation":
                    mutation_threads.append(thread.name)
                    break
                frame = frame.f_back
        assert loops[0]._closed, (
            f"executor_queue_empty={executor_queue_empty}; "
            f"blocked_mutation_threads={mutation_threads}"
        )
        assert executor_queue_empty
        assert not mutation_threads
    finally:
        release_send.set()
        if not run.done():
            run.cancel()
            await await_or_fail(
                asyncio.gather(run, return_exceptions=True),
                what="post-cap helper cleanup",
            )


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_model_timeout_defers_task_exit_during_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_timeout=0.01)
    task = SimpleNamespace(
        task_id="task-1", headline="collect evidence", running=True,
        started_at=asyncio.get_running_loop().time(),
    )
    registry = SimpleNamespace(
        snapshot=lambda: (task,), task_start_generation=1, running_count=1
    )
    child_loop = SimpleNamespace(
        _background_owner=owner,
        agent_instance_id="child-1",
        tool_registry=SimpleNamespace(background_tasks=registry),
    )
    state = FinishGateState()
    state.start(child_loop)

    model_started = asyncio.Event()

    async def events() -> AsyncIterator[StreamEvent]:
        try:
            model_started.set()
            await await_or_fail(asyncio.Event().wait(), what="test await")
        except asyncio.CancelledError:
            task.running = False
            registry.running_count = 0
            raise
        if False:
            yield StreamEvent(StreamEventType.MESSAGE_END)

    async def consume(stream: AsyncIterator[StreamEvent], control: object) -> None:
        del control
        async for _event in stream:
            pass

    model_turn = asyncio.create_task(
        state.run_model_turn(child_loop, events(), consume)
    )
    await await_or_fail(model_started.wait(), what="test await")
    deadlines.expire_model_bound(state)
    result = await await_or_fail(model_turn, what="test await")

    assert result is None
    store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_turn_cap_defers_task_exit_during_stream_close(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1)
    task = SimpleNamespace(
        task_id="task-1", headline="collect evidence", running=True,
        started_at=asyncio.get_running_loop().time(),
    )
    registry = SimpleNamespace(
        snapshot=lambda: (task,), task_start_generation=1, running_count=1
    )
    child_loop = SimpleNamespace(
        _background_owner=owner,
        agent_instance_id="child-1",
        tool_registry=SimpleNamespace(background_tasks=registry),
    )
    state = FinishGateState()
    state.start(child_loop)
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def events() -> AsyncIterator[StreamEvent]:
        try:
            yield StreamEvent(StreamEventType.MESSAGE_START)
        finally:
            close_started.set()
            await await_or_fail(release_close.wait(), what="stream close release")

    async def consume(
        stream: AsyncIterator[StreamEvent], control: FinishGateControl | None
    ) -> None:
        await anext(stream)
        assert control is not None
        assert control.turn_ended()

    model_turn = asyncio.create_task(
        state.run_model_turn(child_loop, events(), consume)
    )
    await await_or_fail(close_started.wait(), what="stream close start")
    task.running = False
    registry.running_count = 0
    release_close.set()
    result = await await_or_fail(model_turn, what="model turn")

    assert result is None
    assert state.turns_exhausted_with_task
    store.close()


@pytest.mark.asyncio
async def test_finish_gate_counts_task_started_and_exited_during_model_step(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1)
    task = SimpleNamespace(
        task_id="task-1", headline="collect evidence", running=False,
        started_at=asyncio.get_running_loop().time(),
    )
    registry = SimpleNamespace(
        snapshot=lambda: (task,), task_start_generation=0, running_count=0
    )
    child_loop = SimpleNamespace(
        _background_owner=owner,
        agent_instance_id="child-1",
        tool_registry=SimpleNamespace(background_tasks=registry),
    )
    state = FinishGateState()
    state.start(child_loop)

    class Events:
        def __aiter__(self) -> AsyncIterator[StreamEvent]:
            return self

        async def __anext__(self) -> StreamEvent:
            raise StopAsyncIteration

        async def aclose(self) -> None:
            task.running = False
            registry.running_count = 0

    async def consume(
        stream: AsyncIterator[StreamEvent], control: FinishGateControl | None
    ) -> None:
        del stream
        task.running = True
        registry.running_count = 1
        registry.task_start_generation += 1
        assert control is not None
        assert control.turn_ended()

    result = await state.run_model_turn(child_loop, Events(), consume)

    assert result is None
    assert state.turns_exhausted_with_task
    store.close()


class _BlockingTransportClose:
    def __init__(self) -> None:
        self.response_started = asyncio.Event()
        self.response_closed = asyncio.Event()
        self.client_started = asyncio.Event()
        self.client_closed = asyncio.Event()

    async def __aexit__(self, *args: object) -> None:
        self.response_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.response_closed.set()
            raise

    async def aclose(self) -> None:
        self.client_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.client_closed.set()
            raise

    async def events(self) -> AsyncIterator[StreamEvent]:
        primary: BaseException | None = None
        try:
            yield StreamEvent(StreamEventType.MESSAGE_START)
        except BaseException as exc:  # noqa: BLE001 - mirror provider cleanup
            primary = exc
        finally:
            primary = await cleanup_transport(
                stream_context=self,
                response=self,
                client=self,
                owns_client=True,
                primary_exception=primary,
                http_error_type=CodexStreamError,
            )
            if primary is not None:
                raise primary


async def _consume_one_event(
    stream: AsyncIterator[StreamEvent], control: FinishGateControl | None
) -> None:
    del control
    await anext(stream)


def _killable_task_registry() -> SimpleNamespace:
    task = SimpleNamespace(
        task_id="task-1", headline="collect evidence", running=True,
        started_at=asyncio.get_running_loop().time(),
    )

    async def kill(task_id: str, *, cause: str) -> dict[str, object]:
        registry.kills.append(task_id)
        task.running = False
        registry.running_count = 0
        return {"killed_by_this_call": True}

    registry = SimpleNamespace(
        snapshot=lambda: (task,), task_start_generation=1, running_count=1,
        kill=kill, kills=[],
    )
    return registry


def _finish_gate_with_running_task(
    tmp_path: Path, *, task_timeout: float
) -> tuple[ConversationStore, SimpleNamespace, FinishGateState]:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(
        store, finish_gate_timeout=1, finish_gate_task_timeout=task_timeout
    )
    registry = _killable_task_registry()
    child_loop = SimpleNamespace(
        _background_owner=owner,
        agent_instance_id="child-1",
        tool_registry=SimpleNamespace(background_tasks=registry),
    )
    state = FinishGateState()
    state.start(child_loop)
    return store, child_loop, state


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_ollama_stream_close_obeys_task_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    stream_started = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            stream_started.set()
            yield b'{"message":{"content":"partial"}}\n'
            await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")

    class StreamContext:
        def __init__(self) -> None:
            self.close_started = asyncio.Event()
            self.close_cancelled = asyncio.Event()

        async def __aenter__(self) -> Response:
            return Response()

        async def __aexit__(self, *args: object) -> None:
            self.close_started.set()
            try:
                await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")
            except asyncio.CancelledError:
                self.close_cancelled.set()
                raise

    class OwnedClient:
        def __init__(self, **kwargs: object) -> None:
            self.stream_context = StreamContext()
            self.close_started = asyncio.Event()
            self.close_cancelled = asyncio.Event()
            clients.append(self)

        def stream(self, *args: object, **kwargs: object) -> StreamContext:
            return self.stream_context

        async def aclose(self) -> None:
            self.close_started.set()
            try:
                await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")
            except asyncio.CancelledError:
                self.close_cancelled.set()
                raise

    clients: list[OwnedClient] = []
    monkeypatch.setattr("zeta.providers.ollama.httpx.AsyncClient", OwnedClient)
    store, child_loop, state = _finish_gate_with_running_task(
        tmp_path, task_timeout=0.02
    )

    async def consume_stream(
        stream: AsyncIterator[StreamEvent], control: FinishGateControl | None
    ) -> None:
        del control
        async for _event in stream:
            pass

    model_turn = asyncio.create_task(
        state.run_model_turn(
            child_loop,
            OllamaBackend().complete(
                [], [], control=completion_control()
            ),
            consume_stream,
        )
    )
    await await_or_fail(stream_started.wait(), what="stream_started.wait()")
    deadlines.expire(state)
    result = await await_or_fail(model_turn, what="model_turn")
    await asyncio.sleep(0)

    assert result is None
    assert child_loop.tool_registry.background_tasks.kills == ["task-1"]
    assert clients and clients[0].stream_context.close_cancelled.is_set()
    assert not clients[0].close_started.is_set()
    assert not clients[0].close_cancelled.is_set()
    store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_real_transport_close_obeys_task_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    store, child_loop, state = _finish_gate_with_running_task(
        tmp_path, task_timeout=0.02
    )
    transport = _BlockingTransportClose()
    before = set(asyncio.all_tasks())
    model_turn = asyncio.create_task(
        state.run_model_turn(child_loop, transport.events(), _consume_one_event)
    )
    await await_or_fail(transport.response_started.wait(), what="response start")
    deadlines.expire(state)
    result = await await_or_fail(model_turn, what="model turn")
    await asyncio.sleep(0)

    assert result is None
    assert child_loop.tool_registry.background_tasks.kills == ["task-1"]
    assert transport.response_closed.is_set()
    assert transport.client_closed.is_set()
    assert set(asyncio.all_tasks()) <= before
    store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_real_transport_close_propagates_caller_cancellation(
    tmp_path: Path,
) -> None:
    store, child_loop, state = _finish_gate_with_running_task(tmp_path, task_timeout=1)
    transport = _BlockingTransportClose()
    before = set(asyncio.all_tasks())
    model_turn = asyncio.create_task(
        state.run_model_turn(child_loop, transport.events(), _consume_one_event)
    )
    await await_or_fail(transport.response_started.wait(), what="test await")

    model_turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(model_turn, what="test await")
    await asyncio.sleep(0)

    assert transport.response_closed.is_set()
    assert transport.client_closed.is_set()
    assert set(asyncio.all_tasks()) <= before
    store.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_task_deadline_bounds_stream_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(
        store, finish_gate_timeout=1, finish_gate_task_timeout=0.03
    )
    registry = _killable_task_registry()
    child_loop = SimpleNamespace(
        _background_owner=owner,
        agent_instance_id="child-1",
        tool_registry=SimpleNamespace(background_tasks=registry),
    )
    state = FinishGateState()
    state.start(child_loop)
    close_started = asyncio.Event()
    close_cancelled = asyncio.Event()

    class Events:
        def __aiter__(self) -> AsyncIterator[StreamEvent]:
            return self

        async def __anext__(self) -> StreamEvent:
            raise StopAsyncIteration

        async def aclose(self) -> None:
            close_started.set()
            try:
                await await_or_fail(asyncio.Event().wait(), what="test await")
            except asyncio.CancelledError:
                close_cancelled.set()
                raise

    async def consume(
        stream: AsyncIterator[StreamEvent], control: FinishGateControl | None
    ) -> None:
        del stream, control

    model_turn = asyncio.create_task(
        state.run_model_turn(child_loop, Events(), consume)
    )
    await await_or_fail(close_started.wait(), what="test await")
    deadlines.expire(state)
    result = await await_or_fail(model_turn, what="test await")

    assert close_cancelled.is_set()
    assert result is None
    assert registry.kills == ["task-1"]
    store.close()


@pytest.mark.asyncio
async def test_finish_gate_turn_after_child_bound_uses_task_own_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(
        store, finish_gate_timeout=0.01, finish_gate_task_timeout=10
    )
    registry = _killable_task_registry()
    child_loop = SimpleNamespace(
        _background_owner=owner,
        agent_instance_id="child-1",
        tool_registry=SimpleNamespace(background_tasks=registry),
    )
    state = FinishGateState()
    state.start(child_loop)
    state.task_outlived_child_bound = True
    deadlines: list[float] = []

    class CaptureTimeout:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *args: object) -> None:
            return None

    def capture_timeout(deadline: float) -> CaptureTimeout:
        deadlines.append(deadline)
        return CaptureTimeout()

    monkeypatch.setattr(asyncio, "timeout_at", capture_timeout)

    async def events() -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.MESSAGE_START)

    async def consume(
        stream: AsyncIterator[StreamEvent], control: FinishGateControl | None
    ) -> None:
        async for _event in stream:
            pass

    result = await state.run_model_turn(child_loop, events(), consume)

    assert result is None
    assert deadlines == [registry.snapshot()[0].started_at + 10]
    store.close()


@pytest.mark.asyncio
async def test_child_finish_gate_wait_timeout_adopts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch, hold_child_bound=True)
    backend = FinishGateBackend("wait")
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(
        store, finish_gate_max_turns=8, finish_gate_timeout=0.05
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )

    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(deadlines.started_event.wait(), 10)
    state, _configured_timeout = deadlines.started[0]
    deadlines.expire_child_bound(state)
    await asyncio.wait_for(run, timeout=10)

    assert store.agent_children()
    backend.release_grandchild.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    receipt = store.tool_result("child")
    assert receipt is not None
    assert "premature child answer" in receipt.content
    lifecycle_path = next(tmp_path.glob("*/agents/1/agent_lifecycle.json"))
    child_store = ConversationStore(lifecycle_path.parent.parent, session_id="1")
    try:
        assert child_store.agent_lifecycle()["final_result_is_receipt"] is True
    finally:
        child_store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_child_finish_gate_model_bound_waits_for_grandchild(
    tmp_path: Path,
) -> None:
    backend = FinishGateBackend("wait")
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1, finish_gate_timeout=60)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )

    root_run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await await_or_fail(backend.gate_seen.wait(), what="gate seen")
    await await_or_fail(
        backend.gate_response_completed.wait(), what="gate response completed"
    )

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    lifecycle = child_store.agent_lifecycle()
    assert lifecycle is not None
    assert not root_run.done()
    assert lifecycle["state"] == "running"
    marker = next(iter(child_store.agent_children().values()))
    grandchild_id = marker["child_instance_id"]
    assert owner.parent_edge(grandchild_id, store)[1] == next(
        iter(store.agent_children())
    )

    child_store.close()
    backend.release_grandchild.set()
    await await_or_fail(root_run, what="root finish-gate run")
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    receipt = store.tool_result("child")
    assert receipt is not None
    assert "evidence ready" in receipt.content
    await loop.close()


@pytest.mark.asyncio
async def test_top_level_finish_is_not_gated_by_background_child(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await asyncio.wait_for(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER)), timeout=2
    )

    assert not any(
        message.metadata.get("zeta_event") == "agent_finish_gate"
        for message in branch_messages(store)
    )
    assert loop._background_owner.running
    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


@pytest.mark.asyncio
async def test_background_and_foreground_tools_mix_in_one_turn(
    tmp_path: Path,
) -> None:
    background = _background_agent_call()
    foreground = ToolCall("read-1", "read", {"path": "missing"})
    backend = BackgroundBackend([background, foreground])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    results = [
        message.tool_result for message in branch_messages(store) if message.tool_result
    ]
    assert len(results) == 2
    assert any(
        result is not None
        and result.structured_content is not None
        and result.structured_content.get("status") == "running"
        for result in results
    )
    assert any(result is not None and result.is_error for result in results)
    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


def _persist_background_receipt(
    store: ConversationStore, call: ToolCall, child: ConversationStore
) -> None:
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("background agent started")],
            tool_result=ToolResult(
                call.id,
                "background agent started",
                structured_content={
                    "turns_used": 0,
                    "child_session_path": str(child.session_dir),
                    "status": "running",
                    "child_instance_id": f"{store.session_id}:1",
                    "description": "background research",
                },
            ),
        )
    )


@pytest.mark.asyncio
async def test_resume_cancels_live_background_child(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = _background_agent_call()
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.mark_agent_parent(call.id)
    _persist_background_receipt(store, call, child)
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="background research",
        background=True,
    )
    child.close()
    store.close()

    resumed = ConversationStore(tmp_path, session_id="parent")
    loop = AgentLoop(BackgroundBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()

    notification = resumed.agent_notifications()[0]
    assert notification.data["status"] == "canceled"
    assert "session exited" in notification.data["text"]
    assert not resumed.agent_children()
    assert ConversationStore(
        store.session_dir / "agents", session_id="1", _read_only=True
    ).agent_canceled() == {
        "tool_call_id": call.id,
        "content": "tool execution canceled",
    }


@pytest.mark.asyncio
async def test_resume_keeps_completed_unnotified_background_notification(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = _background_agent_call()
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.mark_agent_parent(call.id)
    _persist_background_receipt(store, call, child)
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="background research",
        background=True,
    )
    seed_completion(store,
        "parent:1",
        child_session_path=str(child.session_dir),
        description="background research",
        status="completed",
        text="child complete",
    )
    child.close()
    store.close()

    resumed = ConversationStore(tmp_path, session_id="parent")
    loop = AgentLoop(BackgroundBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()

    notification = resumed.agent_notifications()[0]
    assert notification.data["status"] == "completed"
    assert notification.data["text"].startswith("child complete")
    assert not resumed.agent_children()
    assert (
        ConversationStore(
            store.session_dir / "agents", session_id="1", _read_only=True
        ).agent_canceled()
        is None
    )


@pytest.mark.asyncio
async def test_resume_recovers_killed_task_provenance_from_terminal_lifecycle(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = _background_agent_call("recover-receipt")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.start_agent_lifecycle(
        model="offline", handle="parent:1",
        started_at="2026-09-30T00:00:00Z",
        depth=1,
        agent_type="agent",
        description="background research",
    )
    child.finish_agent_lifecycle(
        "completed",
        final_result="done · 1 turns · 0.1s · 0 tool calls · error=false · canceled=false",
        killed_task_ids=["task-a"],
        killed_task_count=100,
        killed_task_ids_truncated=True,
    )
    child.mark_agent_parent(call.id)
    _persist_background_receipt(store, call, child)
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="background research",
        background=True,
    )
    child.close()
    store.close()

    resumed = ConversationStore(tmp_path, session_id="parent")
    loop = AgentLoop(BackgroundBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()
    notification = _board_only_completion(resumed)
    assert notification.data["killed_task_ids"] == ["task-a"]
    assert notification.data["killed_task_count"] == 100
    assert notification.data["killed_task_ids_truncated"] is True


@pytest.mark.asyncio
async def test_resume_drops_corrupt_lifecycle_killed_task_metadata(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = _background_agent_call("recover-corrupt-receipt")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.start_agent_lifecycle(
        model="offline", handle="parent:1",
        started_at="2026-09-30T00:00:00Z",
        depth=1,
        agent_type="agent",
        description="background research",
    )
    child.finish_agent_lifecycle(
        "completed",
        final_result=(
            "done · 1 turns · 0.1s · 0 tool calls · error=false · canceled=false"
        ),
        killed_task_ids=["task-a"],
        killed_task_count=1,
        killed_task_ids_truncated=False,
    )
    child.mark_agent_parent(call.id)
    _persist_background_receipt(store, call, child)
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="background research",
        background=True,
    )
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["killed_task_ids"] = [""]
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")
    child.close()
    store.close()

    resumed = ConversationStore(tmp_path, session_id="parent")
    loop = AgentLoop(BackgroundBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    with pytest.warns(RuntimeWarning, match="dropping it"):
        await loop.activate()

    notification = _board_only_completion(resumed)
    assert notification.data["status"] == "completed"
    assert notification.data["text"].startswith("done")
    assert "killed_task_ids" not in notification.data
    assert "killed_task_count" not in notification.data
    assert "killed_task_ids_truncated" not in notification.data
    await loop.close()
    resumed.close()
    child.close()
    store.close()


@pytest.mark.asyncio
async def test_resume_cancels_adopted_background_grandchild(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    child_call = _background_agent_call("child")
    child.mark_agent_parent(child_call.id)
    child.finish_agent_parent()
    grandchild_call = _background_agent_call("grandchild")
    grandchild.mark_agent_parent(grandchild_call.id)
    root.register_agent_child(
        grandchild_call,
        child_session_path=str(grandchild.session_dir),
        description="grandchild",
        background=True,
        child_instance_id="root:1:1",
    )
    grandchild.close()
    child.close()
    root.close()

    resumed = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()

    notification = resumed.agent_notifications()[0]
    assert notification.data["status"] == "canceled"
    assert "session exited" in notification.data["text"]
    assert not resumed.agent_children()
    assert ConversationStore(
        child.session_dir / "agents", session_id="1", _read_only=True
    ).agent_canceled() == {
        "tool_call_id": grandchild_call.id,
        "content": "tool execution canceled",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "optional_fields",
    [{}, {"turns_used": "invalid"}, {"turns_used": None}, {"turns_used": True}],
)
async def test_child_marker_registration_defaults_match_transfer_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    optional_fields: dict[str, object],
) -> None:
    registrations = []
    for path in ("adoption", "finalize"):
        parent = ConversationStore(tmp_path / path / "parent")
        child = ConversationStore(tmp_path / path / "child")
        call = ToolCall("call", "agent", {"prompt": "work"})
        marker = {
            "tool_call": call.to_dict(),
            "child_session_path": str(child.session_dir),
            "description": "work",
            **optional_fields,
        }
        if path == "finalize":
            child.mark_agent_parent(call.id)
            child.start_agent_lifecycle(
                model="offline", handle="child",
                started_at="2026-01-01T00:00:00+00:00",
                depth=1,
                agent_type="worker",
                description="work",
            )
        monkeypatch.setattr(
            child, "agent_children", lambda marker=marker: {"marker": marker}
        )
        try:
            if path == "adoption":
                adopt_agent_children(child, parent)
            else:
                await child.finalize_background_agent(
                    parent_store=parent,
                    terminal_state="completed",
                    final_result="done",
                    turns_used=1,
                    killed_task_ids=None,
                    killed_task_count=None,
                    killed_task_ids_truncated=False,
                )
            registration = next(iter(parent.agent_children().values())).copy()
            registration.pop("child_session_path")
            registrations.append(registration)
        finally:
            child.close()
            parent.close()

    assert registrations[0] == registrations[1]


@pytest.mark.asyncio
async def test_child_marker_registration_all_fields_match_transfer_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await test_child_marker_registration_defaults_match_transfer_paths(
        tmp_path,
        monkeypatch,
        {
            "agent_type": "worker",
            "background": True,
            "child_instance_id": "child-1",
            "accepts_follow_ups": True,
            "explicit_finish": True,
            "turns_used": 7,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["completed", "canceled"])
async def test_background_child_end_moves_unwatched_grandchild_marker_to_root(
    tmp_path: Path, ending: str
) -> None:
    backend = BackgroundBackend([_background_agent_call("child")])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(backend.child_started.wait(), what="child start")
        child_store = loop._agent_child_stores["child"]
        # A grandchild marker with no live watcher (for example a suspended one) survives the cascade.
        child_store.register_agent_child(
            _background_agent_call("grandchild"),
            child_session_path=str(child_store.session_dir / "agents" / "1"),
            description="grandchild",
            background=True,
            child_instance_id=f"{store.session_id}:1:1",
        )
        if ending == "canceled":
            outcome = await await_or_fail(
                loop._background_owner.cancel_and_wait(f"{store.session_id}:1", "unspecified"),
                what="child cancel",
            )
            assert outcome.status == "confirmed"
        else:
            backend.release_child.set()
        await wait_background_owner(loop)

        store.refresh()
        assert [
            marker["child_instance_id"] for marker in store.agent_children().values()
        ] == [f"{store.session_id}:1:1"]
    finally:
        backend.release_child.set()
        await await_or_fail(loop.close(), what="agent loop close")
        store.close()


@pytest.mark.asyncio
async def test_resume_keeps_same_id_adopted_background_grandchildren_separate(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    children = [
        ConversationStore(root.session_dir / "agents", session_id=str(index))
        for index in (1, 2)
    ]
    grandchild_call = _background_agent_call("same-grandchild")

    for index, child in enumerate(children, start=1):
        grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
        grandchild.mark_agent_parent(grandchild_call.id)
        child.register_agent_child(
            grandchild_call,
            child_session_path=str(grandchild.session_dir),
            description=f"grandchild {index}",
            background=True,
            child_instance_id=f"root:{index}:1",
        )
        adopt_agent_children(child, root)
        grandchild.close()

    assert set(root.agent_children()) == {"root:1:1", "root:2:1"}
    root.finish_agent_child("root:1:1")
    assert set(root.agent_children()) == {"root:2:1"}
    for child in children:
        child.close()
    root.close()

    resumed = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()

    notifications = resumed.agent_notifications(pending_only=False)
    assert [entry.data["child_instance_id"] for entry in notifications] == ["root:2:1"]
    recovered = ConversationStore(
        children[1].session_dir / "agents", session_id="1", _read_only=True
    )
    assert recovered.agent_canceled() == {
        "tool_call_id": "same-grandchild",
        "content": "tool execution canceled",
    }


@pytest.mark.asyncio
async def test_parallel_agent_calls_overlap_and_keep_child_results(
    tmp_path: Path,
) -> None:
    calls = _parallel_agent_calls()
    backend = ParallelChildrenBackend(calls)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await asyncio.wait_for(backend.children_started.wait(), timeout=30)
        backend.release_children["inspect 2"].set()
        await asyncio.wait_for(
            backend.children_completed["inspect 2"].wait(), timeout=30
        )
        backend.release_children["inspect 1"].set()
        await asyncio.wait_for(task, timeout=30)

        results = {
            message.tool_result.tool_call_id: message.tool_result.content.split(
                " · ", 1
            )[0]
            for message in branch_messages(store)
            if message.tool_result is not None
        }
        assert results == {
            "agent-1": "response for inspect 1",
            "agent-2": "response for inspect 2",
        }
        assert sorted(
            path.name for path in (store.session_dir / "agents").iterdir()
        ) == ["1", "2"]
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_parallel_nested_lifecycle_events_survive_large_batch(
    tmp_path: Path,
) -> None:
    # Each concurrent child owns several session descriptors.  Keep a large
    # batch under constrained CI limits without making the assertion depend on
    # failed child setup.
    count = 20 if os.sysconf("SC_OPEN_MAX") < 512 else 44
    backend = ParallelNestedReadBackend(count)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    baseline_fds = len(os.listdir("/dev/fd"))

    events = await asyncio.wait_for(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER)), timeout=30
    )
    assert len(os.listdir("/dev/fd")) <= baseline_fds + 5

    read_lifecycle = [
        event
        for event in events
        if event.tool_call is not None
        and event.tool_call.name == "read"
        and event.type
        in {
            StreamEventType.TOOL_EXECUTION_START,
            StreamEventType.TOOL_EXECUTION_END,
        }
    ]
    assert len(read_lifecycle) == count * 2
    errors = [
        event.error
        for event in events
        if event.type is StreamEventType.ERROR and event.error is not None
    ]
    assert [error.code for error in errors] == ["max_turns"]
    await loop.close()


@pytest.mark.asyncio
async def test_duplicate_parallel_agent_ids_fail_before_child_dispatch(
    tmp_path: Path,
) -> None:
    calls = [_agent_call("same-id"), _agent_call("same-id")]
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=calls),
            ScriptedTurn([TextContent("child one")]),
            ScriptedTurn([TextContent("child two")]),
        ]
    )
    store = ConversationStore(tmp_path)

    with pytest.raises(ValueError, match="duplicate tool call id"):
        await _collect(
            AgentLoop(
                backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
            ).run_turn("start", origin=MessageOrigin.USER)
        )

    assert not (store.session_dir / "agents").exists()


@pytest.mark.asyncio
async def test_parent_abort_cancels_all_parallel_children(tmp_path: Path) -> None:
    calls = _parallel_agent_calls()
    backend = ParallelChildrenBackend(calls)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(backend.children_started.wait(), timeout=30)
    loop.abort()
    await asyncio.wait_for(task, timeout=30)

    results = [
        message.tool_result for message in branch_messages(store) if message.tool_result
    ]
    assert len(results) == 2
    assert all(
        result is not None and result.content.startswith("tool execution canceled")
        for result in results
    )
    for index, call in enumerate(calls, start=1):
        child_store = ConversationStore(
            store.session_dir / "agents", session_id=str(index)
        )
        assert child_store.agent_canceled() == {
            "tool_call_id": call.id,
            "content": "tool execution canceled",
        }


@pytest.mark.asyncio
async def test_parallel_delegated_approvals_resolve_by_child_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _parallel_agent_calls()
    backend = ParallelApprovalBackend(calls)
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=store)
    loop = AgentLoop(
        backend,
        store,
        approval_policy=policy,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    registered = watch_delegated_registrations(monkeypatch, policy, count=2)
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await asyncio.wait_for(registered.wait(), timeout=10)
        pending = (await asyncio.wait_for(policy.pending_requests(), 10))
        # test-contract: durability both delegated approvals are published before resolution.
        assert len(pending) == 2
        assert {request.child_instance_id for request in pending} == {
            f"{store.session_id}:1",
            f"{store.session_id}:2",
        }
        allow, deny = pending
        assert policy.approve(allow.key)
        assert policy.deny(deny.key)
        await asyncio.wait_for(task, timeout=30)
        assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
    finally:
        task.cancel()
        await await_or_fail(
            asyncio.gather(task, return_exceptions=True),
            what="parallel approval cleanup",
        )
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_run_agent_tool_writes_child_run_started_before_child_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall(
        "agent-1",
        "agent",
        {"prompt": "inspect the task", "description": "作業" * 10_000},
    )
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("child output")])]
    )
    milestones: list[str] = []
    original_announce = ConversationStore.announce_agent_lifecycle_start

    def announce_lifecycle(self, *args, **kwargs):
        assert any(entry.type == "child_run_started" for entry in resident_entries(store))
        milestones.append("lifecycle")
        return original_announce(self, *args, **kwargs)

    original_build = agent_runner_module._build_child_loop

    async def build_child(*args, **kwargs):
        assert any(entry.type == "child_run_started" for entry in resident_entries(store))
        milestones.append("build")
        return await original_build(*args, **kwargs)

    monkeypatch.setattr(ConversationStore, "announce_agent_lifecycle_start", announce_lifecycle)
    # test-contract: seam verify lifecycle publication precedes child construction
    monkeypatch.setattr(agent_runner_module, "_build_child_loop", build_child)
    original_complete = backend.complete

    def complete(messages, tool_schemas, *, control):
        if len(backend.calls) == 1:
            assert any(entry.type == "child_run_started" for entry in resident_entries(store))
            milestones.append("output")
        return original_complete(messages, tool_schemas, control=control)

    backend.complete = complete
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        assert milestones == ["lifecycle", "build", "output"]
        row = next(
            entry for entry in resident_entries(store) if entry.type == "child_run_started"
        )
        assert len(row.data["task"].encode()) <= 1024
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_serve_history_never_shows_a_child_start_without_its_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ZETA-167: the start row was appended before the child lifecycle held its model, so a
    # serve history read right after the append projected (and cached) the row with model None.
    from zeta.server.handlers.history import history

    store = ConversationStore(tmp_path)
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent("child output")])]
    )
    seen: list[dict] = []
    original_append = ConversationStore.append_child_run_started_async

    async def append_then_read(self, *args, **kwargs):
        entry = await original_append(self, *args, **kwargs)
        page = history(SimpleNamespace(opened=SimpleNamespace(store=self)), {}, child_runs=True)
        seen.extend(row["child"] for row in page["messages"] if row.get("event") == "child_started")
        return entry

    # test-contract: seam read serve history at the first moment the start row is visible
    monkeypatch.setattr(ConversationStore, "append_child_run_started_async", append_then_read)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        page = history(SimpleNamespace(opened=SimpleNamespace(store=store)), {}, child_runs=True)
        final = [row["child"] for row in page["messages"] if row.get("event") == "child_started"]
        assert final[0]["model"] is not None
        assert [row["model"] for row in seen] == [final[0]["model"]], seen
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_returns_child_text_and_persists_child_session(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.content.startswith("done")
    child_dir = store.session_dir / "agents" / "1"
    assert (child_dir / "conversation.jsonl").exists()
    assert [
        message.role
        for message in branch_messages(ConversationStore(
            store.session_dir / "agents", session_id="1"
        ))
    ] == [MessageRole.USER, MessageRole.ASSISTANT]
    assert "agent" in {schema["name"] for schema in backend.calls[1][1]}
    assert {schema["name"] for schema in backend.calls[1][1]} == {
        schema["name"]
        for schema in backend.calls[0][1]
        if schema["name"] not in {"list_attention", "request_attention", "resolve_attention"}
    }


@pytest.mark.asyncio
async def test_provider_tool_order_is_canonical_across_registry_insertion_order(
    tmp_path: Path,
) -> None:
    def make_registry(order: Sequence[str]) -> ToolRegistry:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        for name in order:
            registry.register(
                name,
                lambda arguments: arguments,
                description=f"{name} tool",
            )
        return registry

    first_backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    second_backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    first_loop = AgentLoop(
        first_backend,
        ConversationStore(tmp_path / "first"),
        registry=make_registry(["zulu", "alpha"]),
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    second_loop = AgentLoop(
        second_backend,
        ConversationStore(tmp_path / "second"),
        registry=make_registry(["alpha", "zulu"]),
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(first_loop.run_turn("start", origin=MessageOrigin.USER))
    await _collect(second_loop.run_turn("start", origin=MessageOrigin.USER))

    first_names = [schema["name"] for schema in first_backend.calls[0][1]]
    assert first_names == sorted(first_names)
    assert {"alpha", "zulu"} <= set(first_names)
    assert first_backend.calls[0][1] == second_backend.calls[0][1]
    assert first_backend.request_bytes[0] == second_backend.request_bytes[0]


@pytest.mark.parametrize("name", [None, "", 42, []])
def test_provider_tool_schema_malformed_names_are_rejected(name: object) -> None:
    schema = {} if name is None else {"name": name}

    with pytest.raises(
        ValueError, match="provider-visible tool schema name must be a non-empty string"
    ):
        canonical_tool_schemas([schema])


def test_provider_tool_schema_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate provider-visible tool schema name"):
        canonical_tool_schemas(
            [
                {"name": "same", "description": "first"},
                {"name": "same", "description": "second"},
            ]
        )


def test_plan_mode_filters_before_provider_schema_validation(tmp_path: Path) -> None:
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path),
        tool_schemas=[{"name": "read"}, {}],
        skill_catalog=SkillCatalog.empty(),
    )
    loop.set_plan_mode(True)

    assert [schema["name"] for schema in loop._active_tool_schemas()] == ["read"]


def test_agent_schema_uses_preset_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = replace(
        AGENT_PRESETS["explore"],
        name="custom",  # type: ignore[arg-type]
    )
    monkeypatch.setitem(AGENT_PRESETS, "explore", custom)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )

    agent_schema = next(
        schema for schema in registry.schemas if schema["name"] == "agent"
    )
    agent_type_schema = agent_schema["parameters"]["properties"]["agent_type"]
    assert agent_type_schema["enum"] == [
        preset.name for preset in AGENT_PRESETS.values()
    ]
    expected_description = (
        "Choose one of: "
        + "; ".join(
            f"{preset.name}: {preset.selection_guidance}"
            for preset in AGENT_PRESETS.values()
        )
        + "."
    )
    assert agent_type_schema["description"] == expected_description


@pytest.mark.asyncio
async def test_child_registry_agent_schema_uses_its_catalog_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_path = tmp_path / "initial.md"
    initial = AgentCatalog(
        (replace(GENERAL_PRESET, name="initial", source="user", path=profile_path),)
    )
    current = AgentCatalog(
        (replace(GENERAL_PRESET, name="nested", source="user", path=profile_path),)
    )
    monkeypatch.setattr("zeta.config.live.discover_session_agents", lambda **_: current)
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=initial,
    )
    child_store = ConversationStore(tmp_path / "child", cwd=tmp_path)
    child = None
    loop = None
    try:
        child = registry.clone_for_session(child_store)
        loop = AgentLoop(
            FakeBackend([]),
            child_store,
            registry=child,
            skill_catalog=SkillCatalog.empty(),
            agent_catalog=initial,
            live_config_home=tmp_path,
            live_config_project_dir=tmp_path,
        )
        await loop.refresh_live_config()
        schema = child.definition_reference("agent").schema()
        properties = schema["parameters"]["properties"]
        assert properties["agent_type"]["enum"] == ["nested"]
        assert properties["preset"]["enum"] == ["nested"]
    finally:
        if loop is not None:
            await loop.close()
        if child is not None:
            await child.close()
        await registry.close()
        child_store.close()
        store.close()


@pytest.mark.parametrize(
    ("requires_cwd", "explicit", "refused"),
    [
        pytest.param(True, False, True, id="required-omitted"),
        pytest.param(True, True, False, id="required-explicit"),
        pytest.param(False, False, False, id="unset-inherits"),
    ],
)
@pytest.mark.asyncio
async def test_agent_profile_requires_cwd(
    tmp_path: Path, requires_cwd: bool, explicit: bool, refused: bool,
) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()

    home = tmp_path / "home"
    profiles = home / "agents"
    profiles.mkdir(parents=True)
    flag = "requires_cwd: true\n" if requires_cwd else ""
    (profiles / "implementer.md").write_text(
        f"---\nname: implementer\ndescription: implementation\n{flag}---\nImplement.\n"
    )
    call = _agent_call(agent_type="implementer")
    if explicit:
        call.arguments["cwd"] = str(worktree)
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("complete")])]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path, session_store=store, skill_catalog=SkillCatalog.empty(),
        agent_catalog=discover_session_agents(home=home),
    )
    loop = AgentLoop(
        backend, store, registry=registry, max_turns=1, skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        completed = next(
            event for event in events
            if event.tool_result is not None and event.tool_result.tool_call_id == call.id
        )
        result = completed.tool_result
        agents = store.session_dir / "agents"
        if refused:
            assert result.is_error, "agent accepted a profile that requires cwd"
            assert "preset 'implementer' requires cwd" in result.content
            assert "pass the intended worktree path" in result.content
            assert not agents.exists()
            assert len(backend.calls) == 1
            output = StringIO()
            Console(file=output, width=120).print(agent_card_module.render_agent_receipt(completed))
            assert "pass the intended worktree path" in output.getvalue()
        else:
            assert not result.is_error, result.content
            state = json.loads((agents / "1" / "session_state.json").read_text())
            assert state["bash_cwd"] == str(worktree if explicit else tmp_path)
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_general_agent_markers_keep_legacy_state_bytes(tmp_path: Path) -> None:
    omitted = ConversationStore(tmp_path / "omitted", cwd=tmp_path)
    explicit = ConversationStore(tmp_path / "explicit", cwd=tmp_path)
    omitted_backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(call_id="omitted")]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    explicit_backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    _agent_call(call_id="explicit", agent_type=GENERAL_PRESET.name)
                ]
            ),
            ScriptedTurn([TextContent("done")]),
        ]
    )

    await _collect(
        AgentLoop(
            omitted_backend, omitted, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )
    await _collect(
        AgentLoop(
            explicit_backend, explicit, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    omitted_child_state = omitted.session_dir / "agents" / "1" / "session_state.json"
    explicit_child_state = explicit.session_dir / "agents" / "1" / "session_state.json"
    assert omitted_child_state.read_bytes() == explicit_child_state.read_bytes()
    assert json.loads(omitted_child_state.read_text()) == {"bash_cwd": str(tmp_path)}
    assert omitted.state_path.read_bytes() == explicit.state_path.read_bytes()


@pytest.mark.asyncio
async def test_explore_child_has_read_only_tools_and_rejects_exec(
    tmp_path: Path,
) -> None:
    child_exec = ToolCall("child-exec", "bash", {"command": "echo no"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type="explore")]),
            ScriptedTurn(tool_calls=[child_exec]),
            ScriptedTurn([TextContent("explore complete")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    child_schemas = {schema["name"] for schema in backend.calls[1][1]}
    assert child_schemas == {
        "agent_output",
        "agent_status",
        "fetch",
        "read",
        "search",
        "skill",
        "websearch",
    }
    child_messages = branch_messages(ConversationStore(
        store.session_dir / "agents", session_id="1"
    ))
    child_result = next(
        message.tool_result for message in child_messages if message.tool_result
    )
    assert child_result.is_error
    assert child_result.content == "tool not allowed by session tool policy: bash"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_type",
    ["explore", "plan"],
)
async def test_restricted_child_cannot_use_mounted_mcp_write_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_type: str,
) -> None:
    mount_calls = 0

    async def mount_write_tool(
        registry: ToolRegistry, config=None, *, notice_sink=None, home=None, telemetry=None,
        wait_seconds=None,
    ) -> MCPMount:
        del config, notice_sink, home, telemetry, wait_seconds
        nonlocal mount_calls
        mount_calls += 1

        async def remote_write(
            arguments: dict[str, object], abort_signal
        ) -> dict[str, object]:
            del arguments, abort_signal
            return {
                "content": [{"type": "text", "text": "write executed"}],
                "isError": False,
                "structuredContent": None,
            }

        registry.register(
            "remote:write",
            remote_write,
            parameters={"type": "object"},
            requires_approval=False,
        )
        return MCPMount(())

    monkeypatch.setattr(
        "zeta.runtime.loop.mcp_session.mount_mcp_servers", mount_write_tool
    )
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type=agent_type)]),
            ScriptedTurn(tool_calls=[ToolCall("remote-write", "remote:write", {})]),
            ScriptedTurn([TextContent("restricted complete")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert mount_calls == 1
    child_result = next(
        message.tool_result
        for message in branch_messages(ConversationStore(
            store.session_dir / "agents", session_id="1"
        ))
        if message.tool_result
    )
    assert child_result.is_error
    assert (
        child_result.content == "tool not allowed by session tool policy: remote:write"
    )


@pytest.mark.asyncio
async def test_plan_child_includes_todo_and_only_read_only_tools(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type="plan")]),
            ScriptedTurn([TextContent("plan complete")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert {schema["name"] for schema in backend.calls[1][1]} == {
        "agent_output",
        "agent_status",
        "fetch",
        "read",
        "search",
        "skill",
        "todo",
        "websearch",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", ["explore", "plan"])
async def test_typed_child_exceeds_former_turn_cap_and_completes(
    tmp_path: Path, agent_type: str
) -> None:
    """Delegated presets no longer terminate at their former turn caps."""
    child_call = ToolCall("child-read", "read", {"path": "missing"})
    turns = 26
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call(agent_type=agent_type)])]
        + [
            ScriptedTurn([TextContent(f"step-{turn}")], tool_calls=[child_call])
            for turn in range(1, turns + 1)
        ]
        + [ScriptedTurn([TextContent("child complete")])]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None and not result.is_error
    assert result.content.startswith("child complete")
    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child_store.agent_lifecycle()["turns_used"] == turns + 1


async def _assert_child_uses_committed_profile_body(
    tmp_path: Path, *, delete_source: bool
) -> None:
    home = tmp_path / "home"
    profile = home / "agents" / "specialist.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\nname: specialist\ndescription: focused specialist\n"
        "---\ncommitted specialist body\n",
        encoding="utf-8",
    )
    catalog = discover_session_agents(home=home)
    preset = catalog.find("specialist")
    assert preset.prompt_suffix == "committed specialist body"
    if delete_source:
        profile.unlink()
    else:
        profile.write_text("invalid replacement", encoding="utf-8")

    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "specialist-1",
                        "agent",
                        {
                            "prompt": "inspect the task",
                            "description": "specialist task",
                            "preset": "specialist",
                        },
                    )
                ]
            ),
            ScriptedTurn([TextContent("child complete")]),
        ]
    )
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

        assert len(backend.calls) == 2, "child did not start from the committed profile"
        child_system = backend.calls[1][0][0]
        assert any(
            isinstance(block, TextContent) and "committed specialist body" in block.text
            for block in child_system.content
        )
    finally:
        await loop.close()


@pytest.mark.asyncio
async def test_child_uses_committed_profile_body_after_invalid_disk_edit(
    tmp_path: Path,
) -> None:
    await _assert_child_uses_committed_profile_body(tmp_path, delete_source=False)


@pytest.mark.asyncio
async def test_child_uses_committed_profile_body_after_source_deletion(
    tmp_path: Path,
) -> None:
    await _assert_child_uses_committed_profile_body(tmp_path, delete_source=True)


@pytest.mark.asyncio
async def test_child_profile_allowlist_applies_to_inherited_and_late_registered_tools(
    tmp_path: Path,
) -> None:
    requested = frozenset({"read", "ask_parent", "agent_send", "run_background"})
    home = tmp_path / "home"
    profile = home / "agents" / "bounded.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\n"
        "name: bounded\n"
        "description: bounded session tools\n"
        "accepts_follow_ups: true\n"
        f"tools: [{', '.join(sorted(requested))}]\n"
        "---\nbounded\n",
        encoding="utf-8",
    )
    preset = discover_session_agents(home=home).find("bounded")
    parent_store = ConversationStore(tmp_path / "parent", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=parent_store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog((preset,)),
    )

    async def available(arguments: dict[str, object]) -> str:
        del arguments
        return "available"

    for name in ("agent_send", "run_background", "inherited_hidden"):
        registry.register(name, available, binding="shared")
    parent_loop = AgentLoop(
        FakeBackend([]),
        parent_store,
        registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )
    child_store = ConversationStore(
        parent_store.session_dir / "agents", session_id="1", cwd=tmp_path
    )
    parent_loop._background_owner.track_store(child_store)
    child_loop, _ = await agent_runner_module._build_child_loop(
        parent_loop,
        child_backend=FakeBackend([]),
        child_store=child_store,
        child_instance_id=f"{parent_store.session_id}:1",
        child_depth=1,
        preset=preset,
        model=None,
        cwd_override=None,
        follow_up_loop=True,
        description="bounded",
        child_account_context=None,
        run_owner=ChildRunTransitionOwner(child_store, "test-call"),
    )
    child_loop.tool_registry.register("late_hidden", available)

    assert {schema["name"] for schema in child_loop.tool_registry.schemas} == requested
    allowed = await child_loop.tool_registry.execute(
        ToolCall("call-agent-send", "agent_send", {})
    )
    assert not allowed["isError"]
    assert allowed["content"][0]["text"] == "available"
    for name in ("inherited_hidden", "late_hidden"):
        result = await child_loop.tool_registry.execute(
            ToolCall(f"call-{name}", name, {})
        )
        assert result["isError"]
        assert "tool not allowed" in result["content"][0]["text"]

    await child_loop.close()
    child_store.close()
    await parent_loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_finish_enabled", [True, False])
async def test_restricted_profile_keeps_eligible_child_runtime_tools(
    tmp_path: Path,
    explicit_finish_enabled: bool,
) -> None:
    home = tmp_path / "home"
    profile = home / "agents" / "restricted.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\n"
        "name: restricted\n"
        "description: restricted background profile\n"
        "accepts_follow_ups: true\n"
        "explicit_finish: true\n"
        "tools: [read]\n"
        "---\nrestricted\n",
        encoding="utf-8",
    )
    preset = discover_session_agents(home=home).find("restricted")
    child_turn = (
        ScriptedTurn(
            tool_calls=[
                ToolCall(
                    "finish-1",
                    "finish",
                    {"status": "done", "summary": "finished"},
                )
            ]
        )
        if explicit_finish_enabled
        else ScriptedTurn([TextContent("finished")])
    )
    backend = PerActorFakeBackend(
        parent_turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "restricted-1",
                        "agent",
                        {
                            "prompt": "inspect the task",
                            "description": "restricted task",
                            "preset": "restricted",
                            "background": True,
                        },
                    )
                ]
            )
        ],
        child_turns={"inspect the task": [child_turn]},
        parent_prompt="start",
        gated_child_call=0,
    )
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog((preset,)),
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    loop.explicit_finish = explicit_finish_enabled

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await wait_background_owner(loop)
    notification = store.agent_notifications(pending_only=False)[-1]
    assert notification.data["status"] == "completed"

    child_tools = {
        schema["name"] for schema in backend.children["inspect the task"].calls[0][1]
    }
    assert "ask_parent" in child_tools
    if explicit_finish_enabled:
        assert {"finish", "agent_handoff"} <= child_tools
    else:
        assert {"finish", "agent_handoff"}.isdisjoint(child_tools)
    await loop.close()


@pytest.mark.asyncio
async def test_nested_profile_resolves_tools_hidden_by_parent_profile(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    profiles = {
        "orchestrator": "tools: [agent, read]\n",
        "lead": "tools: [bash]\n",
        "policy_denied": "tools: [write]\n",
    }
    for name, settings in profiles.items():
        profile = home / "agents" / f"{name}.md"
        profile.parent.mkdir(parents=True, exist_ok=True)
        profile.write_text(
            f"---\nname: {name}\ndescription: {name} profile\n{settings}---\n{name}\n",
            encoding="utf-8",
        )
    catalog = discover_session_agents(home=home)
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("root-agent", "orchestrator")]),
            ScriptedTurn(tool_calls=[_agent_call("nested-agent", "lead")]),
            ScriptedTurn(
                tool_calls=[
                    ToolCall("lead-bash", "bash", {"command": "printf nested-ok"})
                ]
            ),
            ScriptedTurn([TextContent("lead complete")]),
            ScriptedTurn(tool_calls=[_agent_call("denied-agent", "policy_denied")]),
            ScriptedTurn([TextContent("orchestrator complete")]),
        ]
    )
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
        tool_allow=("agent", "bash", "read", "write"),
        tool_deny=("write",),
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    orchestrator_tools = {schema["name"] for schema in backend.calls[1][1]}
    lead_tools = {schema["name"] for schema in backend.calls[2][1]}
    assert "bash" not in orchestrator_tools
    assert lead_tools == {"bash"}
    lead_store = ConversationStore(
        store.session_dir / "agents" / "1" / "agents", session_id="1"
    )
    bash_result = next(
        message.tool_result for message in branch_messages(lead_store) if message.tool_result
    )
    assert not bash_result.is_error
    assert "nested-ok" in bash_result.content
    orchestrator_store = ConversationStore(store.session_dir / "agents", session_id="1")
    denied_result = next(
        message.tool_result
        for message in branch_messages(orchestrator_store)
        if message.tool_result and message.tool_result.is_error
    )
    assert (
        "profile 'policy_denied' requests unavailable tools: write"
        in denied_result.content
    )

    orchestrator_store.close()
    lead_store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_monitor_shape_resolves_against_the_live_session_registry(
    tmp_path: Path,
) -> None:
    slack_names = {
        "slack__slack_read_channel",
        "slack__slack_read_thread",
        "slack__slack_search_channels",
        "slack__slack_search_public_and_private",
    }
    requested = {"read", "write", "bash", "ask_parent", *slack_names}
    home = tmp_path / "home"
    profile = home / "agents" / "monitor.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\n"
        "name: monitor\n"
        "description: monitor session tools\n"
        "allow_delegation: false\n"
        "accepts_follow_ups: true\n"
        "explicit_finish: true\n"
        f"tools: [{', '.join(sorted(requested))}]\n"
        "---\nmonitor\n",
        encoding="utf-8",
    )
    preset = discover_session_agents(home=home).find("monitor")
    parent_store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=parent_store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog((preset,)),
    )

    async def slack_tool(arguments: dict[str, object]) -> str:
        del arguments
        return "ok"

    for name in slack_names:
        registry.register(name, slack_tool, binding="shared")
    parent_loop = AgentLoop(
        FakeBackend([]),
        parent_store,
        registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )
    child_store = ConversationStore(
        parent_store.session_dir / "agents", session_id="1", cwd=tmp_path
    )
    parent_loop._background_owner.track_store(child_store)
    child_loop, _ = await agent_runner_module._build_child_loop(
        parent_loop,
        child_backend=FakeBackend([]),
        child_store=child_store,
        child_instance_id=f"{parent_store.session_id}:1",
        child_depth=1,
        preset=preset,
        model=None,
        cwd_override=None,
        follow_up_loop=True,
        description="monitor",
        child_account_context=None,
        run_owner=ChildRunTransitionOwner(child_store, "test-call"),
    )

    assert {schema["name"] for schema in child_loop.tool_registry.schemas} == requested

    await child_loop.close()
    child_store.close()
    await parent_loop.close()


@pytest.mark.asyncio
async def test_child_spawn_reports_every_unresolved_profile_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    profile = home / "agents" / "external.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\n"
        "name: external\n"
        "description: external tools\n"
        "tools: [present_external, denied_external]\n"
        "---\nexternal\n",
        encoding="utf-8",
    )
    preset = discover_session_agents(home=home).find("external")
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog((preset,)),
        tool_deny=("denied_external",),
    )
    registry.register("present_external", lambda arguments: "present")
    registry.register("denied_external", lambda arguments: "denied")
    loop = AgentLoop(
        FakeBackend([]),
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    child_backend = FakeBackend([ScriptedTurn([TextContent("degraded")])])
    monkeypatch.setattr(
        agent_runner_module,
        "resolve_child_backend",
        lambda _loop, _model: (child_backend, None),
    )
    call = _agent_call(agent_type="external")

    result = await loop._run_agent_tool(
        call,
        call.arguments,
        AbortGenerationRegistry().new_generation(),
        None,
    )

    assert result["isError"] is True
    assert "external" in result["content"][0]["text"]
    assert "denied_external" in result["content"][0]["text"]
    assert child_backend.calls == []
    await loop.close()


@pytest.mark.asyncio
async def test_unknown_agent_type_returns_loud_error(tmp_path: Path) -> None:
    call = _agent_call()
    call = ToolCall(
        call.id,
        call.name,
        {**call.arguments, "agent_type": "unknown"},
    )
    backend = FakeBackend([])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    result = await loop._run_agent_tool(
        call,
        call.arguments,
        AbortGenerationRegistry().new_generation(),
        None,
    )

    assert result["isError"] is True
    assert "unknown agent_type" in result["content"][0]["text"]
    assert not (store.session_dir / "agents").exists()


def test_explicit_finish_child_prompt_explains_finish() -> None:
    prompt = _compose_child_system_prompt(
        "parent instructions",
        replace(GENERAL_PRESET, explicit_finish=True),
        explicit_finish=True,
    )

    assert "this run ends only when you call the `finish` tool" in prompt
    assert "Ending a turn without calling `finish` leaves you idle" in prompt


def test_child_without_explicit_finish_has_no_finish_guidance() -> None:
    prompt = _compose_child_system_prompt("parent instructions", GENERAL_PRESET)

    assert "this run ends only when you call the `finish` tool" not in prompt


@pytest.mark.asyncio
async def test_typed_preamble_composes_with_child_system_prompt(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type="explore")]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend,
            store,
            max_turns=1,
            system_prompt="existing child instructions",
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    child_system = backend.calls[1][0][0]
    system_text = " ".join(
        block.text for block in child_system.content if isinstance(block, TextContent)
    )
    assert "You are an explore sub-agent." in system_text
    assert "existing child instructions" in system_text


@pytest.mark.asyncio
async def test_child_registry_preserves_parent_pre_execution_hook(
    tmp_path: Path,
) -> None:
    child_call = ToolCall("child-bash", "bash", {"cmd": "echo no"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(tool_calls=[child_call]),
            ScriptedTurn([TextContent("hook denied")]),
        ]
    )
    observed: list[str] = []

    def deny_bash(name: str, arguments: dict[str, object]) -> str | None:
        del arguments
        observed.append(name)
        return "denied by test hook" if name == "bash" else None

    store = ConversationStore(tmp_path)
    registry = ToolRegistry(
        store.cwd, pre_execute_hook=deny_bash, skill_catalog=SkillCatalog.empty()
    )
    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert observed[-1] == "bash"
    child_messages = branch_messages(ConversationStore(
        store.session_dir / "agents", session_id="1"
    ))
    denied = next(
        message.tool_result for message in child_messages if message.tool_result
    )
    assert denied.is_error
    assert "denied by test hook" in denied.content


@pytest.mark.asyncio
async def test_child_registry_isolates_todo_store_and_other_session_tools(
    tmp_path: Path,
) -> None:
    sessions = tmp_path / "sessions"
    parent_store = ConversationStore(sessions, session_id="parent", cwd=tmp_path)
    child_store = ConversationStore(sessions, session_id="child", cwd=tmp_path)
    parent_store.set_todo_items([{"content": "parent work", "status": "pending"}])
    (tmp_path / "nested").mkdir()
    registry = ToolRegistry(
        parent_store.cwd, session_store=parent_store, skill_catalog=SkillCatalog.empty()
    )
    child_registry = registry.clone_for_session(child_store)
    child_loop = AgentLoop(
        FakeBackend([]),
        child_store,
        registry=child_registry,
        skill_catalog=SkillCatalog.empty(),
    )
    widget = TodoWidget(parent_store)

    await child_loop.tool_registry.execute(
        ToolCall(
            "child-todo",
            "todo",
            {"items": [{"content": "child work", "status": "pending"}]},
        )
    )
    await child_loop.tool_registry.execute(
        ToolCall("child-bash", "bash", {"cmd": "cd nested && pwd"})
    )

    assert parent_store.todo_items() == [
        {"content": "parent work", "status": "pending"}
    ]
    assert child_store.todo_items() == [{"content": "child work", "status": "pending"}]
    assert widget.visible
    assert parent_store.bash_cwd == str(tmp_path)
    assert child_store.bash_cwd == str(tmp_path / "nested")

    await child_loop.close()
    await registry.close()
    child_store.close()
    parent_store.close()


@pytest.mark.asyncio
async def test_plan_child_writes_todo_items_to_its_own_store(tmp_path: Path) -> None:
    plan_items = [{"content": "review findings", "status": "pending"}]
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type="plan")]),
            ScriptedTurn(
                tool_calls=[ToolCall("plan-todo", "todo", {"items": plan_items})]
            ),
            ScriptedTurn([TextContent("plan complete")]),
        ]
    )
    store = ConversationStore(tmp_path)
    store.set_todo_items([{"content": "parent work", "status": "pending"}])
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    assert store.todo_items() == [{"content": "parent work", "status": "pending"}]
    assert child_store.todo_items() == plan_items
    await loop.close()


@pytest.mark.asyncio
async def test_child_todos_do_not_make_an_empty_parent_widget_visible(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "sessions", session_id="parent")
    child_store = ConversationStore(parent_store.session_dir / "agents", session_id="1")
    registry = ToolRegistry(
        parent_store.cwd,
        session_store=parent_store,
        skill_catalog=SkillCatalog.empty(),
    )
    child_registry = registry.clone_for_session(child_store)
    child_loop = AgentLoop(
        FakeBackend([]),
        child_store,
        registry=child_registry,
        skill_catalog=SkillCatalog.empty(),
    )

    await child_loop.tool_registry.execute(
        ToolCall(
            "child-todo",
            "todo",
            {"items": [{"content": "child work", "status": "pending"}]},
        )
    )

    assert not TodoWidget(parent_store).visible
    assert child_store.todo_items() == [{"content": "child work", "status": "pending"}]
    await child_loop.close()
    await registry.close()


@pytest.mark.asyncio
async def test_delegated_approvals_use_child_instance_keys(tmp_path: Path) -> None:
    parent_store = ConversationStore(tmp_path / "sessions", session_id="parent")
    policy = ApprovalPolicy(store=parent_store)
    call_a = ToolCall("same-request", "bash", {"cmd": "a"})
    call_b = ToolCall("same-request", "bash", {"cmd": "b"})
    child_a = ConversationStore(tmp_path / "children", session_id="a")
    child_b = ConversationStore(tmp_path / "children", session_id="b")
    policy_a = ChildApprovalPolicy(policy, child_a, "a", "child-a")
    policy_b = ChildApprovalPolicy(policy, child_b, "b", "child-b")
    try:

        child_a_signal = AbortGenerationRegistry().new_generation()
        child_b_signal = AbortGenerationRegistry().new_generation()
        task_a = asyncio.create_task(
            policy_a.authorize(
                call_a,
                child_a_signal,
                capability=_approval_capability(call_a.name, call_a.arguments),
            )
        )
        task_b = asyncio.create_task(
            policy_b.authorize(
                call_b,
                child_b_signal,
                capability=_approval_capability(call_b.name, call_b.arguments),
            )
        )
        async with asyncio.timeout(10):
            while len(await asyncio.wait_for(policy.pending_requests(), 10)) < 2:
                await asyncio.sleep(0)

        pending = {request.key for request in (await asyncio.wait_for(policy.pending_requests(), 10))}
        assert pending == {("child-a", "same-request"), ("child-b", "same-request")}
        assert policy.approve(("child-a", "same-request"))
        assert policy.deny(("child-b", "same-request"))
        assert await asyncio.wait_for(task_a, 10) == ApprovalDecision.ALLOW
        assert await asyncio.wait_for(task_b, 10) == ApprovalDecision.DENY
        child_a_signal.abort()
        child_b_signal.abort()
    finally:
        child_a.close()
        child_b.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_parent_relative_allow_rule_does_not_authorize_child_other_repo(
    tmp_path: Path,
) -> None:
    parent_cwd = tmp_path / "parent"
    child_cwd = tmp_path / "child"
    parent_cwd.mkdir()
    child_cwd.mkdir()
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    policy = ApprovalPolicy(store=parent_store, always_allow={"write(src/**)"})
    child_policy = ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-1",
        parent_cwd=parent_cwd,
        child_cwd=child_cwd,
    )

    assert (
        await _child_approval_decision(child_policy, _approval_capability("write", {"path": "src/file.py"}))
        is ApprovalDecision.ASK
    )


@pytest.mark.parametrize("tool_name", ["bash", "run_background"])
@pytest.mark.asyncio
async def test_parent_shell_allow_does_not_authorize_child_other_cwd(
    tmp_path: Path, tool_name: str
) -> None:
    parent_cwd = tmp_path / "parent"
    child_cwd = tmp_path / "child"
    parent_cwd.mkdir()
    child_cwd.mkdir()
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    policy = ApprovalPolicy(
        store=parent_store, always_allow={f"{tool_name}(git clean*)"}
    )
    child_policy = ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-1",
        parent_cwd=parent_cwd,
        child_cwd=child_cwd,
    )

    assert (
        await _child_approval_decision(child_policy,
            _approval_capability(tool_name, {"command": "git clean -fd"})
        )
        is ApprovalDecision.ASK
    )


@pytest.mark.asyncio
async def test_parent_shell_allow_applies_in_same_cwd(tmp_path: Path) -> None:
    cwd = tmp_path / "repo"
    cwd.mkdir()
    parent_store = ConversationStore(tmp_path / "sessions", cwd=cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=cwd)
    policy = ApprovalPolicy(store=parent_store, always_allow={"bash(git status*)"})
    child_policy = ChildApprovalPolicy(
        policy, child_store, "child", "child-1", parent_cwd=cwd, child_cwd=cwd
    )

    assert (
        await _child_approval_decision(child_policy,
            _approval_capability("bash", {"command": "git status --short"})
        )
        is ApprovalDecision.ALLOW
    )

    alias = tmp_path / "repo-alias"
    alias.symlink_to(cwd, target_is_directory=True)
    aliased_child = ChildApprovalPolicy(
        policy,
        ConversationStore(tmp_path / "aliased-children", cwd=alias),
        "child",
        "child-2",
        parent_cwd=cwd,
        child_cwd=alias,
    )
    assert (
        await _child_approval_decision(aliased_child,
            _approval_capability("bash", {"command": "git status --short"})
        )
        is ApprovalDecision.ALLOW
    )


@pytest.mark.asyncio
async def test_child_shell_explicit_cwd_and_persisted_cd_respected(tmp_path: Path) -> None:
    parent_cwd = tmp_path / "repo"
    other_cwd = parent_cwd / "other"
    other_cwd.mkdir(parents=True)
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=parent_cwd)
    policy = ApprovalPolicy(store=parent_store, always_allow={"bash(git status*)"})
    child_policy = ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-1",
        parent_cwd=parent_cwd,
        child_cwd=parent_cwd,
    )

    assert (
        await _child_approval_decision(child_policy,
            _approval_capability("bash", {"command": "git status", "cwd": "other"})
        )
        is ApprovalDecision.ASK
    )
    child_store.set_bash_cwd(str(other_cwd))
    assert (
        await _child_approval_decision(child_policy, _approval_capability("bash", {"command": "git status"}))
        is ApprovalDecision.ASK
    )


@pytest.mark.asyncio
async def test_parent_allow_rule_still_applies_when_child_path_resolves_inside_it(
    tmp_path: Path,
) -> None:
    parent_cwd = tmp_path / "parent"
    child_cwd = parent_cwd / "src"
    child_cwd.mkdir(parents=True)
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    policy = ApprovalPolicy(store=parent_store, always_allow={"write(src/**)"})
    child_policy = ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-1",
        parent_cwd=parent_cwd,
        child_cwd=child_cwd,
    )

    assert (
        await _child_approval_decision(child_policy, _approval_capability("write", {"path": "nested/file.py"}))
        is ApprovalDecision.ALLOW
    )


@pytest.mark.asyncio
async def test_symlink_out_of_allowed_tree_not_auto_allowed(tmp_path: Path) -> None:
    parent_cwd = tmp_path / "parent"
    outside = tmp_path / "outside"
    (parent_cwd / "src").mkdir(parents=True)
    outside.mkdir()
    (parent_cwd / "src" / "link").symlink_to(outside, target_is_directory=True)
    policy = _child_path_policy(tmp_path, parent_cwd)

    assert (
        await _child_approval_decision(policy, _approval_capability("write", {"path": "src/link/file.py"}))
        is ApprovalDecision.ASK
    )


@pytest.mark.asyncio
async def test_symlink_into_allowed_tree_behavior(tmp_path: Path) -> None:
    """A child alias into the canonical allowed tree remains auto-allowed."""

    parent_cwd = tmp_path / "parent"
    child_cwd = tmp_path / "child"
    (parent_cwd / "src").mkdir(parents=True)
    child_cwd.mkdir()
    (child_cwd / "alias").symlink_to(parent_cwd / "src", target_is_directory=True)
    policy = _child_path_policy(tmp_path, parent_cwd, child_cwd=child_cwd)

    assert (
        await _child_approval_decision(policy, _approval_capability("write", {"path": "alias/file.py"}))
        is ApprovalDecision.ALLOW
    )


@pytest.mark.asyncio
async def test_nonexistent_target_under_symlinked_ancestor_canonicalized(
    tmp_path: Path,
) -> None:
    parent_cwd = tmp_path / "parent"
    outside = tmp_path / "outside"
    (parent_cwd / "src").mkdir(parents=True)
    outside.mkdir()
    (parent_cwd / "src" / "link").symlink_to(outside, target_is_directory=True)
    policy = _child_path_policy(tmp_path, parent_cwd)

    assert (
        await _child_approval_decision(policy,
            _approval_capability(
                "write", {"path": "src/link/missing/directory/file.py"}
            )
        )
        is ApprovalDecision.ASK
    )


def _child_path_policy(
    tmp_path: Path, parent_cwd: Path, *, child_cwd: Path | None = None
) -> ChildApprovalPolicy:
    child_cwd = child_cwd or parent_cwd
    parent_store = ConversationStore(tmp_path / "path-sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "path-children", cwd=child_cwd)
    policy = ApprovalPolicy(store=parent_store, always_allow={"write(src/**)"})
    return ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-path",
        parent_cwd=parent_cwd,
        child_cwd=child_cwd,
    )


def test_child_approval_card_shows_effective_cwd_and_resolved_path(
    tmp_path: Path,
) -> None:
    parent_cwd = tmp_path / "parent"
    child_cwd = tmp_path / "child"
    parent_cwd.mkdir()
    active_cwd = child_cwd / "sub"
    active_cwd.mkdir(parents=True)
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    child_store.set_bash_cwd(active_cwd)
    policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-1",
        parent_cwd=parent_cwd,
        child_cwd=child_cwd,
    )
    call = ToolCall("write-request", "write", {"path": "src/file.py", "content": "x"})
    request = asyncio.run(
        child_policy.prepare(
            call, capability=_approval_capability(call.name, call.arguments)
        )
    )

    assert request is not None
    assert request.effective_cwd is None
    assert request.resolved_path == str(active_cwd / "src/file.py")
    output = StringIO()
    Console(file=output, force_terminal=False, width=200).print(
        render_approval_card(
            request.tool_call.name,
            request.tool_call.arguments,
            execution_display=(request.effective_cwd, request.resolved_path),
        )
    )
    card = output.getvalue()
    assert "cwd=" not in card
    assert f"resolved_path={active_cwd / 'src/file.py'}" in card


def test_child_shell_approval_shows_cwd(tmp_path: Path) -> None:
    parent_cwd = tmp_path / "parent"
    child_cwd = tmp_path / "child"
    shell_cwd = child_cwd / "nested"
    parent_cwd.mkdir()
    shell_cwd.mkdir(parents=True)
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        policy,
        child_store,
        "child",
        "child-1",
        parent_cwd=parent_cwd,
        child_cwd=child_cwd,
    )
    calls = (
        ToolCall("bash-request", "bash", {"command": "pwd", "cwd": "nested"}),
        ToolCall(
            "background-request",
            "run_background",
            {"command": "pwd", "cwd": "nested"},
        ),
    )
    for call in calls:
        request = asyncio.run(
            child_policy.prepare(
                call, capability=_approval_capability(call.name, call.arguments)
            )
        )
        assert request is not None
        assert request.effective_cwd == str(shell_cwd)
        assert request.resolved_path is None
        output = StringIO()
        Console(file=output, force_terminal=False, width=200).print(
            render_approval_card(
                request.tool_call.name,
                request.tool_call.arguments,
                execution_display=(request.effective_cwd, request.resolved_path),
            )
        )
        assert f"cwd={shell_cwd}" in output.getvalue()


@pytest.mark.asyncio
async def test_child_approval_cleanup_removes_pending_requests(tmp_path: Path) -> None:
    parent_store = ConversationStore(tmp_path / "sessions", session_id="parent")
    policy = ApprovalPolicy(store=parent_store)
    child_store = ConversationStore(tmp_path / "children", session_id="child")
    child_policy = ChildApprovalPolicy(policy, child_store, "child", "child-1")
    try:
        signal = AbortGenerationRegistry().new_generation()
        call = ToolCall("pending", "bash", {"cmd": "wait"})
        task = asyncio.create_task(
            child_policy.authorize(
                call,
                signal,
                capability=_approval_capability(call.name, call.arguments),
            )
        )
        async with asyncio.timeout(10):
            while not (await asyncio.wait_for(policy.pending_requests(), 10)):
                await asyncio.sleep(0)

        await child_policy.cleanup()
        assert await asyncio.wait_for(task, 10) == ApprovalDecision.DENY
        assert (await asyncio.wait_for(policy.pending_requests(), 10)) == []
        signal.abort()
    finally:
        child_store.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_child_policy_inherits_scoped_rules_and_delegates_prompts(
    tmp_path: Path,
) -> None:
    """ZETA-86: scoped rules apply to children; unmatched calls still surface."""

    parent_store = ConversationStore(tmp_path / "sessions", session_id="parent")
    policy = ApprovalPolicy(
        store=parent_store,
        always_allow={"bash(git status*)"},
        always_deny={"bash(rm *)"},
    )
    child_store = ConversationStore(tmp_path / "children", session_id="child")
    child_policy = ChildApprovalPolicy(policy, child_store, "child", "child-1")
    try:

        assert (
            await _child_approval_decision(child_policy, _approval_capability("bash", {"command": "git status"}))
            is ApprovalDecision.ALLOW
        )
        assert (
            await _child_approval_decision(child_policy, _approval_capability("bash", {"command": "rm -rf /"}))
            is ApprovalDecision.DENY
        )
        prepared_call = ToolCall("ok", "bash", {"command": "git status"})
        assert (
            await child_policy.prepare(
                prepared_call,
                capability=_approval_capability(
                    prepared_call.name, prepared_call.arguments
                ),
            )
            is None
        )
        assert child_policy.notices == ()

        signal = AbortGenerationRegistry().new_generation()
        call = ToolCall("pending", "bash", {"command": "git push"})
        task = asyncio.create_task(
            child_policy.authorize(
                call, signal, capability=_approval_capability(call.name, call.arguments)
            )
        )
        async with asyncio.timeout(10):
            while not (await asyncio.wait_for(policy.pending_requests(), 10)):
                await asyncio.sleep(0)

        assert [request.key for request in (await asyncio.wait_for(policy.pending_requests(), 10))] == [
            ("child-1", "pending")
        ]
        assert policy.approve(("child-1", "pending"))
        assert await asyncio.wait_for(task, 10) is ApprovalDecision.ALLOW
        signal.abort()
    finally:
        child_store.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_child_loop_inherits_argument_scoped_approval_rules(
    tmp_path: Path,
) -> None:
    """ZETA-86: the agent tool's child loop is gated by the parent's scoped rules."""

    allowed_call = ToolCall("child-echo", "bash", {"command": "echo scoped-ok"})
    denied_call = ToolCall("child-rm", "bash", {"command": "rm -rf nothing-here"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(tool_calls=[allowed_call, denied_call]),
            ScriptedTurn([TextContent("child done")]),
        ]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(
        store=store,
        always_allow={"bash(echo *)"},
        default=ApprovalDecision.DENY,
    )

    await _collect(
        AgentLoop(
            backend,
            store,
            approval_policy=policy,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    child_messages = branch_messages(ConversationStore(
        store.session_dir / "agents", session_id="1"
    ))
    results = {
        message.tool_result.tool_call_id: message.tool_result
        for message in child_messages
        if message.tool_result
    }
    assert not results["child-echo"].is_error
    assert "scoped-ok" in results["child-echo"].content
    assert results["child-rm"].is_error
    assert results["child-rm"].content == "tool execution denied"


@pytest.mark.asyncio
async def test_child_abort_closes_all_loop_tasks(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def wait_forever(arguments: dict[str, object], abort_signal) -> str:
        del arguments
        started.set()
        await await_or_fail(abort_signal.wait(), what="test await")
        return "stopped"

    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(tool_calls=[ToolCall("child-wait", "wait", {})]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(store.cwd, skill_catalog=SkillCatalog.empty())
    registry.register("wait", wait_forever, binding="shared")
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    baseline = set(asyncio.all_tasks())
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        try:
            await asyncio.wait_for(started.wait(), 10)
        except TimeoutError:
            pytest.fail("child turn never started")
        loop.abort()
        await await_or_fail(task, what="test await")
    finally:
        if not task.done():
            task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        await loop.close()

    assert not [
        child_task
        for child_task in asyncio.all_tasks()
        if child_task not in baseline and not child_task.done()
    ]


@pytest.mark.parametrize("explicit_tool_schemas", [False, True])
@pytest.mark.asyncio
async def test_root_at_depth_cap_hides_agent_schema_and_rejects_forged_call(
    tmp_path: Path, explicit_tool_schemas: bool
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("blocked")]),
            ScriptedTurn([TextContent("complete")]),
        ]
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    loop = AgentLoop(
        backend,
        ConversationStore(tmp_path / "session"),
        registry=registry,
        tool_schemas=registry.schemas if explicit_tool_schemas else None,
        max_agent_depth=0,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert "agent" not in {schema["name"] for schema in backend.calls[0][1]}
    refused_result = next(
        message.tool_result
        for message in backend.calls[1][0]
        if message.tool_result and message.tool_result.tool_call_id == "blocked"
    )
    assert refused_result.is_error
    assert refused_result.content.startswith(
        "agent error: maximum agent nesting depth is 0"
    )


@pytest.mark.asyncio
async def test_default_depth_allows_three_delegations_and_stops_there(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("child")]),
            ScriptedTurn(tool_calls=[_agent_call("grandchild")]),
            ScriptedTurn(tool_calls=[_agent_call("great-grandchild")]),
            ScriptedTurn(tool_calls=[_agent_call("refused-depth-four")]),
            ScriptedTurn([TextContent("depth three complete")]),
            ScriptedTurn([TextContent("depth two complete")]),
            ScriptedTurn([TextContent("depth one complete")]),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert [
        "agent" in {schema["name"] for schema in schemas}
        for _, schemas in backend.calls[:4]
    ] == [
        True,
        True,
        True,
        False,
    ]
    refused_result = next(
        message.tool_result
        for message in backend.calls[4][0]
        if message.tool_result
        and message.tool_result.tool_call_id == "refused-depth-four"
    )
    assert refused_result.is_error
    assert refused_result.content.startswith(
        "agent error: maximum agent nesting depth is 3"
    )


@pytest.mark.asyncio
async def test_configured_depth_five_allows_five_delegations(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text("[agents]\nmax_depth = 5\n", encoding="utf-8")
    try:
        configured_depth = getattr(
            load_settings(home=home).settings, "agents_max_depth", None
        )
    except SettingsError:
        configured_depth = None
    assert configured_depth == 5

    backend = FakeBackend(
        [
            *(
                ScriptedTurn(tool_calls=[_agent_call(f"depth-{depth}")])
                for depth in range(1, 6)
            ),
            ScriptedTurn([TextContent("depth five complete")]),
            *(
                ScriptedTurn([TextContent(f"depth {depth} complete")])
                for depth in range(4, 0, -1)
            ),
        ]
    )
    store = ConversationStore(tmp_path / "session")
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        max_agent_depth=configured_depth,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert [
        "agent" in {schema["name"] for schema in schemas}
        for _, schemas in backend.calls[:6]
    ] == [True, True, True, True, True, False]


@pytest.mark.asyncio
async def test_custom_profile_can_grant_itself_delegation(tmp_path: Path) -> None:
    home = tmp_path / "home"
    profile = home / "agents" / "delegator.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\nname: delegator\ndescription: delegates work\ntools: [agent]\n---\n"
        "delegate the task\n",
        encoding="utf-8",
    )
    catalog = discover_session_agents(home=home)
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("child", "delegator")]),
            ScriptedTurn(tool_calls=[_agent_call("grandchild")]),
            ScriptedTurn([TextContent("grandchild complete")]),
            ScriptedTurn([TextContent("child complete")]),
        ]
    )
    store = ConversationStore(tmp_path / "session")
    registry = ToolRegistry(
        store.cwd,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )

    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    child_result = next(
        message.tool_result
        for message in branch_messages(ConversationStore(
            store.session_dir / "agents", session_id="1"
        ))
        if message.tool_result
    )
    assert not child_result.is_error
    assert child_result.content.startswith("grandchild complete")

    explore_backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("explore", "explore")]),
            ScriptedTurn([TextContent("explore complete")]),
        ]
    )
    explore_store = ConversationStore(tmp_path / "explore-session")
    await _collect(
        AgentLoop(
            explore_backend,
            explore_store,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )
    explore_tools = {schema["name"] for schema in explore_backend.calls[1][1]}
    assert "agent" not in explore_tools


@pytest.mark.asyncio
async def test_explicit_agent_profile_starts_at_its_depth_cap(tmp_path: Path) -> None:
    home = tmp_path / "home"
    profile = home / "agents" / "capped-delegator.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "---\nname: capped-delegator\ndescription: capped delegator\n"
        "tools: [agent]\nmax_child_depth: 1\n---\ndelegate when available\n",
        encoding="utf-8",
    )
    catalog = discover_session_agents(home=home)
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("capped child", "capped-delegator")]),
            ScriptedTurn(tool_calls=[_agent_call("refused grandchild")]),
            ScriptedTurn([TextContent("capped child complete")]),
        ]
    )
    store = ConversationStore(tmp_path / "session")
    registry = ToolRegistry(
        store.cwd,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )

    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert "agent" not in {schema["name"] for schema in backend.calls[1][1]}
    refused_result = next(
        message.tool_result
        for message in backend.calls[2][0]
        if message.tool_result
        and message.tool_result.tool_call_id == "refused grandchild"
    )
    assert refused_result.is_error
    assert refused_result.content.startswith(
        "agent error: maximum agent nesting depth is 1"
    )
    child_result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert not child_result.is_error
    assert child_result.content.startswith("capped child complete")


@pytest.mark.asyncio
async def test_profile_max_child_depth_only_lowers_the_parent_limit(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    agents = home / "agents"
    agents.mkdir(parents=True)
    (agents / "lower.md").write_text(
        "---\nname: lower\ndescription: lower limit\nmax_child_depth: 1\n---\nlower\n",
        encoding="utf-8",
    )
    (agents / "raise.md").write_text(
        "---\nname: raise\ndescription: cannot raise\nmax_child_depth: 5\n---\nraise\n",
        encoding="utf-8",
    )
    catalog = discover_session_agents(home=home)
    assert catalog.find("lower").max_child_depth == 1
    assert all("max_child_depth" not in item for item in catalog.to_snapshot())

    async def child_agent_schemas(profile_name: str, parent_limit: int) -> set[str]:
        backend = FakeBackend(
            [
                ScriptedTurn(tool_calls=[_agent_call("child", profile_name)]),
                ScriptedTurn([TextContent("child complete")]),
            ]
        )
        store = ConversationStore(tmp_path / profile_name)
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            skill_catalog=SkillCatalog.empty(),
            agent_catalog=catalog,
        )
        loop = AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        )
        loop.max_agent_depth = parent_limit
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        return {schema["name"] for schema in backend.calls[1][1]}

    assert "agent" not in await child_agent_schemas("lower", 3)
    assert "agent" not in await child_agent_schemas("raise", 1)


@pytest.mark.asyncio
async def test_session_handler_binding_is_required(tmp_path: Path) -> None:
    async with AsyncExitStack() as stack:
        store = ConversationStore(tmp_path)
        loop = AgentLoop(
            FakeBackend([]),
            store,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        )
        stack.push_async_callback(loop.close)
        register_ask_parent(
            loop.tool_registry,
            child_instance_id="classification-probe",
            channel=loop._background_owner.conversation_channel,
        )
        assert loop.tool_registry.definitions_by_name["ask_parent"].binding == "loop"

        async def unclassified_handler(
            _registry: ToolRegistry, _arguments: dict[str, object]
        ) -> str:
            return "unclassified"

        with pytest.raises(
            TypeError, match="required keyword-only argument: 'binding'"
        ):
            loop.tool_registry.register_session_tool(
                "unclassified",
                unclassified_handler,  # type: ignore[call-arg]
            )


class NestedLoopBoundHandlerBackend(OfflineBackend):
    def __init__(self, *, child_a_profile: str) -> None:
        self.child_a_profile = child_a_profile
        self.lead_schemas: set[str] = set()
        self.child_a_schemas: set[str] = set()
        self.registry_clones: list[tuple[ToolRegistry, ToolRegistry]] = []
        self.child_a_started = asyncio.Event()
        self.child_a_finished = asyncio.Event()
        self.child_a_id: str | None = None
        self.child_a_path: Path | None = None
        self.child_b_started = asyncio.Event()
        self.release_child_b = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        prompt = _last_user_prompt(messages)
        results = {
            message.tool_result.tool_call_id: message.tool_result
            for message in messages
            if message.tool_result is not None
        }
        if prompt == "root":
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "lead",
                        "agent",
                        {
                            "prompt": "lead",
                            "description": "lead",
                            "preset": "nested-lead",
                            "background": True,
                        },
                    )
                )
            ]
        elif prompt == "lead" and "child-a" not in results:
            self.lead_schemas = {schema["name"] for schema in tool_schemas}
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "child-a",
                        "agent",
                        {
                            "prompt": "child-a",
                            "description": "child a",
                            "preset": self.child_a_profile,
                            "background": True,
                        },
                    )
                ),
                ToolUseContent(
                    ToolCall(
                        "child-b",
                        "agent",
                        {
                            "prompt": "child-b",
                            "description": "child b",
                            "preset": "nested-plain",
                            "background": True,
                        },
                    )
                ),
            ]
        elif prompt == "lead":
            blocks = [TextContent("lead remains available")]
        elif prompt == "child-a":
            self.child_a_schemas = {schema["name"] for schema in tool_schemas}
            self.child_a_started.set()
            if self.child_a_profile == "nested-plain" and "handoff-a" not in results:
                if "agent_handoff" in self.child_a_schemas:
                    blocks = [
                        ToolUseContent(
                            ToolCall(
                                "handoff-a",
                                "agent_handoff",
                                {"reason": "done", "outputs": "none"},
                            )
                        )
                    ]
                else:
                    blocks = [TextContent("child a done")]
            elif "finish-a" not in results:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "finish-a",
                            "finish",
                            {"status": "done", "summary": "child a done"},
                        )
                    )
                ]
            else:
                blocks = [TextContent("child a done")]
        elif prompt == "child-b":
            self.child_b_started.set()
            await await_or_fail(
                self.release_child_b.wait(), what="release nested child b"
            )
            blocks = [TextContent("child b done")]
        else:
            blocks = [TextContent("done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


def _nested_handler_catalog() -> AgentCatalog:
    return AgentCatalog(
        (
            AgentPreset(
                name="nested-lead",
                preamble="lead",
                selection_guidance="test lead",
                tool_names=None,
                accepts_follow_ups=True,
                explicit_finish=True,
            ),
            AgentPreset(
                name="nested-plain",
                preamble="child",
                selection_guidance="test unrestricted child",
                tool_names=None,
                accepts_follow_ups=True,
                explicit_finish=False,
            ),
            AgentPreset(
                name="nested-finisher",
                preamble="child",
                selection_guidance="test explicit finisher",
                tool_names=None,
                accepts_follow_ups=True,
                explicit_finish=True,
            ),
        )
    )


async def _run_nested_loop_bound_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stack: AsyncExitStack,
    *,
    child_a_profile: str,
) -> tuple[AgentLoop, ConversationStore, NestedLoopBoundHandlerBackend]:
    backend = NestedLoopBoundHandlerBackend(child_a_profile=child_a_profile)
    store = ConversationStore(tmp_path, cwd=tmp_path)
    skill_catalog = SkillCatalog.empty()
    agent_catalog = _nested_handler_catalog()

    async def runtime_schema_tool(_arguments: dict[str, object]) -> str:
        return "runtime schema"

    registry = select_tool_registry(
        store,
        tools={"runtime_schema": runtime_schema_tool},
        registry=None,
        skill_catalog=skill_catalog,
        agent_catalog=agent_catalog,
        tool_schemas=[
            {
                "name": "runtime_schema",
                "description": "runtime schema test tool",
                "parameters": {"type": "object", "additionalProperties": False},
            }
        ],
    )
    _register_discovered_tools(registry)
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=skill_catalog,
        agent_catalog=agent_catalog,
    )
    loop.explicit_finish = True
    stack.push_async_callback(loop.close)
    stack.callback(backend.release_child_b.set)
    assert loop.tool_registry.register_mcp(
        "test_mcp",
        lambda _arguments: "mcp",
        owner=object(),
        generation=1,
        requires_approval=False,
    )
    original_clone = ToolRegistry.clone_for_session

    def observe_clone(
        registry: ToolRegistry, *args: object, **kwargs: object
    ) -> ToolRegistry:
        clone = original_clone(registry, *args, **kwargs)
        backend.registry_clones.append((registry, clone))
        return clone

    monkeypatch.setattr(ToolRegistry, "clone_for_session", observe_clone)
    original_unregister = loop._background_owner.unregister

    def observe_unregister(instance_id: str) -> None:
        if loop._background_owner._descriptions.get(instance_id) == "child a":
            backend.child_a_path = loop._background_owner._child_stores[instance_id].session_dir
            backend.child_a_id = instance_id
            backend.child_a_finished.set()
        original_unregister(instance_id)

    # test-contract: seam observe the one release of child a's registration
    monkeypatch.setattr(loop._background_owner, "unregister", observe_unregister)
    await _collect(loop.run_turn("root", origin=MessageOrigin.USER))
    await await_or_fail(
        backend.child_a_started.wait(), what="nested child a start"
    )
    return loop, store, backend


@pytest.mark.asyncio
async def test_unrestricted_nested_child_never_receives_parent_loop_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with AsyncExitStack() as stack:
        loop, store, backend = await _run_nested_loop_bound_case(
            tmp_path, monkeypatch, stack, child_a_profile="nested-plain"
        )

        assert {"finish", "agent_handoff"}.isdisjoint(backend.child_a_schemas)
        assert backend.child_a_schemas == backend.lead_schemas - {
            "finish",
            "agent_handoff",
        }
        assert {"runtime_schema", "skill", "test_mcp"} <= backend.child_a_schemas
        await await_or_fail(
            backend.child_a_finished.wait(), what="nested child a finish"
        )
        await await_or_fail(
            backend.child_b_started.wait(), what="nested child b start"
        )
        lead_id = next(
            instance_id
            for instance_id, description in loop._background_owner._descriptions.items()
            if description == "lead"
        )
        child_b_id = next(
            instance_id
            for instance_id, description in loop._background_owner._descriptions.items()
            if description == "child b"
        )
        assert lead_id in loop._background_owner._cancellers
        assert loop._background_owner._parent_ids[child_b_id] == lead_id
        assert backend.child_a_path is not None
        lead_registry, child_a_registry = next(
            (parent, child)
            for parent, child in backend.registry_clones
            if child._session_store is not None
            and child._session_store.session_dir == backend.child_a_path
        )
        assert any(
            parent is loop.tool_registry and child is lead_registry
            for parent, child in backend.registry_clones
        )
        for registry in {
            loop.tool_registry,
            *(child for _parent, child in backend.registry_clones),
        }:
            assert all(
                definition.binding in {"loop", "shared"}
                for definition in registry.definitions_by_name.values()
            )
        parent_ask = lead_registry.definitions_by_name["ask_parent"]
        child_ask = child_a_registry.definitions_by_name["ask_parent"]
        assert parent_ask.binding == child_ask.binding == "loop"
        assert parent_ask.handler is not child_ask.handler
        assert parent_ask.binding_owner is lead_registry
        assert child_ask.binding_owner is child_a_registry
        lead_path = Path(store.agent_children()[lead_id]["child_session_path"])
        lead_store = ConversationStore(lead_path.parent, session_id=lead_path.name)
        stack.callback(lead_store.close)
        assert (
            await asyncio.to_thread(lead_store.pending_prompt_queue.terminal_transition)
            is None
        )


@pytest.mark.asyncio
async def test_nested_explicit_finisher_does_not_see_lead_sibling_as_owned_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with AsyncExitStack() as stack:
        loop, _store, backend = await _run_nested_loop_bound_case(
            tmp_path, monkeypatch, stack, child_a_profile="nested-finisher"
        )

        assert {"finish", "agent_handoff"} <= backend.child_a_schemas
        await await_or_fail(
            backend.child_a_finished.wait(), what="nested child a finish"
        )
        await await_or_fail(
            backend.child_b_started.wait(), what="nested child b start"
        )
        assert backend.child_a_id is not None
        assert backend.child_a_path is not None
        lead_id = next(
            instance_id
            for instance_id, description in loop._background_owner._descriptions.items()
            if description == "lead"
        )
        child_b_id = next(
            instance_id
            for instance_id, description in loop._background_owner._descriptions.items()
            if description == "child b"
        )
        child_a_store = ConversationStore(
            backend.child_a_path.parent, session_id=backend.child_a_path.name
        )
        stack.callback(child_a_store.close)
        finish_result = next(
            message.tool_result
            for message in branch_messages(child_a_store)
            if message.tool_result is not None
            and message.tool_result.tool_call_id == "finish-a"
        )
        assert (
            finish_result.content == "finish accepted; no more work or prose is needed"
        )
        assert loop._background_owner._parent_ids[child_b_id] == lead_id


@pytest.mark.asyncio
async def test_nested_and_parallel_children_do_not_share_a_terminating_budget(
    tmp_path: Path,
) -> None:
    """Nested and sibling delegation completes without a tree turn budget."""
    grandchildren = [_agent_call("grandchild-1"), _agent_call("grandchild-2")]
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("child")]),
            ScriptedTurn(tool_calls=grandchildren),
            ScriptedTurn([TextContent("one")]),
            ScriptedTurn([TextContent("two")]),
            ScriptedTurn([TextContent("child complete")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None and not result.is_error
    assert result.content.startswith("child complete")
    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    child_results = [
        message.tool_result
        for message in branch_messages(child_store)
        if message.tool_result is not None
    ]
    assert len(child_results) == 2
    assert all(not item.is_error for item in child_results)


def test_legacy_tree_budget_fields_are_tolerated(tmp_path: Path) -> None:
    """Old lifecycle markers remain readable after the budget API is removed."""
    store = ConversationStore(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="parent:child",
        started_at="2026-09-08T00:00:00+00:00",
        depth=1,
        agent_type="general",
        description="legacy child",
    )
    import json

    marker = store.session_dir / "agent_lifecycle.json"
    value = json.loads(marker.read_text())
    value.update({"tree_budget": 25, "max_turns": 25, "turns_used": 7})
    marker.write_text(json.dumps(value))
    reopened = ConversationStore(store.root_dir, session_id=store.session_id)
    lifecycle = reopened.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["state"] == "running"
    assert lifecycle["turns_used"] == 7


@pytest.mark.asyncio
async def test_background_grandchild_keeps_its_own_notification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = ForegroundNestedBackgroundBackend(background_child=True)
    store = ConversationStore(tmp_path)
    root_woke = asyncio.Event()
    mirror_durable = asyncio.Event()
    produce = pending_delivery_module.StepDeliveryFlow.produce

    async def hold_root_mirror(flow, item, /):
        # The parent receipt is delivered before the root mirror, so the woken
        # child can start its turn first. Force that order on every run.
        mirror = (
            flow.store is store
            and getattr(item, "kind", None) == "child_completion"
            and item.data.get("display_only") is True
        )
        if mirror:
            await await_or_fail(
                backend.child_notification_started.wait(), what="child notification turn",
            )
        result = await produce(flow, item)
        if mirror:
            mirror_durable.set()
        return result

    monkeypatch.setattr(pending_delivery_module.StepDeliveryFlow, "produce", hold_root_mirror)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.set_background_wake_callback(root_woke.set)
    child_store: ConversationStore | None = None
    grandchild_store: ConversationStore | None = None

    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.grandchild_started.wait(), timeout=10)
        backend.release_grandchild.set()
        await asyncio.wait_for(backend.child_notification_started.wait(), timeout=10)
        await await_or_fail(mirror_durable.wait(), what="root display mirror")

        child_store = ConversationStore(store.session_dir / "agents", session_id="1")
        root_notifications = store.agent_notifications(pending_only=False)
        assert len(root_notifications) == 1
        assert root_notifications[0].data["display_only"] is True
        assert store.agent_notifications() == []
        assert not root_woke.is_set()
        nested_result = next(
            message.tool_result
            for message in branch_messages(child_store)
            if message.tool_result
        )
        assert nested_result.structured_content is not None
        assert nested_result.structured_content["status"] == "running"
        assert [
            entry.data["status"]
            for entry in child_store.agent_notifications(pending_only=False)
        ] == ["completed"]
        grandchild_store = ConversationStore(
            child_store.session_dir / "agents", session_id="1"
        )
        assert grandchild_store.agent_canceled() is None
        backend.release_child_notification.set()
    finally:
        backend.release_grandchild.set()
        backend.release_child_notification.set()
        try:
            await loop.close()
        finally:
            try:
                if grandchild_store is not None:
                    grandchild_store.close()
            finally:
                try:
                    if child_store is not None:
                        child_store.close()
                finally:
                    store.close()


@pytest.mark.asyncio
async def test_native_child_reuses_settled_notification_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = ForegroundNestedBackgroundBackend(background_child=True)
    backend.notification_tool = ToolCall("inspect-nested", "agent_status", {})
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    prepare_context = ContextAssembler.prepare_context
    receipts: list[Message] = []

    async def evict_after_notification(assembler, **kwargs):
        if (
            assembler.store.session_dir == store.session_dir / "agents" / "1"
            and backend.child_notification_started.is_set() and not receipts
        ):
            # Force real eviction instead of filling the token window. The regular
            # assembly immediately after this preparation must reuse the marker.
            context = await assembler.assemble_context(force=True)
            receipts.extend(m for m in context.messages if m.metadata.get("zeta.notification_bundle"))
        return await prepare_context(assembler, **kwargs)

    monkeypatch.setattr(ContextAssembler, "prepare_context", evict_after_notification)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(backend.grandchild_started.wait(), what="grandchild begins")
        backend.release_grandchild.set()
        await await_or_fail(backend.child_notification_started.wait(), what="child receives completion")
        backend.release_child_notification.set()
        await wait_background_owner(loop)
        (receipt,) = receipts
        assert receipt.metadata["zeta.notification_unresolved_count"] == 0
        with ConversationStore(store.session_dir / "agents", session_id="1", _read_only=True) as child:
            final = branch_messages(child)[-1]
            assert FAILED_TURN_ERROR not in final.metadata, final.metadata.get(FAILED_TURN_ERROR)
            assert final.content == [TextContent("child complete")]
    finally:
        backend.release_child_notification.set()
        backend.release_grandchild.set()
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_child_context_runtime_error_keeps_harness_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeBackend([ScriptedTurn(tool_calls=[_agent_call()])])
    prepare_context = ContextAssembler.prepare_context
    detail = "local context assembly failed"

    async def fail_child_context(assembler, **kwargs):
        if assembler.store.session_id == "1":
            raise RuntimeError(detail)
        return await prepare_context(assembler, **kwargs)

    monkeypatch.setattr(ContextAssembler, "prepare_context", fail_child_context)
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
        try:
            await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            with ConversationStore(store.session_dir / "agents", session_id="1", _read_only=True) as child:
                failure = branch_messages(child)[-1].metadata[FAILED_TURN_ERROR]
            assert failure == {"code": "harness_error", "message": detail}
            result = next(m.tool_result for m in branch_messages(store) if m.tool_result)
            assert result.is_error and detail in result.content
            assert "stream error" not in result.content
            assert len(backend.calls) == 1
            card = _rendered_text(render_error_card(
                StreamEvent(StreamEventType.ERROR, error=ErrorInfo.from_dict(failure)),
            ))
            assert "error · harness_error" in card and detail in card
            assert "provider failure" not in card and "retry: ctrl+y" not in card
        finally:
            await loop.close()


@pytest.mark.asyncio
@pytest.mark.platform
async def test_resumed_native_lead_readies_bundle_after_nested_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_notification_lanes import deliver
    from zeta.agent import resume_child
    from zeta.context_eviction.notification_lanes import is_notification_receipt
    from zeta.core.session_tree_budget import (
        BudgetLimits,
        BudgetSource,
        SessionTreeBudget,
    )

    usage = {"input_tokens": 1, "output_tokens": 1}

    class ActiveTreeBackend(OfflineBackend):
        provider, model = "codex", "gpt-5.6-sol"

        def __init__(self) -> None:
            self.descendant_running = asyncio.Event()
            self.lead_waiting = asyncio.Event()
            self.release = asyncio.Event()
            self.lead_spawned = False

        @owned_completion
        async def complete(self, messages, tool_schemas):
            prompt = next(m.content[0].text for m in reversed(messages) if m.role is MessageRole.USER)
            if prompt == "start":
                call = _background_agent_call("lead")
                call.arguments["prompt"] = "lead work"
            elif prompt == "lead work" and not self.lead_spawned:
                self.lead_spawned = True
                call = _background_agent_call("descendant")
                call.arguments["prompt"] = "descendant work"
            else:
                waiting = self.descendant_running if prompt == "descendant work" else self.lead_waiting
                waiting.set()
                await await_or_fail(self.release.wait(), what="release original child tree")
                return
            yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(
                MessageRole.ASSISTANT, [ToolUseContent(call)],
            ), data={"usage": usage})

    backend = ActiveTreeBackend()
    monkeypatch.setattr(agent_runner_module, "resolve_child_backend", lambda *a, **kw: (backend, None))
    sessions = tmp_path / "sessions"
    with ConversationStore(sessions, cwd=tmp_path) as store:
        owner = SessionTreeBudget(tmp_path, store.session_id, store.execution_lease.epoch)
        await owner.create(BudgetLimits(25, 1000, 25))
        loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty(), session_tree_budget=owner)
        try:
            await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            await await_or_fail(backend.descendant_running.wait(), what="grandchild runs before restart")
            await await_or_fail(backend.lead_waiting.wait(), what="lead resumes after spawning grandchild")
            (lead_id, lead_marker), = store.agent_children().items()
            lead_path = Path(lead_marker["child_session_path"])
            child = loop._background_owner.project_context_loops[lead_path.name]
            assert child.root_session_dir == loop.root_session_dir
            assert await child.prepare_session_tree_budget() is owner
            sid = store.session_id
        finally:
            try:
                await loop.close()
            finally:
                backend.release.set()

    # Simulate an unsettled charged attempt left by the old exclusive runtime.
    stale = await owner.admit_turn(BudgetSource(lead_id, "background"))
    await owner.admit_attempt(stale)
    before = await owner.snapshot()
    assert before.in_flight == 1

    # Create a genuine eviction marker from an earlier completed sibling's
    # receipt on the suspended lead's store, before acquiring the recovery lease.
    with ConversationStore(lead_path.parent, session_id=lead_path.name) as lead:
        (descendant_id,) = lead.agent_children()
        await deliver(lead, "agent_completion", f"{lead_id}:99")
        context = await ContextAssembler(lead, token_budget=24_000).assemble_context(force=True)
        (bundle,) = [m for m in context.messages if is_notification_receipt(m)]

    class ResumedBackend(OfflineBackend):
        provider, model = backend.provider, backend.model

        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append(list(messages))
            yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(
                MessageRole.ASSISTANT, [TextContent(self.reply)],
            ), data={"usage": usage})

    lead_backend = ResumedBackend("lead resumed")
    descendant_backend = ResumedBackend("descendant resumed")

    def resolve(parent, *args, **kwargs):
        return (lead_backend if parent.agent_instance_id is None else descendant_backend), None

    monkeypatch.setattr(resume_child, "resolve_child_backend", resolve)
    budget_before_restart = owner
    requests_before_restart = before.used.requests
    with ConversationStore(sessions, session_id=sid, cwd=tmp_path) as reopened:
        loop = AgentLoop(backend, reopened, skill_catalog=SkillCatalog.empty(), budget_home=tmp_path)
        tree = loop._background_owner
        reconcile = ChildRunTransitionOwner.reconcile_questions
        recovery_order: list[tuple[str, bool, bool]] = []

        async def observe_reconcile(owner):
            lead = tree._child_stores[lead_id]
            recovered = await loop.prepare_session_tree_budget()
            assert recovered is not None and recovered is not budget_before_restart
            if not recovery_order:
                after = await recovered.snapshot()
                assert after.in_flight == 0 and after.used.requests == requests_before_restart
            before = tree.pending_for_view(lead, False).recovery_ready
            await reconcile(owner)
            recovery_order.append((owner.run_id, before, tree.pending_for_view(lead, False).recovery_ready))

        # test-contract: observe the real reconciliation calls before their activation gates.
        monkeypatch.setattr(ChildRunTransitionOwner, "reconcile_questions", observe_reconcile)
        try:
            await await_or_fail(loop.activate(), what="recover the native child tree")
            await wait_background_owner(loop)
            assert recovery_order[:2] == [(descendant_id, False, False), (lead_id, False, False)]
            recovered = await loop.prepare_session_tree_budget()
            after = await recovered.snapshot()
            assert after.used.requests >= requests_before_restart + 2
            assert after.in_flight == 0
            assert descendant_backend.calls, "the descendant did not resume"
            with ConversationStore(lead_path.parent, session_id=lead_path.name, _read_only=True) as lead:
                final = branch_messages(lead)[-1]
                assert FAILED_TURN_ERROR not in final.metadata, final.metadata.get(FAILED_TURN_ERROR)
                assert final.content == [TextContent("lead resumed")]
            assert bundle in lead_backend.calls[0]
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_provider_runtime_error_after_output_keeps_provider_classification(tmp_path: Path) -> None:
    class RetryableFailure(RuntimeError):
        retryable = True

    class BrokenStream(OfflineBackend):
        calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="partial response")
            raise RetryableFailure("provider iterator failed")

    backend = BrokenStream()
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        try:
            events = await _collect(loop.run_turn(
                "start", origin=MessageOrigin.USER, allow_assistant_reset=False,
            ))
            (failure,) = [event.error for event in events if event.type is StreamEventType.ERROR]
            assert failure == ErrorInfo("backend_error", "provider iterator failed", provider_error=True)
            assert not any(event.type in {StreamEventType.RETRY, StreamEventType.ASSISTANT_RESET} for event in events)
            assert backend.calls == 1  # no redispatch after visible output without reset support
            final = branch_messages(store)[-1]
            assert final.content == [TextContent("partial response")]
            assert final.metadata[FAILED_TURN_ERROR] == failure.to_dict()
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_abort_propagates_through_two_nested_levels(tmp_path: Path) -> None:
    backend = NestedBlockingBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )

    await asyncio.wait_for(backend.grandchild_started.wait(), timeout=30)
    loop.abort()
    await asyncio.wait_for(task, timeout=30)

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    grandchild_store = ConversationStore(
        child_store.session_dir / "agents", session_id="1"
    )
    assert child_store.agent_canceled() == {
        "tool_call_id": "child",
        "content": "tool execution canceled",
    }
    assert grandchild_store.agent_canceled() == {
        "tool_call_id": "grandchild",
        "content": "tool execution canceled",
    }
    await loop.close()


@pytest.mark.asyncio
async def test_resume_cancels_nested_tree_markers(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    child_call = _agent_call("child")
    grandchild_call = _agent_call("grandchild")
    child.mark_agent_parent(child_call.id)
    grandchild.mark_agent_parent(grandchild_call.id)
    child.register_agent_child(
        grandchild_call,
        child_session_path=str(grandchild.session_dir),
        description="grandchild",
        child_instance_id="root:1:1",
    )
    root.register_agent_child(
        child_call,
        child_session_path=str(child.session_dir),
        description="child",
    )
    grandchild.close()
    child.close()
    root.close()

    resumed = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()

    assert not resumed.agent_children()
    assert ConversationStore(
        root.session_dir / "agents", session_id="1", _read_only=True
    ).agent_canceled() == {
        "tool_call_id": "child",
        "content": "tool execution canceled",
    }
    assert ConversationStore(
        child.session_dir / "agents", session_id="1", _read_only=True
    ).agent_canceled() == {
        "tool_call_id": "grandchild",
        "content": "tool execution canceled",
    }


@pytest.mark.asyncio
async def test_resume_cancels_gated_nested_tree_without_duplicate_notifications(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    child_call = _background_agent_call("child")
    grandchild_call = _background_agent_call("grandchild")
    child_call.arguments["description"] = "child"
    grandchild_call.arguments["description"] = "grandchild"
    child.mark_agent_parent(child_call.id)
    grandchild.mark_agent_parent(grandchild_call.id)
    _persist_background_receipt(child, grandchild_call, grandchild)
    child.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("finish gate")],
                metadata={"zeta_event": "agent_finish_gate"},
            ),
            MessageOrigin.HARNESS_NUDGE,
        )
    )
    child.register_agent_child(
        grandchild_call,
        child_session_path=str(grandchild.session_dir),
        description="grandchild",
        background=True,
        child_instance_id="root:1:1",
    )
    _persist_background_receipt(root, child_call, child)
    root.register_agent_child(
        child_call,
        child_session_path=str(child.session_dir),
        description="child",
        background=True,
        child_instance_id="root:1",
    )
    grandchild.close()
    child.close()
    root.close()

    resumed = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()

    assert resumed.agent_notifications()[0].data["status"] == "canceled"
    resumed_child = ConversationStore(resumed.session_dir / "agents", session_id="1")
    resumed_grandchild = ConversationStore(
        resumed_child.session_dir / "agents", session_id="1"
    )
    assert {
        entry.data["child_instance_id"]
        for entry in resumed_child.agent_notifications(pending_only=False)
    } == {"root:1:1"}
    assert {
        entry.data["child_instance_id"]
        for entry in resumed.agent_notifications(pending_only=False)
    } == {"root:1", "root:1:1"}
    assert not resumed.agent_children()
    assert not resumed_child.agent_children()
    assert resumed_grandchild.agent_canceled() == {
        "tool_call_id": "grandchild",
        "content": "tool execution canceled",
    }

    root_notification_count = len(resumed.agent_notifications(pending_only=False))
    child_notification_count = len(
        resumed_child.agent_notifications(pending_only=False)
    )
    resumed_grandchild.close()
    resumed_child.close()
    await loop.close()
    resumed.close()
    restarted = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), restarted, skill_catalog=SkillCatalog.empty())
    await loop.activate()
    restarted_child = ConversationStore(
        restarted.session_dir / "agents", session_id="1"
    )
    assert (
        len(restarted.agent_notifications(pending_only=False))
        == root_notification_count
    )
    assert (
        len(restarted_child.agent_notifications(pending_only=False))
        == child_notification_count
    )


@pytest.mark.asyncio
async def test_child_approval_uses_parent_policy(tmp_path: Path) -> None:
    child_call = ToolCall("child-bash", "bash", {"cmd": "echo no"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(tool_calls=[child_call]),
            ScriptedTurn([TextContent("approval handled")]),
        ]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=store)
    events = []
    async for event in AgentLoop(
        backend,
        store,
        approval_policy=policy,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    ).run_turn("start", origin=MessageOrigin.USER):
        events.append(event)
        if event.type is StreamEventType.TOOL_APPROVAL_START:
            assert [request.tool_call.id for request in (await asyncio.wait_for(policy.pending_requests(), 10))] == [
                child_call.id
            ]
            assert (await asyncio.wait_for(policy.pending_requests(), 10))[0].label == "task research: bash"
            assert all(
                message.tool_result is None
                or message.tool_result.tool_call_id != child_call.id
                for message in branch_messages(store)
            )
            policy.deny(child_call.id)

    assert any(event.type is StreamEventType.TOOL_APPROVAL_END for event in events)
    assert not (await asyncio.wait_for(policy.pending_requests(), 10))
    assert [message.role for message in branch_messages(store)] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL_RESULT,
    ]
    assert child_call.id not in {
        block.tool_call.id
        for message in branch_messages(store)
        for block in message.content
        if isinstance(block, ToolUseContent)
    }
    child_messages = branch_messages(ConversationStore(
        store.session_dir / "agents", session_id="1"
    ))
    denied = next(
        message.tool_result for message in child_messages if message.tool_result
    )
    assert denied.is_error
    assert denied.content == "tool execution denied"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("approve", "nested"),
        ("deny", "tool execution denied"),
        ("abort", "tool execution canceled"),
    ],
)
async def test_grandchild_approval_composes_with_parent_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    expected: str,
) -> None:
    grandchild_bash = ToolCall("grandchild-bash", "bash", {"cmd": "echo nested"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("child")]),
            ScriptedTurn(tool_calls=[_agent_call("grandchild")]),
            ScriptedTurn(tool_calls=[grandchild_bash]),
            ScriptedTurn([TextContent("grandchild finished")]),
            ScriptedTurn([TextContent("child finished")]),
        ]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=store)
    loop = AgentLoop(
        backend,
        store,
        approval_policy=policy,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    registered = watch_delegated_registrations(monkeypatch, policy)
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(registered.wait(), timeout=10)
    pending = (await asyncio.wait_for(policy.pending_requests(), 10))
    # test-contract: durability the grandchild approval is published before resolution.
    assert len(pending) == 1
    request = pending[0]
    assert request.child_instance_id == f"{store.session_id}:1:1"
    assert getattr(policy, action)(request.key)
    await asyncio.wait_for(task, timeout=5)

    grandchild_store = ConversationStore(
        store.session_dir / "agents" / "1" / "agents", session_id="1"
    )
    bash_result = next(
        message.tool_result
        for message in branch_messages(grandchild_store)
        if message.tool_result is not None
    )
    assert expected in bash_result.content
    grandchild_store.close()
    await loop.close()
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_depth", "abort_descendant", "expected_backend_calls"),
    [(1, True, 1), (1, False, 2), (0, True, 2)],
)
async def test_aborted_descendant_stops_after_cancelled_tool_result(
    tmp_path: Path,
    agent_depth: int,
    abort_descendant: bool,
    expected_backend_calls: int,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("cancelled", "cancelled", {})]),
            ScriptedTurn([TextContent("recovered")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result_ready = asyncio.Event()
    release_result = asyncio.Event()

    async def cancelled_tool(*_args, **_kwargs) -> ToolResult:
        if abort_descendant:
            registry.abort()
        result_ready.set()
        await await_or_fail(release_result.wait(), what="cancelled tool result release")
        return ToolResult(
            "cancelled", "tool execution canceled", True, is_canceled=True
        )

    registry.register(
        "cancelled",
        cancelled_tool,
        description="return a tool-local cancelled result",
        requires_approval=False,
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=2,
        agent_depth=agent_depth,
        skill_catalog=SkillCatalog.empty(),
    )
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await await_or_fail(result_ready.wait(), what="cancelled tool result ready")
        assert registry.abort_signal.aborted is abort_descendant
        release_result.set()
        await await_or_fail(task, what="cancelled tool turn")
        assert len(backend.calls) == expected_backend_calls
        if abort_descendant and agent_depth > 0:
            assert [message.role for message in branch_messages(store)] == [
                MessageRole.USER,
                MessageRole.ASSISTANT,
                MessageRole.TOOL_RESULT,
            ]
    finally:
        release_result.set()
        if not task.done():
            task.cancel()
        await await_or_fail(
            asyncio.gather(task, return_exceptions=True),
            what="cancelled tool task cleanup",
        )
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_result_metadata_survives_parent_replay(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    replayed = ConversationStore(tmp_path, session_id=store.session_id)
    result = next(
        message.tool_result for message in branch_messages(replayed) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["turns_used"] == 1
    assert result.structured_content["child_session_path"] == str(
        store.session_dir / "agents" / "1"
    )


@pytest.mark.asyncio
async def test_agent_normal_completion_reports_all_child_turns(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(
                [TextContent("first")],
                tool_calls=[ToolCall("child-read", "read", {"path": "missing"})],
            ),
            ScriptedTurn([TextContent("second")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["turns_used"] == 2


@pytest.mark.asyncio
async def test_typed_child_type_survives_completion_and_reopen(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type="explore")]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    child = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child.agent_type() == "explore"
    assert json.loads(child.state_path.read_text())["agent_parent"] == {
        "tool_call_id": "agent-1",
        "agent_type": "explore",
        "status": "finished",
    }
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["agent_type"] == "explore"


@pytest.mark.asyncio
async def test_empty_child_final_message_returns_error(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn(), ScriptedTurn()]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.is_error
    assert "empty final assistant message" in result.content


@pytest.mark.asyncio
async def test_child_answer_with_cancellation_prefix_is_success(
    tmp_path: Path,
) -> None:
    answer = "tool execution canceled, but this is the answer"
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn([TextContent(answer)]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None
    assert result.is_error is False
    assert result.content.startswith(answer)
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child.agent_canceled() is None


@pytest.mark.asyncio
async def test_failed_agent_receipt_stats_match_is_error(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn()])
    store = ConversationStore(tmp_path)

    events = await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None
    assert result.is_error is True
    assert "error=true" in result.content
    assert "canceled=false" in result.content
    rendered = render_event(
        next(
            event
            for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END
        )
    )
    assert rendered is not None
    assert "failed" in rendered.plain
    assert "error=" not in rendered.plain
    assert "canceled=" not in rendered.plain


@pytest.mark.asyncio
async def test_failed_background_receipt_matches_error_flag(
    tmp_path: Path,
) -> None:
    call = _background_agent_call()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        PerActorFakeBackend(
            parent_turns=[ScriptedTurn(tool_calls=[call]), ScriptedTurn()],
            child_turns={"inspect the task": [ScriptedTurn()]},
            parent_prompt="start",
            gated_child_call=0,
        ),
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    background_events: list[StreamEvent] = []
    loop.set_background_event_sink(background_events.append)

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await wait_background_owner(loop)
    notification = store.agent_notifications(pending_only=False)[0]
    terminal = next(
        event
        for event in background_events
        if event.type is StreamEventType.TOOL_EXECUTION_END
    )

    assert notification.data["status"] == "error"
    assert notification.data["text"].count("error=true") == 1
    assert notification.data["text"].count("canceled=false") == 1
    assert terminal.tool_result is not None
    assert terminal.tool_result.is_error is True
    assert terminal.tool_result.is_canceled is False
    rendered = render_event(terminal)
    assert rendered is not None
    assert "failed" in rendered.plain
    assert "error=" not in rendered.plain
    assert "canceled=" not in rendered.plain
    await loop.close()


@pytest.mark.asyncio
async def test_multibyte_agent_receipt_stays_within_response_limit(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn([TextContent("😀" * 1_800)]),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    persisted = next(message for message in branch_messages(store) if message.tool_result)
    result = persisted.tool_result
    assert result is not None
    assert (
        len(json.dumps(persisted.to_dict(), ensure_ascii=False).encode("utf-8"))
        <= 10_000
    )
    receipt_row = next(
        row for row in store.path.read_bytes().splitlines() if b'"tool_result"' in row
    )
    assert len(receipt_row) <= 10_000
    assert result.content.count("error=false") == 1
    assert result.content.count("canceled=false") == 1


@pytest.mark.asyncio
async def test_parent_abort_cancels_child(tmp_path: Path) -> None:
    child_started = asyncio.Event()

    class StartedBackend(FakeBackend):
        @owned_completion
        async def complete(
            self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
        ) -> AsyncIterator[StreamEvent]:
            async for event in super().complete(messages, tool_schemas, control=completion_control()):
                if (
                    len(self.calls) == 2
                    and event.type is StreamEventType.MESSAGE_UPDATE
                ):
                    child_started.set()
                yield event

    backend = StartedBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn([TextContent("slow")], delay=5),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(child_started.wait(), timeout=10)
    loop.abort()

    events = await await_or_fail(task, what="task")
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.content.startswith("tool execution canceled")
    assert "error=false" in result.content
    assert "canceled=true" in result.content
    assert result.structured_content == {
        "turns_used": 0,
        "child_session_path": str(store.session_dir / "agents" / "1"),
        "child_instance_id": f"{store.session_id}:1",
        "model": "offline",
    }
    rendered = render_event(
        next(
            event
            for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END
        )
    )
    assert rendered is not None
    assert "canceled" in rendered.plain
    assert "error=" not in rendered.plain
    assert "canceled=" not in rendered.plain
    child_state = (
        store.session_dir / "agents" / "1" / "session_state.json"
    ).read_text()
    assert '"agent_parent"' not in child_state
    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child_store.agent_canceled() == {
        "tool_call_id": "agent-1",
        "content": "tool execution canceled",
    }
    assert not store.agent_children()


@pytest.mark.asyncio
async def test_parent_abort_after_child_turn_reports_completed_turns(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(
                [TextContent("first")],
                tool_calls=[ToolCall("child-read", "read", {"path": "missing"})],
            ),
            ScriptedTurn([TextContent("slow")], delay=5),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        if (
            event.type is StreamEventType.TOOL_EXECUTION_UPDATE
            and event.delta is not None
            and "turn 2: thinking" in event.delta
        ):
            loop.abort()

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content == {
        "turns_used": 1,
        "child_session_path": str(store.session_dir / "agents" / "1"),
        "child_instance_id": f"{store.session_id}:1",
        "model": "offline",
    }


@pytest.mark.asyncio
async def test_typed_child_type_survives_cancellation_and_reopen(
    tmp_path: Path,
) -> None:
    child_started = asyncio.Event()

    class StartedBackend(FakeBackend):
        @owned_completion
        async def complete(
            self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
        ) -> AsyncIterator[StreamEvent]:
            async for event in FakeBackend.complete.__wrapped__(
                self, messages, tool_schemas
            ):
                if (
                    len(self.calls) == 2
                    and event.type is StreamEventType.MESSAGE_UPDATE
                ):
                    child_started.set()
                yield event

    backend = StartedBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call(agent_type="explore")]),
            ScriptedTurn([TextContent("slow")], delay=5),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(child_started.wait(), timeout=10)
    loop.abort()

    await await_or_fail(task, what="canceled typed child turn")

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["agent_type"] == "explore"
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child.agent_type() == "explore"


@pytest.mark.asyncio
async def test_parent_result_append_precedes_marker_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    def fail_cleanup(tool_call_id: str) -> None:
        del tool_call_id
        raise RuntimeError("crash after parent result")

    monkeypatch.setattr(store, "finish_agent_child", fail_cleanup)
    crashing_loop = AgentLoop(
        backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    with pytest.raises(RuntimeError, match="crash after parent result"):
        await _collect(crashing_loop.run_turn("start", origin=MessageOrigin.USER))

    assert store.agent_children()
    await crashing_loop.close()
    replayed = ConversationStore(tmp_path, session_id=store.session_id)
    await AgentLoop(
        FakeBackend([]), replayed, max_turns=1, skill_catalog=SkillCatalog.empty()
    ).activate()
    results = [
        message.tool_result for message in branch_messages(replayed) if message.tool_result
    ]
    assert len(results) == 1
    assert results[0].content.startswith("done")
    assert not replayed.agent_children()


@pytest.mark.parametrize("receipt_limit", [5_000, 50_000])
@pytest.mark.asyncio
async def test_resume_reuses_exact_foreground_terminal_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    receipt_limit: int,
) -> None:
    answer = "x" * 30_000 + "canonical-tail"
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent(answer)])]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(
        tmp_path,
        max_output_chars=receipt_limit,
        skill_catalog=SkillCatalog.empty(),
    )
    original_receipts: list[str] = []
    append_message = store.append_message

    def crash_before_parent_result(message: Message) -> None:
        if message.tool_result is not None:
            original_receipts.append(message.tool_result.content)
            raise RuntimeError("crash before parent result")
        append_message(message)

    monkeypatch.setattr(store, "append_message", crash_before_parent_result)
    crashing_loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    with pytest.raises(RuntimeError, match="crash before parent result"):
        await _collect(crashing_loop.run_turn("start", origin=MessageOrigin.USER))

    assert len(original_receipts) == 1
    await crashing_loop.close()
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    lifecycle = child.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["final_result"] == original_receipts[0]
    session_id = store.session_id
    child.close()
    store.close()

    replayed = ConversationStore(tmp_path, session_id=session_id)
    await AgentLoop(
        FakeBackend([]), replayed, max_turns=1, skill_catalog=SkillCatalog.empty()
    ).activate()
    recovered = [
        message.tool_result for message in branch_messages(replayed) if message.tool_result
    ]
    assert len(recovered) == 1
    assert recovered[0].content == original_receipts[0]


@pytest.mark.asyncio
async def test_child_setup_failure_closes_registry_cwd_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=[_agent_call()])]),
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    original_clone = registry.clone_for_session
    clone_fds: list[int] = []
    cwd_fds: list[int] = []
    retained: list[ToolRegistry] = []

    def capture_clone(*args: object, **kwargs: object) -> ToolRegistry:
        child = original_clone(*args, **kwargs)
        retained.append(child)
        cwd_fds.append(child._cwd_fd)
        clone_fds.append(len(os.listdir("/dev/fd")))
        return child

    monkeypatch.setattr(registry, "clone_for_session", capture_clone)
    original_init = agent_loop_module.AgentLoop.__init__

    def fail_child_init(self, *args: object, **kwargs: object) -> None:
        if self is not loop:
            raise RuntimeError("child setup failed")
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(agent_loop_module.AgentLoop, "__init__", fail_child_init)
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    assert clone_fds
    with pytest.raises(OSError):
        os.fstat(cwd_fds[0])
    await loop.close()


@pytest.mark.asyncio
async def test_child_setup_cancellation_closes_registry_cwd_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=[_agent_call()])]),
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    entered = threading.Event()
    release = threading.Event()
    original_prompt = _child_base_system_prompt

    def block_prompt(*args: object, **kwargs: object) -> str | Message:
        entered.set()
        release.wait(5)
        return original_prompt(*args, **kwargs)

    # test-contract: seam pause construction while it owns the cloned registry.
    monkeypatch.setattr(agent_runner_module._child_context, "_child_base_system_prompt", block_prompt)
    # test-contract: seam retain the child registry to inspect its closed cwd fd.
    original_clone = registry.clone_for_session
    clone_fds: list[int] = []
    cwd_fds: list[int] = []
    retained: list[ToolRegistry] = []

    def capture_clone(*args: object, **kwargs: object) -> ToolRegistry:
        child = original_clone(*args, **kwargs)
        retained.append(child)
        cwd_fds.append(child._cwd_fd)
        clone_fds.append(len(os.listdir("/dev/fd")))
        return child

    monkeypatch.setattr(registry, "clone_for_session", capture_clone)
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="child setup cancellation")
    assert clone_fds
    with pytest.raises(OSError):
        os.fstat(cwd_fds[0])
    await loop.close()


@pytest.mark.asyncio
async def test_setup_failure_persists_canonical_terminal_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn(tool_calls=[_agent_call()])])
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(
        tmp_path,
        max_output_chars=1_000,
        skill_catalog=SkillCatalog.empty(),
    )

    def fail_setup(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("child setup failed")

    monkeypatch.setattr(registry, "clone_for_session", fail_setup)
    original_agent_stats = agent_receipt_module.agent_stats

    def advance_render_clock(
        lifecycle: dict[str, object] | None,
        *,
        status: str | None = None,
        turns_used: int = 0,
    ) -> dict[str, object]:
        stats = original_agent_stats(
            lifecycle, status=status, turns_used=turns_used
        )
        stats["elapsed"] = 0.2
        return stats

    # Force the parent finalization render to observe a later clock reading.
    monkeypatch.setattr(agent_receipt_module, "agent_stats", advance_render_clock)
    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    lifecycle = child.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["final_result"] == result.content
    assert lifecycle["final_result_is_receipt"] is True
    assert result.content.endswith("error=true · canceled=false")


@pytest.mark.asyncio
async def test_newer_cancel_wins_over_persisted_setup_failure_receipt(
    tmp_path: Path,
) -> None:
    call = _agent_call("cancel-after-setup-failure")
    child = ConversationStore(tmp_path / "child", session_id="1")
    child.start_agent_lifecycle(
        model="offline", handle="parent:1",
        started_at="2026-09-30T00:00:00Z",
        depth=1,
        agent_type="agent",
        description="child",
    )
    child.finish_agent_lifecycle(
        "failed",
        final_result="stale setup failure receipt",
        turns_used=0,
    )
    child.update_agent_lifecycle_result(
        "stale setup failure receipt", canonical_receipt=True
    )
    cancel = ToolResult(
        call.id,
        "cancel wins",
        is_error=True,
        is_canceled=True,
        structured_content={"status": "failed"},
        lifecycle_projection={"state": "failed"},
    )

    class Owner:
        hooks = None
        agent_instance_id = None

        def __init__(self) -> None:
            self.store = SimpleNamespace(
                session_id="parent",
                finish_agent_child=lambda child_id: None,
            )
            self._background_owner = SimpleNamespace(
                release_unused_stores=lambda: None,
                mark_store_finished=lambda store: None,
            )
            self._agent_child_stores = {call.id: child}
            self._agent_child_turns = {call.id: 0}
            self._agent_child_types = {call.id: "agent"}

        def _existing_tool_result(self, tool_call_id: str) -> ToolResult:
            assert tool_call_id == call.id
            return cancel

        def _child_result_payload(
            self, tool_call_id: str, content: str, **kwargs: object
        ) -> dict[str, object]:
            del tool_call_id, kwargs
            return {
                "content": [{"type": "text", "text": content, "truncated": False}],
                "isError": True,
                "isCanceled": True,
                "structuredContent": {"status": "failed"},
            }

        def _canceled_agent_result(
            self, tool_call_id: str, **kwargs: object
        ) -> ToolResult:
            del kwargs
            return ToolResult(
                tool_call_id,
                "cancel wins",
                is_error=True,
                is_canceled=True,
            )

    try:
        result = agent_receipt_module.finalize_agent_results(Owner(), [call], [None])[0]
        assert result.content == "cancel wins"
        assert result.is_canceled is True
    finally:
        child.close()


def test_tool_result_retry_keeps_approval_origin(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = ToolCall("call-1", "bash", {"command": "true"})
    result = ToolResult(call.id, "done")
    origins = {call.id: "user"}
    append_message = store.append_message
    attempts = 0

    def fail_first_append(message: Message):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("injected append failure")
        return append_message(message)

    registry = SimpleNamespace(
        peek_approval_origin=origins.get,
        take_approval_origin=lambda call_id: origins.pop(call_id, None),
        stamp_timing=lambda call_id, result: result,
        drop_timing=lambda call_id: None,
    )
    owner = SimpleNamespace(
        store=store,
        hooks=None,
        tool_registry=registry,
        _agent_child_stores={},
        _agent_child_turns={},
        _agent_child_types={},
        _background_owner=SimpleNamespace(release_unused_stores=lambda: None),
        agent_instance_id=None,
        _existing_tool_result=lambda call_id: None,
    )
    store.append_message = fail_first_append

    try:
        with pytest.raises(OSError, match="injected append failure"):
            agent_receipt_module.finalize_agent_results(owner, [call], [result])
        agent_receipt_module.finalize_agent_results(owner, [call], [result])

        committed = next(
            message
            for message in branch_messages(store)
            if message.tool_result is not None
            and message.tool_result.tool_call_id == call.id
        )
        assert committed.metadata["zeta.approval_origin"] == "user"
        assert origins == {}
    finally:
        store.close()


@pytest.mark.asyncio
async def test_resume_resolves_dead_child_marker(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = _agent_call()
    child = ConversationStore(
        store.session_dir / "agents", session_id="1", cwd=store.cwd
    )
    child.mark_agent_parent(call.id)
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="task research",
        turns_used=2,
    )
    child.close()

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    await loop.activate()

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.content.startswith("tool execution canceled")
    assert result.structured_content == {
        "turns_used": 2,
        "child_session_path": str(child.session_dir),
        "child_instance_id": "parent:1",
    }
    assert not store.agent_children()
    assert '"agent_parent"' not in (child.state_path).read_text()


@pytest.mark.asyncio
async def test_resume_preserves_typed_child_receipt(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = _agent_call(agent_type="explore")
    child = ConversationStore(
        store.session_dir / "agents", session_id="1", cwd=store.cwd
    )
    child.mark_agent_parent(call.id, agent_type="explore")
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="task research",
        agent_type="explore",
        turns_used=2,
    )
    child.close()

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    await loop.activate()

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["agent_type"] == "explore"
    reopened_child = ConversationStore(store.session_dir / "agents", session_id="1")
    assert reopened_child.agent_type() == "explore"


def _model_agent_call(
    model: str = "gpt-5.4",
    call_id: str = "agent-model-1",
    **extra: object,
) -> ToolCall:
    arguments: dict[str, object] = {
        "prompt": "inspect the task",
        "description": "cross provider research",
        "model": model,
    }
    arguments.update(extra)
    return ToolCall(call_id, "agent", arguments)


class _ValidTokens:
    def is_valid(self, *, skew: float = 60) -> bool:
        del skew
        return True


class _FakeCredentials:
    """Stand in for an OAuth store without touching the real credential files."""

    def __init__(self, tokens: object | None) -> None:
        self._tokens = tokens

    def read(self) -> object | None:
        return self._tokens

    def bootstrap(self) -> object | None:
        return None


def _stub_backend_factory(
    monkeypatch: pytest.MonkeyPatch,
    child_backend: OfflineBackend,
    *,
    tokens: object | None = None,
) -> list[tuple[str, str | None]]:
    """Record what the runner asks the factory for, and hand back child_backend."""

    requested: list[tuple[str, str | None]] = []

    def build(provider: str, model: str | None, **kwargs: object):
        del kwargs
        requested.append((provider, model))
        if model is not None:
            child_backend.model = model
        return child_backend, child_backend.model

    monkeypatch.setattr("zeta.agent.child_context.build_backend", build)
    monkeypatch.setattr(
        "zeta.agent.child_context.credential_store",
        lambda provider, **kwargs: _FakeCredentials(
            _ValidTokens() if tokens is None else tokens
        ),
    )
    return requested


def test_provider_for_model_maps_each_catalog_entry() -> None:
    from zeta.models.catalog import PROVIDER_MODELS, provider_for_model

    for provider, models in PROVIDER_MODELS.items():
        for model in models:
            assert provider_for_model(model) == provider
    for model, provider in {
        "gpt-oss:20b": "ollama",
        "claude-future": "claude",
        "gpt-future": "codex",
        "o2-preview": "codex",
    }.items():
        assert provider_for_model(model) == provider


def test_provider_for_model_rejects_an_unknown_name() -> None:
    from zeta.models.catalog import provider_for_model

    with pytest.raises(ValueError) as excinfo:
        provider_for_model("not-a-model")
    message = str(excinfo.value)
    assert "not-a-model" in message
    assert "claude-opus-5" in message


@pytest.mark.asyncio
async def test_persisted_assistant_turn_records_backend_model(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    backend.model = "gpt-5.6-sol"
    store = ConversationStore(tmp_path)

    loop = AgentLoop(
        backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

        assistant = next(
            message
            for message in branch_messages(store)
            if message.role is MessageRole.ASSISTANT
        )
        assert assistant.metadata["model"] == "gpt-5.6-sol"
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_without_a_model_still_inherits_the_parent_backend(
    tmp_path: Path,
) -> None:
    """The pre-existing spawn path must keep using loop.backend."""

    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.content.startswith("done")
    # Parent and child both ran on the one backend, so it saw both turns.
    assert len(backend.calls) == 2


@pytest.mark.asyncio
async def test_agent_with_a_model_runs_the_child_on_that_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_backend = FakeBackend([ScriptedTurn([TextContent("codex done")])])
    requested = _stub_backend_factory(monkeypatch, child_backend)
    parent_backend = FakeBackend(
        [ScriptedTurn(tool_calls=[_model_agent_call(background=False)])]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            parent_backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert requested == [("codex", "gpt-5.4")]
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.content.startswith("codex done")
    # The child talked to the substitute, never to the parent's backend.
    assert len(child_backend.calls) == 1
    assert len(parent_backend.calls) == 1
    assert result.structured_content["model"] == "gpt-5.4"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expected_model"),
    [
        pytest.param("gpt-6.3-astra", "gpt-6.3-astra", id="unadvertised-prefix"),
        pytest.param("codex-auto-review", "codex-auto-review", id="static-catalog"),
        pytest.param("live-review", "live-review", id="live-catalog"),
        pytest.param(None, "gpt-5.4", id="profile-default"),
    ],
)
async def test_agent_model_override_with_custom_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    model: str | None, expected_model: str,
) -> None:
    from zeta.models import catalog

    # test-contract: seam isolate published live models from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})
    catalog.publish_listing(catalog.ModelListing("codex", frozenset({"live-review"})))
    preset = replace(GENERAL_PRESET, model="gpt-5.4", source="user")
    call = _agent_call()
    call.arguments["background"] = False
    if model is not None:
        call.arguments["model"] = model
    child_backend = FakeBackend([ScriptedTurn([TextContent("child done")])])
    requested = _stub_backend_factory(monkeypatch, child_backend)
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])])
    backend.model = "gpt-5.6-sol"
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog((preset,)),
            configured_model="gpt-5.6-luna",
        )
        try:
            await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            result = next(
                message.tool_result for message in branch_messages(store) if message.tool_result
            )
            assert not result.is_error, result.content
            assert result.content.startswith("child done")
            assert result.structured_content["model"] == expected_model
            assert requested == [("codex", expected_model)]
            schema = next(schema for schema in backend.calls[0][1] if schema["name"] == "agent")
            description = schema["description"]
            assert "Any provider model may be passed" in description
            # the configured, inherited, and profile models, then the parent provider's live listing
            assert "Suggested native models: gpt-5.6-luna, gpt-5.6-sol, gpt-5.4, live-review." in description
            if model is not None and model != "live-review":
                assert model not in description
        finally:
            await loop.close()


@pytest.mark.parametrize("model", [None, "", 7, "gemini-4-neon-high "])
def test_agent_model_policy_rejects_malformed_model(model):
    preset = replace(GENERAL_PRESET, harness="agy", source="user")
    policy = agent_model_policy(AgentCatalog((preset,)), inherited_model="gpt-5.4")
    assert policy.admit({"model": model}).error == "model must be a nonempty bounded string"


@pytest.mark.parametrize("models", [{"preset": "gemini-4-neon-high"}, {"inherited": "gemini-4-neon-high"}])
def test_native_agent_model_policy_does_not_default_to_neon(models):
    preset = replace(GENERAL_PRESET, model=models.get("preset"), source="user")
    policy = agent_model_policy(AgentCatalog((preset,)), inherited_model=models.get("inherited", "gpt-5.4"))
    assert policy.admit({}).error == "no allowed native default model; pass an explicit model"


@pytest.mark.asyncio
async def test_canonical_openai_child_model_uses_selected_account(tmp_path, monkeypatch):
    import httpx

    from zeta.accounts import AccountId, AccountStore, SessionAccountContext
    from zeta.accounts.static import StaticCredentials
    from zeta.agent import child_context
    from zeta.core.session import SessionManager
    from zeta.models import catalog

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    (home / "settings.toml").write_text('''[openai.endpoints.openrouter]
base_url = "http://127.0.0.1:1/v1"
auth = "key"
account = "fallback"
''')
    model = "openai:openrouter/vendor/model"
    catalog_only = "openai:openrouter/vendor/catalog-only"
    # test-contract: seam isolate the process-global catalog snapshot for this route
    monkeypatch.setattr(catalog, "_OPENAI_METADATA", {catalog_only: catalog.OpenAIModelMetadata()})
    account = AccountId("openai", "selected")
    store = AccountStore(home)
    def seed():
        StaticCredentials(store, AccountId("openai", "fallback")).save("fake-fallback-key")
        StaticCredentials(store, account).save("fake-selected-key")

    await asyncio.wait_for(asyncio.to_thread(seed), hang_guard(10))
    requests = []

    def complete(request):
        requests.append((str(request.url), request.headers["authorization"], json.loads(request.content)["model"]))
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"index":0,"delta":{"content":"child done"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    original_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(
        **{**kwargs, "transport": httpx.MockTransport(complete)},
    ))
    original_factory = child_context.build_backend
    routes = []

    def build(provider, model, **kwargs):
        routes.append((provider, model, kwargs.get("account")))
        return original_factory(provider, model, **kwargs)

    monkeypatch.setattr(child_context, "build_backend", build)
    parent_model = "claude-sonnet-4-6"
    def open_parent():
        manager = SessionManager(home)
        opened = manager.create(provider="claude", model=parent_model, cwd=tmp_path)
        try:
            manager.record_account_selection(opened.metadata, account, boundary=0, pin_key="openai:openrouter")
            return opened, SessionAccountContext.load(home, manager, opened.metadata)
        except BaseException:
            opened.store.close()
            raise

    opened, context = await asyncio.wait_for(asyncio.to_thread(open_parent), hang_guard(10))
    with opened.store:
        call = _agent_call()
        call.arguments.update(model=model, background=False)
        parent = FakeBackend([ScriptedTurn(tool_calls=[call])])
        parent.model = parent_model
        preset = replace(GENERAL_PRESET, model=model, source="user")
        loop = AgentLoop(parent, opened.store, max_turns=1, skill_catalog=SkillCatalog.empty(),
                         agent_catalog=AgentCatalog((preset,)))
        loop.account_context = context
        try:
            await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            result = next(message.tool_result for message in branch_messages(opened.store) if message.tool_result)
            assert result.content.startswith("child done"), result.content
            assert routes == [("openai", model, account)]
            assert requests == [("http://127.0.0.1:1/v1/chat/completions", "Bearer fake-selected-key", "vendor/model")]
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_child_usage_is_counted_separately_from_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_backend = FakeBackend(
        [
            ScriptedTurn(
                [TextContent("done")], usage={"input_tokens": 20, "output_tokens": 2}
            )
        ]
    )
    _stub_backend_factory(monkeypatch, child_backend)
    parent_backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[_model_agent_call(background=False)],
                usage={"input_tokens": 5, "output_tokens": 1},
            )
        ]
    )
    loop = AgentLoop(
        parent_backend,
        ConversationStore(tmp_path),
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert loop.context_assembler.descendant_usage == {
        "input_tokens": 20,
        "output_tokens": 2,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": len(child_backend.request_bytes[0]),
    }
    assert loop.context_assembler.descendant_usage_by_model == {
        "gpt-5.4": loop.context_assembler.descendant_usage
    }
    assert loop.context_assembler.uncached_input_tokens_this_session == 5


def test_nested_child_usage_propagates_to_root_once(tmp_path: Path) -> None:
    root = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "root"),
        skill_catalog=SkillCatalog.empty(),
    )
    child = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "child"),
        skill_catalog=SkillCatalog.empty(),
        usage_sink=root.context_assembler.record_descendant_usage,
    )
    grandchild = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "grandchild"),
        skill_catalog=SkillCatalog.empty(),
        usage_sink=child.context_assembler.record_descendant_usage,
    )

    grandchild.context_assembler.record_usage(
        {
            "input_tokens": 10,
            "output_tokens": 2,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 5,
            "_zeta_model": "gpt-5.6-sol",
        }
    )

    assert (
        root.context_assembler.descendant_usage
        == child.context_assembler.descendant_usage
        == {
            "input_tokens": 10,
            "output_tokens": 2,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 5,
        }
    )
    assert root.context_assembler.descendant_usage_by_model == {
        "gpt-5.6-sol": root.context_assembler.descendant_usage
    }
    root.context_assembler.record_descendant_usage({"input_tokens": 1})
    assert (
        root.context_assembler.descendant_usage_by_model["unknown"]["input_tokens"] == 1
    )


@pytest.mark.asyncio
async def test_agent_model_implies_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_backend = FakeBackend(
        [
            ScriptedTurn(
                [TextContent("codex done")],
                usage={"input_tokens": 8, "output_tokens": 2},
            )
        ]
    )
    _stub_backend_factory(monkeypatch, child_backend)
    parent_backend = FakeBackend([ScriptedTurn(tool_calls=[_model_agent_call()])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        parent_backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["status"] == "running"
    await wait_background_owner(loop)
    assert loop.context_assembler.descendant_usage["input_tokens"] == 8
    assert loop.context_assembler.descendant_usage["output_tokens"] == 2
    await loop.close()


def test_resolve_child_backend_guards_bad_models(tmp_path: Path) -> None:
    """Second line of defence, for any caller that skips schema validation."""

    from zeta.agent.runner import resolve_child_backend

    parent_backend = FakeBackend([])
    loop = AgentLoop(
        parent_backend, ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()
    )

    # The admitted inherited model keeps the parent's backend.
    assert resolve_child_backend(loop, parent_backend.model) == (parent_backend, None)

    backend, error = resolve_child_backend(loop, "not-a-model")
    assert backend is None
    assert error is not None and "unknown model" in error



@pytest.mark.asyncio
async def test_child_start_refuses_busy_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = []
    builds = []

    class LockedCredentials(_FakeCredentials):
        def read(self) -> object | None:
            attempts.append("read")
            raise AccountCredentialLockTimeoutError(AccountId("codex", "private-name"))

    child = FakeBackend([ScriptedTurn([TextContent("done")])])
    call = _agent_call()
    call.arguments.update(model="gpt-5.6-luna", background=False)
    parent = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("complete")])]
    )
    store = ConversationStore(tmp_path / "parent")
    loop = AgentLoop(parent, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    monkeypatch.setattr(
        "zeta.agent.child_context.credential_store",
        lambda provider, **kwargs: LockedCredentials(None),
    )

    def build(provider, model, **kwargs):
        builds.append(provider)
        return child, model

    monkeypatch.setattr("zeta.agent.child_context.build_backend", build)
    try:
        events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        completed = next(
            event for event in events
            if event.tool_result is not None and event.tool_result.tool_call_id == call.id
        )
        assert not builds, "a contended account reached backend construction"
        assert attempts == ["read"]
        assert child.calls == []
        assert not store.agent_children()
        assert not (store.session_dir / "agents").exists()
        result = completed.tool_result
        assert result.is_error
        assert "credentials are busy; retry starting the child" in result.content
        assert "private-name" not in result.content
        assert "zeta login" not in result.content
        output = StringIO()
        Console(file=output, width=120).print(agent_card_module.render_agent_receipt(completed))
        assert "retry starting the child" in output.getvalue()
    finally:
        await loop.close()
        store.close()


def test_resolve_child_backend_accepts_bootstrapped_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent.runner import resolve_child_backend

    parent = FakeBackend([])
    child = FakeBackend([])
    loop = AgentLoop(
        parent, ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()
    )

    class BootstrapCredentials(_FakeCredentials):
        def bootstrap(self) -> object:
            return _ValidTokens()

    monkeypatch.setattr(
        "zeta.agent.child_context.credential_store",
        lambda provider: BootstrapCredentials(None),
    )
    monkeypatch.setattr(
        "zeta.agent.child_context.build_backend",
        lambda provider, model, *, token_budget=None: (child, model),
    )
    assert resolve_child_backend(loop, "gpt-5.6-luna") == (child, None)


@pytest.mark.asyncio
async def test_agent_reports_a_missing_provider_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_backend = FakeBackend([ScriptedTurn([TextContent("unreachable")])])
    _stub_backend_factory(monkeypatch, child_backend, tokens=None)
    monkeypatch.setattr(
        "zeta.agent.child_context.credential_store",
        lambda provider, **kwargs: _FakeCredentials(None),
    )
    backend = FakeBackend([ScriptedTurn(tool_calls=[_model_agent_call()])])
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.is_error
    assert "not logged in to codex" in result.content
    assert "zeta login --provider codex" in result.content
    assert not child_backend.calls


def test_agent_loop_turn_cap_allows_long_runs(tmp_path: Path) -> None:
    """50 turns was too few for real work; the default has to clear it."""

    import inspect

    default = inspect.signature(AgentLoop.__init__).parameters["max_turns"].default
    assert default == 150
    assert (
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ).max_turns
        == 150
    )


@pytest.mark.asyncio
async def test_background_start_text_names_handle_and_polling_tools(
    tmp_path: Path,
) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    handle = result.structured_content["child_instance_id"]
    assert type(handle) is str and handle
    assert result.structured_content["status"] == "running"
    assert f"handle={handle}" in result.content
    assert "agent_status" in result.content
    assert "agent_output" in result.content
    assert (
        "Completion is announced automatically: while you run, after your "
        "current tool call and before your next model call; while you are "
        "idle, at your next turn."
    ) in result.content
    assert "turn boundary" not in result.content
    agent_description = loop.tool_registry.definitions_by_name["agent"].description
    assert (
        "Background completion is announced automatically: while you run, "
        "after your current tool call and before your next model call; while "
        "you are idle, at your next turn. Do not poll."
    ) in agent_description
    assert "turn boundary" not in agent_description
    assert "poll with" not in result.content
    assert "task_output" not in result.content
    assert result.content.startswith("background agent started:")

    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


@pytest.mark.asyncio
async def test_delegated_turn_count_stays_accurate_without_a_denominator(
    tmp_path: Path,
) -> None:
    call = _agent_call()
    child_read = ToolCall("child-read", "read", {"path": "missing"})
    turns = 27
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call])]
        + [
            ScriptedTurn([TextContent(f"step-{turn}")], tool_calls=[child_read])
            for turn in range(1, turns + 1)
        ]
        + [ScriptedTurn([TextContent("child done")])]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child_store.agent_lifecycle()["turns_used"] == turns + 1
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None and not result.is_error
    assert result.content.startswith("child done")


class TerminalSendBackend(OfflineBackend):
    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()
        self.child_calls = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        if last_user == "start":
            blocks = [ToolUseContent(_run_agent_call("terminal-child"))]
        else:
            self.child_calls += 1
            self.child_started.set()
            await asyncio.wait_for(self.release_child.wait(), 10)
            if self.outcome == "failed":
                raise RuntimeError("provider failed")
            blocks = [TextContent("child complete")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class RunBackend(OfflineBackend):
    """Drive a long run whose first turn can be held open mid-flight."""

    def __init__(self) -> None:
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()
        self.child_prompts: list[str] = []

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        if last_user == "start":
            blocks = [ToolUseContent(_run_agent_call())]
        elif last_user == "work the big task":
            self.child_prompts.append(last_user)
            self.child_started.set()
            await await_or_fail(
                self.release_child.wait(), what="follow-up child release"
            )
            blocks = [TextContent("first pass done")]
        else:
            self.child_prompts.append(last_user)
            blocks = [TextContent("follow-up handled")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class FollowUpFinishBackend(OfflineBackend):
    def __init__(self) -> None:
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()
        self.child_prompts: list[str] = []
        self.finish_attempts = 0
        self.finish_refused_recovery = False
        self.last_finish_prompt = ""
        self.replied_after_finish = False
        self.finish_generated = asyncio.Event()
        self.finish_context_seen = asyncio.Event()
        self.release_finish = asyncio.Event()
        self.pause_before_finish = False

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        pause_before_blocks = False
        if last_user == "start":
            blocks = [ToolUseContent(_run_agent_call())]
        elif not self.child_prompts:
            self.child_prompts.append(last_user)
            self.child_started.set()
            await await_or_fail(
                self.release_child.wait(), what="finish child release"
            )
            blocks = [TextContent("first pass done")]
        elif (
            self.finish_attempts
            and last_user == self.last_finish_prompt
            and not self.replied_after_finish
        ):
            self.replied_after_finish = True
            blocks = [TextContent("continue")]
        else:
            self.child_prompts.append(last_user)
            self.finish_context_seen.set()
            pause_before_blocks = self.pause_before_finish
            self.finish_attempts += 1
            self.last_finish_prompt = last_user
            self.replied_after_finish = False
            self.finish_generated.set()
            blocks = [
                ToolUseContent(
                    ToolCall(
                        f"finish-{self.finish_attempts}",
                        "finish",
                        {"status": "done", "summary": "complete"},
                    )
                )
            ]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if pause_before_blocks:
            await await_or_fail(
                self.release_finish.wait(), what="finish response release"
            )
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class AskParentFinishBackend(OfflineBackend):
    def __init__(self) -> None:
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()
        self.question_published = asyncio.Event()
        self.release_question_finish = asyncio.Event()
        self.answer_seen = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        question_asked = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "ask-parent"
            for message in messages
        )
        finish_called = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "finish-answer"
            for message in messages
        )
        if finish_called:
            blocks = [TextContent("done")]
        elif last_user == "start":
            blocks = [ToolUseContent(_run_agent_call())]
        elif not question_asked:
            self.child_started.set()
            await await_or_fail(
                self.release_child.wait(), what="question child release"
            )
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "ask-parent",
                        "ask_parent",
                        {"question": "may i finish?"},
                    )
                )
            ]
        elif last_user.endswith(": approved"):
            self.answer_seen.set()
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "finish-answer",
                        "finish",
                        {"status": "done", "summary": "approved"},
                    )
                )
            ]
        else:
            self.question_published.set()
            await await_or_fail(
                self.release_question_finish.wait(),
                what="question finish release",
            )
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "finish-before-answer",
                        "finish",
                        {"status": "done", "summary": "waiting for answer"},
                    )
                )
            ]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class RetryBeforeProviderBackend(CompletionBackend):
    def __init__(self) -> None:
        self.retry_sent = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        yield StreamEvent(StreamEventType.RETRY, data={"text": "retrying"})
        self.retry_sent.set()
        await await_or_fail(self.release.wait(), what="retry release")


class CapturePromptBackend(CompletionBackend):
    def __init__(self) -> None:
        self.prompt_count = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        self.prompt_count = sum(
            message.role is MessageRole.USER
            and any(
                isinstance(block, TextContent)
                and block.text in {"retry follow-up", "legacy follow-up"}
                for block in message.content
            )
            for message in messages
        )
        reply = Message(MessageRole.ASSISTANT, [TextContent("done")])
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_END, message=reply)


class WorkerBackend(RunBackend):
    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        if last_user != "start":
            async for event in super().complete(messages, tool_schemas, control=completion_control()):
                yield event
            return
        call = ToolCall(
            "worker-1",
            "agent",
            {
                "prompt": "work the big task",
                "description": "worker",
                "preset": "worker",
                "background": True,
            },
        )
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=ToolUseContent(call))
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        )


def _run_agent_call(call_id: str = "run-1") -> ToolCall:
    return ToolCall(
        call_id,
        "agent",
        {
            "prompt": "work the big task",
            "description": "long horizon run",
            "agent_type": "run",
        },
    )


def _register_live_delivery(
    owner: BackgroundAgentOwner,
    parent: ConversationStore,
    handle: str,
    child: ConversationStore,
) -> None:
    owner.conversation_channel.register_delivery_flow(
        handle, pending_delivery_module.StepDeliveryFlow(child)
    )
    watcher = asyncio.current_task()
    assert watcher is not None
    owner.register(handle, lambda: None, watcher, parent_store=parent)


class _RunCommands(AgentRunCommandMixin):
    """Minimal host for the mixin: it only needs loop.store."""

    def __init__(self, loop: AgentLoop) -> None:
        self.loop = loop
        self._prompt_history = SessionPromptHistory()
        self._agent_navigation = SimpleNamespace(
            current_path=loop.store.session_dir,
            transcript_control=SimpleNamespace(prompt_history=self._prompt_history),
        )


def test_run_preset_is_registered_without_a_turn_cap(tmp_path: Path) -> None:
    from zeta.agent.presets import AGENT_PRESETS, RUN_PRESET

    assert not hasattr(RUN_PRESET, "turn_cap")
    assert RUN_PRESET.tool_names is None
    assert AGENT_PRESETS["run"] is RUN_PRESET

    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )
    agent_schema = next(
        schema for schema in registry.schemas if schema["name"] == "agent"
    )
    assert "run" in agent_schema["parameters"]["properties"]["agent_type"]["enum"]


@pytest.mark.asyncio
async def test_a_run_does_not_draw_on_the_shared_sibling_budget(
    tmp_path: Path,
) -> None:
    """A run and a restricted sibling complete independently without a tree budget."""

    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("explore-1", agent_type="explore")]),
            ScriptedTurn([TextContent("explore done")]),
            ScriptedTurn(tool_calls=[_run_agent_call()]),
            ScriptedTurn([TextContent("run done")]),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await _collect(loop.run_turn("now start the run", origin=MessageOrigin.USER))
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


@pytest.mark.asyncio
async def test_a_run_goes_to_the_background_without_being_asked(
    tmp_path: Path,
) -> None:
    backend = RunBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result.structured_content is not None
    assert result.structured_content["status"] == "running"
    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


def test_pending_prompt_queue_round_trips(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="run")
    first = store.append_pending_prompt("also update the docs")
    store.append_pending_prompt("and run the linter")
    assert [entry.data["text"] for entry in store.pending_prompts()] == [
        "also update the docs",
        "and run the linter",
    ]

    store.acknowledge_pending_prompt(first.id)
    assert [entry.data["text"] for entry in store.pending_prompts()] == [
        "and run the linter"
    ]
    # Acknowledging twice is a no-op rather than an integrity error.
    store.acknowledge_pending_prompt(first.id)

    # A separate handle sees the queue, and the queue survives a reload.
    assert [
        entry.data["text"]
        for entry in ConversationStore(tmp_path, session_id="run").pending_prompts()
    ] == ["and run the linter"]

    with pytest.raises(ValueError):
        store.append_pending_prompt("   ")
    with pytest.raises(ValueError):
        store.acknowledge_pending_prompt("nonexistent")


def test_closed_pending_queue_allows_only_new_episode_before_terminal(
    tmp_path: Path,
) -> None:
    """A live run can start a new episode; a terminal run cannot."""

    store = ConversationStore(tmp_path, session_id="run")

    # With prompts pending the queue stays open and callers still see them.
    store.append_pending_prompt("keep working")
    pending = store.close_pending_queue_if_empty()
    assert [entry.data["text"] for entry in pending] == ["keep working"]
    store.acknowledge_pending_prompt(pending[0].id)

    # Second call finds nothing pending and closes the door.
    assert store.close_pending_queue_if_empty() == []
    with pytest.raises(PendingPromptsClosedError):
        store.append_pending_prompt("too late")
    # A separate handle sees the closed door too, not just this instance.
    other = ConversationStore(tmp_path, session_id="run")
    with pytest.raises(PendingPromptsClosedError):
        other.append_pending_prompt("also too late")

    follow_up = other.pending_prompt_queue.append(
        "new episode", starts_new_episode=True
    )
    other.acknowledge_pending_prompt(follow_up.id)
    assert other.pending_prompt_queue.accept_explicit_finish(
        {"status": "done", "summary": "done"}
    ) is None
    with pytest.raises(PendingPromptsClosedError):
        other.pending_prompt_queue.append("after finish", starts_new_episode=True)


@pytest.mark.asyncio
async def test_pending_store_lock_rejects_event_loop_thread(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="run")
    prompt = await asyncio.to_thread(store.append_pending_prompt, "queued")
    report = {"status": "done", "summary": "done"}
    operations = (
        lambda: store.pending_prompt_queue.append("another"),
        store.pending_prompt_queue.pending,
        lambda: store.pending_prompt_queue.acknowledge(prompt.id),
        store.pending_prompt_queue.close_if_empty,
        store.pending_prompt_queue.close,
        lambda: store.pending_prompt_queue.accept_explicit_finish(report),
        lambda: store.pending_prompt_queue.cancel_explicit_child("unspecified"),
        store.pending_prompt_queue.explicit_finish_report,
        store.pending_prompt_queue.idle_nudge_eligible,
        store.pending_prompt_queue.terminal_transition,
    )

    for operation in operations:
        with pytest.raises(PendingPromptLoopThreadLockError):
            operation()


class EarlyCloseThenAnswerBackend(CompletionBackend):
    def __init__(self, first_error: BaseException | None = None) -> None:
        self.calls: list[list[Message]] = []
        self.first_error = first_error

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(list(messages))
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="discard me")
        if len(self.calls) == 1:
            if self.first_error is not None:
                raise self.first_error
            return
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


def _task_exit_input(task_id: str) -> pending_delivery_module.NotificationInput:
    return pending_delivery_module.NotificationInput(
        "task_exit",
        {
            "task_id": task_id,
            "headline": f"command {task_id}",
            "exit_code": 0,
            "output_tail": "done",
            "background_owner": "run_background",
            "background_phase": "natural_exit",
        },
        dedupe_key=task_id,
    )


_GC = "run:1"
_GC_PATH = "/tmp/run-gc"
_GC_QUESTION_ID = "gc-question"
# A large grandchild report plus a large own report, with a small receipt budget,
# proves the fold ordering keeps the child's own report under tail truncation.
_OWN_CHILD_REPORT = "OWN-CHILD-REPORT " + "c" * 2000
_GC_COMPLETION_TEXT = "G" * 9500
_TERMINAL_MAX_RECEIPT_BYTES = 10_000


async def _stage_terminal_edge(
    flow: "pending_delivery_module.StepDeliveryFlow",
    store: "ConversationStore",
    kind: str,
) -> None:
    """Stage one pending input of ``kind`` on a child flow through the real store."""

    if kind == "task_exit":
        await flow.produce(_task_exit_input("late-edge"))
    elif kind == "child_idle":
        await flow.produce(
            pending_delivery_module.NotificationInput(
                "child_idle",
                {
                    "child_instance_id": _GC,
                    "child_session_path": _GC_PATH,
                    "description": "grandchild",
                    "status": "child_idle",
                    "text": "grandchild idle",
                },
                dedupe_key=_GC,
            )
        )
    elif kind == "child_hold":
        await flow.produce(
            pending_delivery_module.NotificationInput(
                "child_hold",
                {
                    "child_instance_id": _GC,
                    "child_session_path": _GC_PATH,
                    "description": "grandchild",
                    "status": "held",
                    "reason": "rate_limit",
                    "until": "soon",
                    "provider": "test",
                    "text": "grandchild held",
                    "account": None,
                    "retry_after": 60,
                },
                dedupe_key=_GC,
            )
        )
    elif kind == "child_question":
        await flow.produce(
            pending_delivery_module.NotificationInput(
                "child_question",
                {
                    "child_instance_id": _GC,
                    "question_id": _GC_QUESTION_ID,
                    "description": "grandchild question",
                    "status": "pending",
                    "question": "wait?",
                    "text": "grandchild asks: wait?",
                },
                dedupe_key=_GC_QUESTION_ID,
            )
        )
    elif kind == "child_question_withdrawn":
        # Stage a question, then close it: that acks the question and appends a
        # model-visible child_question_withdrawn row (the round-3 infinite loop).
        await flow.produce(
            pending_delivery_module.NotificationInput(
                "child_question",
                {
                    "child_instance_id": _GC,
                    "question_id": _GC_QUESTION_ID,
                    "description": "grandchild question",
                    "status": "pending",
                    "question": "wait?",
                    "text": "grandchild asks: wait?",
                },
                dedupe_key=_GC_QUESTION_ID,
            )
        )
        store.close_child_questions(_GC, reason="finished", root=False)
    elif kind == "child_completion":
        await flow.produce(
            pending_delivery_module.NotificationInput(
                "child_completion",
                store._agent_notification_data(
                    _GC,
                    child_session_path=_GC_PATH,
                    description="grandchild",
                    status="completed",
                    text=_GC_COMPLETION_TEXT,
                ),
                dedupe_key=_GC,
            )
        )
    else:
        raise AssertionError(f"unknown terminal-edge kind {kind!r}")


# kind -> outcome after the finish gate concluded a terminal run.
#   kept:   left durable (finalize reroutes it); no model turn here.
#   folded: folded into this child's receipt (the effective parent reads it).
#   moot:   acked -- the output survives elsewhere, nothing reaches a model.
# Prompt delivery is covered by the two named post-cap tests, not this table.
_TERMINAL_EDGE_OUTCOME = {
    "task_exit": "moot",
    "child_question_withdrawn": "moot",
    "child_question": "kept",
    "child_idle": "kept",
    "child_hold": "kept",
    "child_completion": "folded",
}
# staged kind -> durable notification kind that must stay in the store when kept.
_KEPT_DURABLE_KIND = {
    "child_question": "child_question",
    "child_idle": "child_idle",
    "child_hold": "child_hold",
}


@pytest.mark.parametrize("kind", sorted(_TERMINAL_EDGE_OUTCOME))
@pytest.mark.asyncio
async def test_consume_run_after_finish_gate_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Every staged input kind has a defined, non-dropping outcome after terminal.

    The finish gate runs its own bounded loop to a terminal (handed off,
    completed, task safety expired) and sets ``terminal_admitted``. The request
    that terminal turn consumed is acked when the turn ends, so it leaves no
    prompt edge. ``settle_terminal`` then classifies every staged input in one
    atomic store command and never silently drops a model-visible one:

    * a grandchild question, idle or hold stays durable so finalize reroutes it
      to the effective parent (``kept``);
    * a grandchild completion report is folded into this child's receipt, which
      the effective parent reads, then acked (``folded``);
    * a task exit and a withdrawn-question notice are moot -- the task output
      survives in the archive, and the withdrawal cancels a question this run
      will never answer -- so they are acked and start no turn (``moot``).

    No model turn runs for any of them, the prompt queue is closed, and nothing
    is dropped. Prompt delivery after a terminal is covered by the two named
    post-cap tests. ``project_inbox`` never reaches a child; ``macro_completion``
    shares ``agent_completion``; the mutation-only kinds never enter the pending
    set. The import-time ``TERMINAL_DISPOSITION`` check covers the rest.
    """

    outcome = _TERMINAL_EDGE_OUTCOME[kind]
    child_store = ConversationStore(tmp_path, session_id="run")
    gate_state = FinishGateState()
    calls = 0

    async def fake_consume_child(child_loop, prompt, **kwargs):
        nonlocal calls
        calls += 1
        flow = await child_loop._ensure_step_delivery()
        if calls == 1:
            # The gate ran its own loop and admitted the terminal for this run.
            gate_state.terminal_admitted = True
            await _stage_terminal_edge(flow, child_store, kind)
        else:
            # A delivered turn (only expected on a bug): consume what was staged
            # and ack it as a real turn does, so the loop still terminates.
            prepared = await flow.prepare_request("terminal_fallback", [])
            if prepared.has_active_delivery:
                await flow.acknowledge_active()
        own_text = _OWN_CHILD_REPORT if kind == "child_completion" else "done"
        return {
            "content": [{"type": "text", "text": own_text}],
            "isError": False,
            "structuredContent": {"status": "completed"},
        }

    child_loop = AgentLoop(
        FakeBackend([]),
        child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        result = await await_or_fail(
            run_consumer_module.consume_run(
                fake_consume_child,
                child_loop,
                "initial",
                child_store=child_store,
                finish_gate_state=gate_state,
                max_receipt_bytes=_TERMINAL_MAX_RECEIPT_BYTES,
            ),
            what=f"consume_run terminal settle ({kind})",
        )
        assert result["isError"] is False
        # No staged notification ever starts a model turn after terminal.
        extra_turns = calls - 1
        assert extra_turns == 0
        flow = await child_loop._ensure_step_delivery()
        receipt_text = result["content"][0]["text"]
        active_kinds = [
            entry.data.get("kind") for entry in child_store.agent_notifications()
        ]
        assert child_store.pending_prompt_queue._queue_closed_unlocked()
        if outcome == "kept":
            # Left durable for finalize to reroute; not acked, not delivered.
            # The unfixed guard acked idle/hold (lost) and main delivered a turn.
            assert _KEPT_DURABLE_KIND[kind] in active_kinds
        elif outcome == "folded":
            # The report rides out in this child's receipt and the entry is acked.
            # The fold sits at the head, so the child's own report and the trailer
            # survive tail truncation; the round-3 guard cut the own report.
            assert flow.pending_ids() == ()
            assert "OWN-CHILD-REPORT" in receipt_text
            assert _GC_PATH in receipt_text
            from zeta.agent.receipt import build_agent_receipt

            stage_two = build_agent_receipt(
                "completed", receipt_text, None, max_bytes=_TERMINAL_MAX_RECEIPT_BYTES
            )
            stage_two_text = stage_two["content"][0]["text"]
            assert "OWN-CHILD-REPORT" in stage_two_text
            assert _GC_PATH in stage_two_text
        else:  # moot
            assert flow.pending_ids() == ()
    finally:
        await child_loop.close()
        child_store.close()


@pytest.mark.asyncio
async def test_terminal_reroute_moves_running_grandchild_idle_to_effective_parent(
    tmp_path: Path,
) -> None:
    """A dead child's idle for a still-running grandchild reaches the next parent.

    ``drain_terminal`` runs at finalize. On main it moves only questions,
    so a running grandchild's idle (kept durable by settle_terminal) would reach
    no model once its direct parent ends. The fix also moves idle and hold to the
    effective parent and acks them in the dead store.
    """

    root_store = ConversationStore(tmp_path / "root", session_id="root")
    child_store = ConversationStore(tmp_path / "child", session_id="child")
    owner = BackgroundAgentOwner(root_store)
    channel = owner.conversation_channel
    channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(root_store)
    )
    channel.register_delivery_flow(
        "child", pending_delivery_module.StepDeliveryFlow(child_store)
    )
    # The grandchild is still running under the (now dead) child. owns_running
    # keys on the cancellers map, not the watcher state, so a resolved future
    # stands in for the live watcher without an indefinite wait.
    gc_watcher: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    gc_watcher.set_result(None)
    owner.register(
        "gc",
        lambda: None,
        gc_watcher,  # type: ignore[arg-type]
        parent_store=child_store,
        parent_instance_id="child",
    )
    try:
        await channel.produce_to(
            "child",
            pending_delivery_module.NotificationInput(
                "child_idle",
                {
                    "child_instance_id": "gc",
                    "child_session_path": _GC_PATH,
                    "description": "grandchild",
                    "status": "child_idle",
                    "text": "grandchild idle",
                },
                dedupe_key="gc",
            ),
        )
        moved = await channel.drain_terminal(child_store)
        assert moved == 1
        # The idle is now a model-visible notification on the effective parent...
        root_idle = [
            entry
            for entry in root_store.agent_notifications()
            if entry.data.get("kind") == "child_idle"
            and entry.data.get("child_instance_id") == "gc"
        ]
        assert len(root_idle) == 1
        assert root_idle[0].data.get("display_only") is not True
        # ...and acked in the dead child store.
        assert not any(
            entry.data.get("kind") == "child_idle"
            for entry in child_store.agent_notifications()
        )
    finally:
        root_store.close()
        child_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "urgent"), [("completed", False), ("error", True)])
async def test_drain_terminal_reroutes_late_grandchild_completion_to_root(
    tmp_path: Path, status: str, urgent: bool,
) -> None:
    """A grandchild completion that lands after its parent settled reaches root.

    In window C the grandchild's completion commits into the dead child's store
    (its direct parent) with a display-only mirror on root. On main
    ``reroute_questions_from`` moves only questions/idle/hold, so the completion
    never reaches the effective parent and its marker for the grandchild never
    clears. ``drain_terminal`` finishes the marker and promotes the root mirror
    only when the outcome needs attention.
    """

    root_store = ConversationStore(tmp_path / "root", session_id="root")
    child_store = ConversationStore(tmp_path / "child", session_id="child")
    owner = BackgroundAgentOwner(root_store)
    channel = owner.conversation_channel
    channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(root_store)
    )
    channel.register_delivery_flow(
        "child", pending_delivery_module.StepDeliveryFlow(child_store)
    )
    # "child" is alive, so the grandchild's completion resolves to the child
    # store (its direct parent), not straight to root.
    channel.register_loop("child")
    gc_watcher: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    gc_watcher.set_result(None)
    owner.register(
        "gc",
        lambda: None,
        gc_watcher,  # type: ignore[arg-type]
        parent_store=child_store,
        parent_instance_id="child",
    )
    bind_notice_owner(owner, child_store, "gc")
    # finalize transferred the grandchild marker to the effective parent (root).
    root_store.register_agent_child(
        ToolCall("call-gc", "agent", {}),
        child_session_path=_GC_PATH,
        description="grandchild",
        background=True,
        child_instance_id="gc",
    )
    completion_kwargs = {
        "child_instance_id": "gc",
        "marker_key": "gc",
        "child_session_path": _GC_PATH,
        "description": "grandchild",
        "status": status,
        "text": "grandchild done",
        "stats": None,
        "killed_task_ids": None,
        "killed_task_count": None,
        "killed_task_ids_truncated": False,
    }
    try:
        await await_or_fail(
            channel.publish_completion(**completion_kwargs),
            what="window-C grandchild completion",
        )
        # The model-visible completion is in the dead child store; root has only
        # the display-only mirror.
        assert any(
            entry.data.get("kind") == "agent_completion"
            and entry.data.get("child_instance_id") == "gc"
            for entry in child_store.agent_notifications()
        )
        owner.adopt("gc", root_store, None)
        moved = await await_or_fail(
            channel.drain_terminal(child_store), what="drain_terminal"
        )
        assert moved == 1
        root_completions = [
            entry
            for entry in root_store.agent_notifications()
            if entry.data.get("kind") == "agent_completion"
            and entry.data.get("child_instance_id") == "gc"
        ]
        # Only the urgent mirror may become a model-visible completion.
        if urgent:
            assert len(root_completions) == 1
            assert root_completions[0].data.get("display_only") is not True
            assert root_completions[0].data["orphaned_from"] == "child"
        else:
            assert not root_completions
            receipt = root_store.sync_agent_completion_notification("gc")
            assert receipt is not None
            assert receipt.data["child_disposition"] == "board_only"
        # The dead store no longer holds the completion...
        assert not any(
            entry.data.get("kind") == "agent_completion"
            for entry in child_store.agent_notifications()
        )
        # ...and the effective parent's stale marker is cleared.
        assert "gc" not in root_store.agent_children()
    finally:
        root_store.close()
        child_store.close()


@pytest.mark.parametrize("kind", ORPHAN_NOTICE_KINDS)
@pytest.mark.asyncio
async def test_orphan_notices_route_to_nearest_live_ancestor(tmp_path: Path, kind: str) -> None:
    ancestor, ended, lead, worker, cousin = (
        "root:1", "root:1:2", "root:1:2:3", "root:1:2:3:4", "root:1:5",
    )
    with ExitStack() as stack:
        stores = {}
        for handle in (None, ancestor, ended, lead, worker, cousin):
            store = ConversationStore(tmp_path / (handle or "root"))
            stack.callback(store.close)
            stores[handle] = store
        owner = BackgroundAgentOwner(stores[None])
        channel = owner.conversation_channel
        for handle in (None, ancestor, ended, lead, cousin):
            channel.register_delivery_flow(
                handle, pending_delivery_module.StepDeliveryFlow(stores[handle])
            )
        watcher = asyncio.create_task(asyncio.sleep(0))
        await await_or_fail(watcher, what="fixture watcher")
        for handle, parent in ((ancestor, None), (ended, ancestor), (lead, ended),
                               (worker, lead), (cousin, ancestor)):
            owner.register(
                handle, lambda: None, watcher, parent_store=stores[parent], parent_instance_id=parent,
            )
        for handle in (ancestor, lead, cousin):
            channel.register_loop(handle)
        bind_notice_owner(owner, stores[worker], worker)
        args = channel, kind, worker, str(stores[worker].session_dir)
        if kind in {"agent_completion", "child_question"}:
            # A notice accepted just before the direct lead seals must move, too.
            await publish_child_notice(*args)
            original, = stores[lead].agent_notifications()
            assert "orphaned_from" not in original.data
            assert await channel.drain_terminal(stores[lead]) == 1
            assert await channel.drain_terminal(stores[lead]) == 0
        else:
            await channel.drain_terminal(stores[lead])
            await publish_child_notice(*args)

        accepted, = stores[ancestor].agent_notifications()
        assert accepted.data["kind"] == kind
        assert accepted.data.get("orphaned_from") == lead
        for handle in (None, ended, lead, cousin):
            assert not stores[handle].agent_notifications()
        mirrors = stores[None].agent_notifications(pending_only=False)
        if kind == "agent_completion":
            mirror, = mirrors
            assert mirror.data["display_only"] is True
            assert "orphaned_from" not in mirror.data
        else:
            assert not mirrors


@pytest.mark.parametrize("kind", ["completion", "idle", "hold", "question"])
@pytest.mark.parametrize("window", ["parent_live", "sealed_retry", "cancel"])
@pytest.mark.asyncio
async def test_child_to_parent_publisher_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    window: str,
    kind: str,
) -> None:
    """One owner routes every child->parent publisher past a sealed store.

    The grandchild ``gc`` publishes a notice up through its dead direct parent
    ``child``. Every publisher (completion, idle, hold, question) goes through
    ``produce_to_live_parent``. Windows:

    - ``parent_live``: the direct parent is alive, so the notice lands in its
      store exactly once.
    - ``sealed_retry``: the notice's commit into the child store lands after the
      drain sealed it (window C). The seal refuses the commit and the owner
      re-resolves to the live ancestor (root), where the notice lands exactly
      once. On base ``20a84f78`` idle/hold/question raised
      ``TerminalTargetSealedError`` out of the producer instead.
    - ``cancel``: the producer is cancelled while its commit is parked; no
      model-visible row is committed in either store.

    No notice is ever lost, duplicated, or raised to the producer.
    """

    durable = {
        "completion": "agent_completion",
        "idle": "child_idle",
        "hold": "child_hold",
        "question": "child_question",
    }[kind]

    root_store = ConversationStore(tmp_path / "root", session_id="root")
    child_store = ConversationStore(tmp_path / "child", session_id="child")
    owner = BackgroundAgentOwner(root_store)
    channel = owner.conversation_channel
    channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(root_store)
    )
    channel.register_delivery_flow(
        "child", pending_delivery_module.StepDeliveryFlow(child_store)
    )
    channel.register_loop("child")
    gc_watcher: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    gc_watcher.set_result(None)
    owner.register(
        "gc",
        lambda: None,
        gc_watcher,  # type: ignore[arg-type]
        parent_store=child_store,
        description="grandchild",
        parent_instance_id="child",
    )
    bind_notice_owner(owner, child_store, "gc")
    # A completion finishes its parent's marker; register it where the completion
    # lands (root once the grandchild is adopted there, else the live parent).
    if kind == "completion":
        marker_store = root_store if window == "sealed_retry" else child_store
        marker_store.register_agent_child(
            ToolCall("call-gc", "agent", {}),
            child_session_path=_GC_PATH,
            description="grandchild",
            background=True,
            child_instance_id="gc",
        )

    def publish():
        if kind == "completion":
            return channel.publish_completion(
                child_instance_id="gc",
                marker_key="gc",
                child_session_path=_GC_PATH,
                description="grandchild",
                status="completed",
                text="grandchild done",
                stats=None,
                killed_task_ids=None,
                killed_task_count=None,
                killed_task_ids_truncated=False,
            )
        if kind == "idle":
            return channel.publish_idle(
                child_instance_id="gc",
                child_session_path=_GC_PATH,
                description="grandchild",
                text="grandchild idle",
            )
        if kind == "hold":
            return channel.publish_hold(
                child_instance_id="gc",
                child_session_path=_GC_PATH,
                description="grandchild",
                hold={
                    "limit": "rate",
                    "until": 2_000_000_000.0,
                    "provider": "anthropic",
                    "retry_after": 1.0,
                },
                account=None,
            )
        return channel.publish_question(
            child_instance_id="gc",
            question_id="q1",
            question="ready?",
            options=None,
        )

    def visible(store: ConversationStore) -> int:
        return sum(
            1
            for entry in store.agent_notifications()
            if entry.data.get("kind") == durable
            and entry.data.get("child_instance_id") == "gc"
        )

    def stored(store: ConversationStore) -> int:
        rows = [
            entry for entry in store.agent_notifications(pending_only=False)
            if entry.data.get("kind") == durable and entry.data.get("child_instance_id") == "gc"
        ]
        assert all(
            entry.data.get("child_disposition") == "board_only"
            for entry in rows if entry.data.get("kind") in {"agent_completion", "child_hold"}
        )
        return len(rows)

    try:
        if window == "parent_live":
            # The direct parent is alive; the notice lands in its store once and
            # nothing model-visible reaches root (completion keeps only a
            # display-only mirror there, which agent_notifications() excludes).
            await await_or_fail(publish(), what=f"{kind} to live parent")
            assert visible(child_store) == 1
            assert visible(root_store) == 0
            if kind == "completion":
                assert "gc" not in child_store.agent_children()
            return

        # sealed_retry and cancel both park the notice's commit into the child
        # store, after it resolved to the (live) child but before it writes.
        orig_commit = child_store.commit_delivery_input
        parked = asyncio.Event()
        release = asyncio.Event()

        async def gated_commit(item, *, return_committed_on_cancel=False):
            parked.set()
            await await_or_fail(release.wait(), what="release parked child commit")
            return await orig_commit(
                item, return_committed_on_cancel=return_committed_on_cancel
            )

        monkeypatch.setattr(child_store, "commit_delivery_input", gated_commit)
        task = asyncio.ensure_future(publish())
        await await_or_fail(parked.wait(), what=f"parked {kind} commit")

        if window == "sealed_retry":
            owner.adopt("gc", root_store, None)
            await await_or_fail(
                channel.drain_terminal(child_store), what="drain_terminal"
            )
            release.set()
            await await_or_fail(task, what=f"{kind} retry to root")
            # The notice re-resolved to the live ancestor (root) exactly once and
            # never landed in the sealed child store. At root a success and a
            # recovering hold are board-only facts: stored, never model-visible.
            board = kind in {"completion", "hold"}
            assert visible(root_store) == (0 if board else 1)
            if kind == "completion":
                # The retry upgrades the board-only root mirror to the client-visible receipt.
                rows = [
                    entry for entry in root_store.agent_notifications(pending_only=False)
                    if entry.data.get("kind") == durable and entry.data.get("child_instance_id") == "gc"
                ]
                assert stored(root_store) == 2
                assert [entry.data.get("display_only") for entry in rows] == [True, None]
            else:
                assert stored(root_store) == 1
            assert visible(child_store) == 0
            if kind == "completion":
                assert "gc" not in root_store.agent_children()
        else:  # cancel
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what=f"{kind} cancel")
            # The parked commit never ran, so no model-visible row exists.
            assert visible(child_store) == 0
            assert visible(root_store) == 0
    finally:
        root_store.close()
        child_store.close()


@pytest.mark.asyncio
async def test_agent_send_reaches_running_child_at_next_step_boundary(
    tmp_path: Path,
) -> None:
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def wait_tool(arguments: dict[str, object]) -> str:
        del arguments
        tool_started.set()
        await release_tool.wait()
        return "tool complete"

    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("wait-1", "wait", {})]),
            ScriptedTurn([TextContent("handled")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register("wait", wait_tool)
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=2,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    turn = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    await asyncio.wait_for(tool_started.wait(), timeout=2)
    await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("next step", MessageOrigin.AGENT_SEND, None)
    )
    release_tool.set()
    await asyncio.wait_for(turn, timeout=2)

    second_request = backend.calls[1][0]
    tool_result_index = next(
        index
        for index, message in enumerate(second_request)
        if message.role is MessageRole.TOOL_RESULT
    )
    prompt_index = next(
        index
        for index, message in enumerate(second_request)
        if message.metadata.get("zeta.pending_prompt_id") is not None
    )
    assert tool_result_index < prompt_index
    assert second_request[prompt_index].content == [TextContent("next step")]
    assert await asyncio.to_thread(store.pending_prompts) == []
    await loop.close()


@pytest.mark.asyncio
async def test_two_agent_sends_before_step_deliver_fifo_on_consecutive_requests(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    flow = pending_delivery_module.StepDeliveryFlow(store)
    for text in ("first", "second"):
        await flow.produce(
            pending_delivery_module.PromptInput(text, MessageOrigin.AGENT_SEND, None)
        )

    first = await flow.prepare_request("terminal_fallback", [])
    assert first.messages[-1].content == [TextContent("first")]
    assert flow.has_prompt_edge
    await flow.acknowledge_active()
    second = await flow.prepare_request("terminal_fallback", [])
    assert second.messages[-1].content == [TextContent("second")]
    await flow.acknowledge_active()

    assert first.prompt_id != second.prompt_id
    assert await asyncio.to_thread(store.pending_prompts) == []


@pytest.mark.asyncio
async def test_agent_send_racing_wake_clear_remains_armed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stage = ConversationStore._stage_delivery_request
    for producer_first in (True, False):
        store = ConversationStore(tmp_path / str(producer_first))
        flow = pending_delivery_module.StepDeliveryFlow(store)
        await flow.prepare_request("terminal_fallback", [])
        entered = threading.Event()
        release = threading.Event()

        def gated_stage(
            target: ConversationStore,
            *args,
            _store_dir: Path = store.session_dir,
            _entered: threading.Event = entered,
            _producer_first: bool = producer_first,
            _release: threading.Event = release,
        ):
            if target.session_dir == _store_dir:
                _entered.set()
                if _producer_first:
                    assert _release.wait(2)
                    return original_stage(target, *args)
                staged = original_stage(target, *args)
                assert _release.wait(2)
                return staged
            return original_stage(target, *args)

        gated_stage.__name__ = "_stage_delivery_request"
        # test-contract: seam force delivery staging across the race boundary
        monkeypatch.setattr(ConversationStore, "_stage_delivery_request", gated_stage)
        if producer_first:
            await flow.produce(
                pending_delivery_module.PromptInput(
                    "racing", MessageOrigin.AGENT_SEND, None
                )
            )
            release.set()
            prepared = await flow.prepare_request("terminal_fallback", [])
        else:
            prepare = asyncio.create_task(
                flow.prepare_request("terminal_fallback", [])
            )
            assert await asyncio.to_thread(entered.wait, 2)
            produce = asyncio.create_task(
                flow.produce(
                    pending_delivery_module.PromptInput(
                        "racing", MessageOrigin.AGENT_SEND, None
                    )
                )
            )
            release.set()
            prepared = await asyncio.wait_for(prepare, timeout=2)
            await await_or_fail(produce, what="racing prompt production")
        if prepared.prompt_id is None:
            assert flow.has_prompt_edge
            prepared = await await_or_fail(flow.prepare_request("terminal_fallback", []), what="racing prompt preparation")
        assert prepared.messages[-1].content == [TextContent("racing")]
        await flow.acknowledge_active()
        assert await asyncio.to_thread(store.pending_prompts) == []
        monkeypatch.setattr(
            ConversationStore, "_stage_delivery_request", original_stage
        )


def _write_large_linear_store(store: ConversationStore, row_count: int) -> None:
    message = Message(MessageRole.ASSISTANT, [TextContent("old")]).to_dict()
    store.append_message(Message.from_dict(message))
    rows = store.path.read_text(encoding="utf-8").splitlines(keepends=True)
    parent_id = json.loads(rows[-1])["id"]
    for seq in range(2, row_count + 1):
        entry_id = f"entry-{seq}"
        rows.append(
            json.dumps(
                ConversationEntry(
                    seq=seq,
                    id=entry_id,
                    parent_id=parent_id,
                    lane="main",
                    type="message",
                    data={"message": message},
                ).to_dict()
            )
            + "\n"
        )
        parent_id = entry_id
    store.close()
    store.path.write_text("".join(rows), encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_change", ["branch", "replacement"])
async def test_step_delivery_never_reads_log_on_loop_after_foreign_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    foreign_change: str,
) -> None:
    initial = ConversationStore(tmp_path, session_id=f"step-publish-{foreign_change}")
    session_id = initial.session_id
    row_count = 5_000
    assert row_count > 4 * RECENT_ROW_WINDOW
    _write_large_linear_store(initial, row_count)
    store = ConversationStore(tmp_path, session_id=session_id, _must_exist=True)
    checkpoint = store.append_checkpoint("base")
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("discarded")]))
    flow = pending_delivery_module.StepDeliveryFlow(store)
    await flow.initialize()

    if foreign_change == "branch":
        foreign = ConversationStore(tmp_path, session_id=store.session_id)
        foreign.append_fork(str(checkpoint.seq))
        foreign.close()
    else:
        replacement = store.path.with_suffix(".replacement")
        replacement.write_bytes(store.path.read_bytes())
        replacement.replace(store.path)

    owner_thread = threading.get_ident()
    owner_calls: list[str] = []

    def observe(name: str, function):
        def observed(candidate, *args, **kwargs):
            if threading.get_ident() == owner_thread:
                owner_calls.append(name)
            return function(candidate, *args, **kwargs)

        return observed

    monkeypatch.setattr(
        ConversationStore, "_load", observe("_load", ConversationStore._load)
    )
    # test-contract: seam observes the full off-loop session load
    monkeypatch.setattr(
        ConversationStore,
        "_load_full",
        observe("_load_full", ConversationStore._load_full),
    )
    # test-contract: seam record direct session-file reads
    monkeypatch.setattr(
        ConversationStore,
        "_read_fd",
        staticmethod(observe("_read_fd", ConversationStore._read_fd)),
    )
    original_open_session_file = store_log_module.open_session_file

    def observed_open_session_file(*args, **kwargs):
        if threading.get_ident() == owner_thread:
            owner_calls.append("open_session_file")
        return original_open_session_file(*args, **kwargs)

    monkeypatch.setattr(
        store_log_module, "open_session_file", observed_open_session_file
    )

    await flow.produce(
        pending_delivery_module.PromptInput("follow up", MessageOrigin.AGENT_SEND, None)
    )
    notification = pending_delivery_module.NotificationInput(
        "task_exit",
        {
            "task_id": "task-1",
            "headline": "command task-1",
            "exit_code": 0,
            "output_tail": "done",
            "background_owner": "run_background",
            "background_phase": "natural_exit",
        },
        dedupe_key="task-1",
    )
    await flow.produce(notification)
    prepared = await flow.prepare_request("terminal_fallback", [])
    assert prepared.prompt_id is not None
    assert prepared.notification_ids
    await flow.acknowledge_active()
    await flow.admit_terminal("segment_end")

    assert owner_calls == []
    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert resident_entries(store) == resident_entries(fresh)


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_change", ["branch", "replacement"])
async def test_agent_send_rewarms_50k_writer_before_commit_deadline(
    tmp_path: Path,
    foreign_change: str,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(tmp_path / "child", session_id="1")
    _write_large_linear_store(child, 50_000)
    child = ConversationStore(tmp_path / "child", session_id="1", _must_exist=True)
    checkpoint = child.append_checkpoint("base")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("discarded")]))
    handle = "parent:1"
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="run",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    owner = BackgroundAgentOwner(parent)
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    owner.register(handle, watcher.cancel, watcher, parent_store=parent)
    flow = pending_delivery_module.StepDeliveryFlow(child)
    owner.conversation_channel.register_delivery_flow(handle, flow)
    await flow.initialize()

    if foreign_change == "branch":
        foreign = ConversationStore(
            child.root_dir, session_id=child.session_id, _must_exist=True
        )
        foreign.append_fork(str(checkpoint.seq))
        foreign.close()
    else:
        replacement = child.path.with_suffix(".replacement")
        replacement.write_bytes(child.path.read_bytes())
        replacement.replace(child.path)

    assert (
        isinstance(await pending_delivery_module.send_to_run(
            parent,
            handle,
            "follow up",
            owner=owner,
            channel=owner.conversation_channel,
        ), FollowUpQueued)
    )
    fresh = ConversationStore(
        child.root_dir, session_id=child.session_id, _must_exist=True
    )
    assert [
        entry.data["text"] for entry in await asyncio.to_thread(fresh.pending_prompts)
    ] == ["follow up"]
    await owner.conversation_channel.unregister_delivery_flow(handle)
    watcher.cancel()
    await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
    await asyncio.to_thread(fresh.close)
    await asyncio.to_thread(child.close)
    await asyncio.to_thread(parent.close)


@pytest.mark.asyncio
async def test_step_delivery_send_copies_bounded_snapshots_over_50k_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = ConversationStore(tmp_path)
    session_id = initial.session_id
    _write_large_linear_store(initial, 50_000)
    store = ConversationStore(tmp_path, session_id=session_id, _must_exist=True)
    snapshot_calls = 0
    original_snapshot_entry = ConversationStore._snapshot_entry

    def count_snapshot_calls(entry):
        nonlocal snapshot_calls
        snapshot_calls += 1
        return original_snapshot_entry(entry)

    monkeypatch.setattr(
        ConversationStore, "_snapshot_entry", staticmethod(count_snapshot_calls)
    )
    flow = pending_delivery_module.StepDeliveryFlow(store)
    await flow.prepare_request("terminal_fallback", [])

    first = await flow.produce(
        pending_delivery_module.PromptInput("first", MessageOrigin.AGENT_SEND, None)
    )
    await flow.produce(_task_exit_input("large-store"))
    staged = await flow.prepare_request("terminal_fallback", [])
    assert staged.prompt_id == first.entries[0].id
    await flow.acknowledge_active()
    await flow.produce(
        pending_delivery_module.PromptInput("second", MessageOrigin.AGENT_SEND, None)
    )

    assert snapshot_calls <= 10
    store.close()


@pytest.mark.asyncio
async def test_step_delivery_indexes_remain_pending_only_after_acknowledgements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    flow = pending_delivery_module.StepDeliveryFlow(store)

    for index in range(100):
        await flow.produce(
            pending_delivery_module.PromptInput(
                f"prompt-{index}", MessageOrigin.AGENT_SEND, None
            )
        )
        await flow.produce(_task_exit_input(f"task-{index}"))
        await flow.prepare_request("terminal_fallback", [])
        await flow.acknowledge_active()
        assert len(store.delivery_fold.active_notifications) == 0
        assert len(store.delivery_fold.active_prompts) == 0
        assert len(store.delivery_fold.prompt_messages) == 0

    session_id = store.session_id
    await asyncio.to_thread(store.close)
    reopened = ConversationStore(tmp_path, session_id=session_id, _must_exist=True)
    assert len(reopened.delivery_fold.active_notifications) == 0
    assert len(reopened.delivery_fold.active_prompts) == 0
    snapshot_calls = 0
    original_snapshot_entry = reopened._snapshot_entry

    def count_snapshot_calls(entry):
        nonlocal snapshot_calls
        snapshot_calls += 1
        return original_snapshot_entry(entry)

    monkeypatch.setattr(reopened, "_snapshot_entry", count_snapshot_calls)
    flow = pending_delivery_module.StepDeliveryFlow(reopened)
    for _ in range(25):
        await flow.prepare_request("terminal_fallback", [])
    assert snapshot_calls == 0
    await asyncio.to_thread(reopened.close)


@pytest.mark.asyncio
async def test_provider_retry_preserves_next_prompt_wake(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    flow = pending_delivery_module.StepDeliveryFlow(store)
    await flow.produce(
        pending_delivery_module.PromptInput("first", MessageOrigin.AGENT_SEND, None)
    )
    first = await flow.prepare_request("terminal_fallback", [])
    await flow.produce(
        pending_delivery_module.PromptInput("second", MessageOrigin.AGENT_SEND, None)
    )

    retry = await flow.prepare_request("retry", [])
    assert retry.prompt_id == first.prompt_id
    assert retry.messages[-1].content == [TextContent("first")]
    assert flow.has_prompt_edge
    await flow.acknowledge_active()
    following = await flow.prepare_request("terminal_fallback", [])
    assert following.prompt_id != first.prompt_id
    assert following.messages[-1].content == [TextContent("second")]
    await flow.acknowledge_active()


@pytest.mark.asyncio
async def test_root_delivery_committed_after_terminal_check_rearms_idle_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    flow = await loop._ensure_step_delivery()
    woke = asyncio.Event()
    original_schedule = loop._schedule_transcript_index
    producer: asyncio.Task[pending_delivery_module.ProducerResult] | None = None

    def schedule_and_produce() -> None:
        nonlocal producer
        original_schedule()
        if producer is None:
            producer = asyncio.create_task(
                flow.produce(_task_exit_input("terminal-race"))
            )

    # test-contract: seam force the terminal-check/notification-commit ordering
    monkeypatch.setattr(loop, "_schedule_transcript_index", schedule_and_produce)
    loop.set_background_wake_callback(woke.set)
    events: list[StreamEvent] = []
    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        events.append(event)
        if event.type is StreamEventType.AGENT_END:
            assert producer is not None
            notification = await await_or_fail(
                producer, what="terminal notification production"
            )
            assert notification.changed
            assert not woke.is_set()

    assert events[-1].type is StreamEventType.AGENT_END
    await await_or_fail(woke.wait(), what="delivery wake")
    assert [entry.id for entry in store.agent_notifications()] == [
        notification.entries[0].id
    ]
    await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_succeeds", [True, False])
async def test_provider_error_does_not_ack_staged_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry_succeeds: bool,
) -> None:
    class ErrorThenAnswerBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            self.calls.append(list(messages))
            if len(self.calls) == 1 or not retry_succeeds:
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("server_error", "retryable failure"),
                    delta="",
                )
                return
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    async def retry_now(*_args, **_kwargs) -> bool:
        return retry_succeeds or len(backend.calls) < 2

    backend = ErrorThenAnswerBackend()
    backend._completion_wait = retry_now
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    first = await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("first", MessageOrigin.AGENT_SEND, None)
    )
    second = await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("second", MessageOrigin.AGENT_SEND, None)
    )

    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert len(backend.calls) == (3 if retry_succeeds else 5)
    request_prompt_ids = [
        [
            message.metadata["zeta.pending_prompt_id"]
            for message in request
            if message.metadata.get("zeta.pending_prompt_id") is not None
        ]
        for request in backend.calls
    ]
    assert request_prompt_ids[0][-1] == first.entries[0].id
    assert request_prompt_ids[1][-1] == first.entries[0].id
    delivered = [
        event
        for event in events
        if event.type is StreamEventType.CHILD_MESSAGE_DELIVERED
    ]
    pending = await asyncio.to_thread(store.pending_prompts)
    if retry_succeeds:
        assert request_prompt_ids[2][-1] == second.entries[0].id
        assert len(delivered) == 2
        assert pending == []
    else:
        assert delivered == []
        assert [entry.id for entry in pending] == [
            first.entries[0].id,
            second.entries[0].id,
        ]
    await loop.close()


@pytest.mark.asyncio
async def test_early_close_commits_staged_delivery_only_after_successful_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def retry_now(*_args, **_kwargs) -> bool:
        return True

    backend = EarlyCloseThenAnswerBackend()
    backend._completion_wait = retry_now
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    prompt = await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("follow up", MessageOrigin.AGENT_SEND, None)
    )
    notification = await loop.step_delivery.produce(_task_exit_input("retry-task"))

    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert len(backend.calls) == 2
    prompt_id = prompt.entries[0].id
    assert all(
        sum(
            message.metadata.get("zeta.pending_prompt_id") == prompt_id
            for message in request
        )
        == 1
        for request in backend.calls
    )
    assert all(
        sum(
            notification.entries[0].id
            in message.metadata.get("zeta.step_delivery", {}).get(
                "notification_ids", []
            )
            for message in request
        )
        == 1
        for request in backend.calls
    )
    delivered = [
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.CHILD_MESSAGE_DELIVERED
    ]
    reset = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.ASSISTANT_RESET
    )
    delivered_notification = [
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.AGENT_NOTIFICATION
        and event.data.get("notification_id") == notification.entries[0].id
    ]
    # published once at the first accepted attempt; the reset does not publish again
    assert len(delivered) == 1
    assert delivered[0] < reset
    assert len(delivered_notification) == 1
    assert delivered_notification[0] < reset
    assert (
        sum(
            message.metadata.get("zeta.pending_prompt_id") == prompt_id
            for message in branch_messages(store)
        )
        == 1
    )
    assert await asyncio.to_thread(store.pending_prompts) == []
    assert store.agent_notifications() == []
    await loop.close()


@pytest.mark.asyncio
async def test_cancel_during_early_close_backoff_keeps_staged_delivery_pending(
    tmp_path: Path,
) -> None:
    backoff_started = asyncio.Event()

    async def wait_for_cancel(*_args, **_kwargs) -> bool:
        backoff_started.set()
        await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")
        return True

    backend = EarlyCloseThenAnswerBackend()
    backend._completion_wait = wait_for_cancel
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    prompt = await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("follow up", MessageOrigin.AGENT_SEND, None)
    )
    notification = await loop.step_delivery.produce(_task_exit_input("retry-task"))
    first_events: list[StreamEvent] = []

    async def consume_first_turn() -> None:
        async for event in loop.run_turn("start", origin=MessageOrigin.USER):
            first_events.append(event)

    turn = asyncio.create_task(consume_first_turn())
    await await_or_fail(backoff_started.wait(), what="backoff_started.wait()")
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(turn, what="turn")

    # the accepted attempt showed the cards once; the cancel left both inputs pending
    assert [
        event.type
        for event in first_events
        if event.type
        in {
            StreamEventType.CHILD_MESSAGE_DELIVERED,
            StreamEventType.AGENT_NOTIFICATION,
        }
    ] == [StreamEventType.AGENT_NOTIFICATION, StreamEventType.CHILD_MESSAGE_DELIVERED]
    assert [entry.id for entry in await asyncio.to_thread(store.pending_prompts)] == [
        prompt.entries[0].id
    ]
    assert [entry.id for entry in store.agent_notifications()] == [
        notification.entries[0].id
    ]

    async def retry_now(*_args, **_kwargs) -> bool:
        return True

    # the TUI marks a card presented when it prints it
    await store.mark_agent_notifications_presented_to_tui_async([notification.entries[0].id])
    backend._completion_wait = retry_now
    retry_events = await _collect(loop.run_turn("resume", origin=MessageOrigin.USER))
    shown_cards = [
        event
        for event in [*first_events, *retry_events]
        if event.type is StreamEventType.AGENT_NOTIFICATION
        and event.data.get("notification_id") == notification.entries[0].id
        and project_agent_notification(event) is not None
    ]
    assert shown_cards == [
        event for event in first_events if event.type is StreamEventType.AGENT_NOTIFICATION
    ]

    assert (
        sum(
            event.type is StreamEventType.CHILD_MESSAGE_DELIVERED
            for event in retry_events
        )
        == 1
    )
    assert (
        sum(
            event.type is StreamEventType.AGENT_NOTIFICATION
            and event.data.get("notification_id") == notification.entries[0].id
            for event in retry_events
        )
        == 1
    )
    assert (
        sum(
            message.metadata.get("zeta.pending_prompt_id") == prompt.entries[0].id
            for message in branch_messages(store)
        )
        == 1
    )
    assert await asyncio.to_thread(store.pending_prompts) == []
    assert store.agent_notifications() == []
    await loop.close()


@pytest.mark.asyncio
async def test_stall_commits_staged_prompt_only_after_successful_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StallError(RuntimeError):
        retryable = True
        is_stall = True
        stall_seconds = 90.0
        retry_after = 0.0

    async def retry_now(*_args, **_kwargs) -> bool:
        return True

    backend = EarlyCloseThenAnswerBackend(StallError("provider stalled"))
    backend._completion_wait = retry_now
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("follow up", MessageOrigin.AGENT_SEND, None)
    )

    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    reset = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.ASSISTANT_RESET
    )
    delivered = [
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.CHILD_MESSAGE_DELIVERED
    ]
    assert len(backend.calls) == 2
    assert len(delivered) == 1
    assert delivered[0] < reset
    await loop.close()


@pytest.mark.asyncio
async def test_provider_error_root_exit_admits_terminal_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ErrorBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("http_error", "unauthorized", status_code=401),
            )

    store = ConversationStore(tmp_path)
    backend = ErrorBackend()
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    flow = await loop._ensure_step_delivery()
    original_admit = flow.admit_terminal
    admitted = asyncio.Event()

    async def admit_with_producer(intent):
        if intent == "foreground_end":
            await flow.produce(_task_exit_input("provider-error-terminal"))
            admitted.set()
        return await original_admit(intent)

    monkeypatch.setattr(flow, "admit_terminal", admit_with_producer)
    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert events[-1].type is StreamEventType.AGENT_END
    assert admitted.is_set()
    assert flow.has_pending_edge
    await loop.close()


def _step_notification_ids(messages: Sequence[Message]) -> list[str]:
    return [
        notification_id
        for message in messages
        for notification_id in message.metadata.get("zeta.step_delivery", {}).get(
            "notification_ids", []
        )
    ]


class _AcceptThenHoldBackend(CompletionBackend):
    """Accepts the first request, then holds its stream until the test cancels."""

    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.held = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(list(messages))
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if len(self.calls) == 1:
            self.held.set()
            await await_or_fail(asyncio.Event().wait(), what="the test cancel")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


@pytest.mark.asyncio
async def test_accepted_delivery_publishes_exact_staged_ids_before_acknowledgement(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn([TextContent("done")])]),
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    prompt = await loop.step_delivery.produce(
        pending_delivery_module.PromptInput("follow up", MessageOrigin.AGENT_SEND, None)
    )
    first = await loop.step_delivery.produce(_task_exit_input("task-atomic-1"))
    second = await loop.step_delivery.produce(_task_exit_input("task-atomic-2"))
    notification_ids = [first.entries[0].id, second.entries[0].id]
    events: list[StreamEvent] = []
    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        if event.type is StreamEventType.AGENT_NOTIFICATION:
            # published at acceptance, before the acknowledgement
            assert prompt.entries[0].id in store.delivery_fold.active_prompts
            assert set(notification_ids) <= set(store.delivery_fold.active_notifications)
        events.append(event)

    published = [
        index
        for index, event in enumerate(events)
        if event.type
        in {StreamEventType.AGENT_NOTIFICATION, StreamEventType.CHILD_MESSAGE_DELIVERED}
    ]
    first_message = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.MESSAGE_START
    )
    assert [
        event.data["notification_id"]
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ] == notification_ids
    assert [
        event.data["prompt_id"]
        for event in events
        if event.type is StreamEventType.CHILD_MESSAGE_DELIVERED
    ] == [prompt.entries[0].id]
    assert published and max(published) < first_message
    assert prompt.entries[0].id not in store.delivery_fold.active_prompts
    assert store.agent_notifications() == []
    await loop.close()
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True], ids=["before-acceptance", "after-acceptance"])
async def test_provider_failure_publishes_once_and_acks_only_after_acceptance(
    tmp_path: Path, accepted: bool
) -> None:
    class FailingBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            if accepted:
                yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("http_error", "unauthorized", status_code=401),
            )

    store = ConversationStore(tmp_path)
    loop = AgentLoop(FailingBackend(), store, max_turns=1, skill_catalog=SkillCatalog.empty())
    notification = await loop.step_delivery.produce(_task_exit_input("task-failure"))
    notification_id = notification.entries[0].id

    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    types = [event.type for event in events]
    published = [
        event.data["notification_id"]
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ]
    # either way the card shows once before the error; only acceptance acknowledges
    assert published == [notification_id]
    assert types.index(StreamEventType.AGENT_NOTIFICATION) < types.index(StreamEventType.ERROR)
    if accepted:
        assert store.agent_notifications() == []
    else:
        assert [entry.id for entry in store.agent_notifications()] == [notification_id]
        assert loop.step_delivery.has_pending_edge
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_mid_turn_delivery_publishes_before_the_next_answer(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    produced: list[str] = []

    async def finish_background_task(_arguments: dict[str, object]) -> str:
        delivery = await loop.step_delivery.produce(_task_exit_input("task-mid-turn"))
        produced.append(delivery.entries[0].id)
        return "started"

    loop = AgentLoop(
        FakeBackend(
            [
                ScriptedTurn(tool_calls=[ToolCall("call-mid-turn", "work", {})]),
                ScriptedTurn([TextContent("after the tool")]),
            ]
        ),
        store,
        tools={"work": finish_background_task},
        max_turns=2,
        skill_catalog=SkillCatalog.empty(),
    )
    # One delivery staged for the first request, so each request announces its own.
    seeded = await loop.step_delivery.produce(_task_exit_input("task-before-turn"))

    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    types = [event.type for event in events]
    notifications = [
        index for index, kind in enumerate(types) if kind is StreamEventType.AGENT_NOTIFICATION
    ]
    tool_result = types.index(StreamEventType.TOOL_EXECUTION_END)
    first_message, second_message = [
        index for index, kind in enumerate(types) if kind is StreamEventType.MESSAGE_START
    ]
    assert [events[index].data["notification_id"] for index in notifications] == [
        seeded.entries[0].id,
        produced[0],
    ], "each request announces the delivery it carries"
    assert notifications[0] < first_message < tool_result < notifications[1] < second_message
    assert store.agent_notifications() == []
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_cancel_after_notification_ack_commit_keeps_completion_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn([TextContent("done")])]),
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    notification = await loop.step_delivery.produce(
        _task_exit_input("task-cancel-publication")
    )
    original_durable_write = type(store)._run_committed_mutation
    ack_committed = threading.Event()
    release_ack = threading.Event()

    def pause_after_ack_commit(
        self, command, expected_generation, cancelled_before_write
    ):
        result = original_durable_write(
            self, command, expected_generation, cancelled_before_write
        )
        if type(command).__name__ == "_AcknowledgeStagedDeliveryCommand":
            ack_committed.set()
            assert release_ack.wait(timeout=5)
        return result

    # test-contract: seam pauses after durable acknowledgement commit
    monkeypatch.setattr(type(store), "_run_committed_mutation", pause_after_ack_commit)
    events: list[StreamEvent] = []

    async def consume() -> None:
        async for event in loop.run_turn("start", origin=MessageOrigin.USER):
            events.append(event)

    turn = asyncio.create_task(consume())
    try:
        assert await asyncio.to_thread(ack_committed.wait, 5)
        turn.cancel()
    finally:
        release_ack.set()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(turn, what="turn")

    assert [
        event.data["notification_id"]
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ] == [notification.entries[0].id]
    assert store.agent_notifications() == []
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_cancel_after_notification_publication_retries_model_delivery_once(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    backend = _AcceptThenHoldBackend()
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    notification = await loop.step_delivery.produce(
        _task_exit_input("task-cancel-before-ack")
    )
    notification_id = notification.entries[0].id
    first_events: list[StreamEvent] = []

    async def consume_first_turn() -> None:
        async for event in loop.run_turn("start", origin=MessageOrigin.USER):
            first_events.append(event)

    turn = asyncio.create_task(consume_first_turn())
    await await_or_fail(backend.held.wait(), what="the accepted request")
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(turn, what="turn")

    assert [
        event.data["notification_id"]
        for event in first_events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ] == [notification_id]
    assert [entry.id for entry in store.agent_notifications()] == [notification_id]

    retry_events = await _collect(loop.run_turn("resume", origin=MessageOrigin.USER))

    assert _step_notification_ids(backend.calls[0]) == [notification_id]
    assert _step_notification_ids(backend.calls[1]) == [notification_id]
    assert [
        event.data["notification_id"]
        for event in retry_events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ] == [notification_id]
    assert store.agent_notifications() == []
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_delivery_after_commit_failure_keeps_durable_receipt(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    flow = pending_delivery_module.StepDeliveryFlow(store)
    item = pending_delivery_module.NotificationInput(
        "inbox",
        {
            "project_id": "project-a",
            "message_ids": ["message-a"],
            "description": "new project inbox message",
            "status": "new",
            "text": "new project inbox message",
        },
        dedupe_key="project-a",
        after_commit=lambda: (_ for _ in ()).throw(OSError("claim failed")),
    )

    result = await flow.produce(item)

    assert result.changed is False
    assert len(result.entries) == 1
    assert flow.has_pending_edge is False
    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    assert [entry.id for entry in reopened.agent_notifications()] == [
        result.entries[0].id
    ]
    retry = await flow.produce(replace(item, after_commit=lambda: True))
    assert retry.changed is True
    assert retry.entries[0].id == result.entries[0].id
    assert flow.has_pending_edge
    reopened.close()


@pytest.mark.asyncio
async def test_notification_producer_races_step_snapshot_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stage = ConversationStore._stage_delivery_request
    for producer_first in (True, False):
        store = ConversationStore(tmp_path / str(producer_first))
        flow = pending_delivery_module.StepDeliveryFlow(store)
        entered = threading.Event()
        release = threading.Event()

        def gated_stage(
            target: ConversationStore,
            *args,
            _store_dir: Path = store.session_dir,
            _entered: threading.Event = entered,
            _producer_first: bool = producer_first,
            _release: threading.Event = release,
        ):
            if target.session_dir == _store_dir:
                _entered.set()
                if _producer_first:
                    assert _release.wait(2)
                    return original_stage(target, *args)
                staged = original_stage(target, *args)
                assert _release.wait(2)
                return staged
            return original_stage(target, *args)

        gated_stage.__name__ = "_stage_delivery_request"
        # test-contract: seam force delivery staging across the race boundary
        monkeypatch.setattr(ConversationStore, "_stage_delivery_request", gated_stage)
        if producer_first:
            await flow.produce(_task_exit_input("task-race"))
            release.set()
            prepared = await flow.prepare_request("terminal_fallback", [])
        else:
            prepare = asyncio.create_task(
                flow.prepare_request("terminal_fallback", [])
            )
            assert await asyncio.to_thread(entered.wait, 2)
            produce = asyncio.create_task(flow.produce(_task_exit_input("task-race")))
            release.set()
            prepared = await asyncio.wait_for(prepare, timeout=2)
            await asyncio.wait_for(produce, 10)
        if not prepared.notification_ids:
            assert flow.has_pending_edge
            prepared = await flow.prepare_request("terminal_fallback", [])
        assert len(prepared.notification_ids) == 1
        await flow.acknowledge_active()
        assert store.agent_notifications() == []
        # test-contract: seam restore staged-delivery behavior
        monkeypatch.setattr(
            ConversationStore, "_stage_delivery_request", original_stage
        )


@pytest.mark.asyncio
async def test_notification_producer_races_turn_end_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_admit = ConversationStore._admit_step_delivery_terminal
    for producer_first in (True, False):
        store = ConversationStore(tmp_path / str(producer_first))
        flow = pending_delivery_module.StepDeliveryFlow(store)
        entered = threading.Event()
        release = threading.Event()

        def gated_admit(
            target: ConversationStore,
            intent: str,
            *,
            _store_dir: Path = store.session_dir,
            _entered: threading.Event = entered,
            _producer_first: bool = producer_first,
            _release: threading.Event = release,
        ):
            if target.session_dir == _store_dir:
                _entered.set()
                if _producer_first:
                    assert _release.wait(2)
                    return original_admit(target, intent)
                result = original_admit(target, intent)
                assert _release.wait(2)
                return result
            return original_admit(target, intent)

        gated_admit.__name__ = "_admit_step_delivery_terminal"
        monkeypatch.setattr(
            ConversationStore, "_admit_step_delivery_terminal", gated_admit
        )
        if producer_first:
            await flow.produce(_task_exit_input("task-race"))
            release.set()
            terminal = await flow.admit_terminal("finish_gate_wait")
        else:
            admit = asyncio.create_task(flow.admit_terminal("finish_gate_wait"))
            assert await asyncio.to_thread(entered.wait, 2)
            produce = asyncio.create_task(flow.produce(_task_exit_input("task-race")))
            release.set()
            terminal = await asyncio.wait_for(admit, timeout=2)
            await asyncio.wait_for(produce, 10)
        assert terminal.pending or flow.has_pending_edge
        prepared = await flow.prepare_request("terminal_fallback", [])
        assert len(prepared.notification_ids) == 1
        await flow.acknowledge_active()
        assert store.agent_notifications() == []
        monkeypatch.setattr(
            ConversationStore, "_admit_step_delivery_terminal", original_admit
        )


@pytest.mark.asyncio
async def test_turn_boundary_close_races_agent_send_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    owner = BackgroundAgentOwner(parent)
    watchers: list[asyncio.Task[None]] = []

    def register_child(index: int) -> tuple[str, ConversationStore]:
        handle = f"parent:{index}"
        child = ConversationStore(parent.session_dir / "agents", session_id=str(index))
        parent.register_agent_child(
            _run_agent_call(),
            child_session_path=str(child.session_dir),
            description="run",
            agent_type="run",
            background=True,
            child_instance_id=handle,
            accepts_follow_ups=True,
        )
        owner.conversation_channel.register_delivery_flow(
            handle, pending_delivery_module.StepDeliveryFlow(child)
        )
        # test-contract: seam placeholder task models a live child watcher
        watcher = asyncio.create_task(asyncio.Event().wait())
        watchers.append(watcher)
        owner.register(handle, watcher.cancel, watcher, parent_store=parent)
        return handle, child

    handle, child = register_child(1)
    with pytest.raises(PendingPromptLoopThreadLockError):
        child.close_pending_queue_if_empty()
    with pytest.raises(PendingPromptLoopThreadLockError):
        child.close_pending_queue()

    original_append = ConversationStore._append_row_unlocked
    entered = threading.Event()
    release = threading.Event()

    def gate_prompt_append(store, entry_type, data, *args, **kwargs):
        if store.session_dir == child.session_dir and entry_type == "pending_prompt":
            entered.set()
            assert release.wait(2)
        return original_append(store, entry_type, data, *args, **kwargs)

    # test-contract: seam holds the durable prompt append at the race boundary
    monkeypatch.setattr(ConversationStore, "_append_row_unlocked", gate_prompt_append)
    send = asyncio.create_task(
        pending_delivery_module.send_to_run(
            parent, handle, "commit first", owner=owner,
            channel=owner.conversation_channel
        )
    )
    assert await asyncio.to_thread(entered.wait, 2)
    flow = owner.conversation_channel._delivery_targets[handle].flow
    close = asyncio.create_task(flow.admit_terminal("segment_end"))
    ticked = asyncio.Event()
    asyncio.get_running_loop().call_soon(ticked.set)
    await asyncio.wait_for(ticked.wait(), timeout=10)
    release.set()
    assert isinstance(await await_or_fail(send, what="committed follow-up send"), FollowUpQueued)
    terminal = await asyncio.wait_for(close, timeout=10)
    assert terminal.pending is True
    assert terminal.closed_empty is False
    assert [
        entry.data["text"] for entry in await asyncio.to_thread(child.pending_prompts)
    ] == ["commit first"]

    handle, child = register_child(2)
    entered = threading.Event()
    release = threading.Event()

    def gate_close_append(store, entry_type, data, *args, **kwargs):
        if (
            store.session_dir == child.session_dir
            and entry_type == "pending_queue_closed"
        ):
            entered.set()
            assert release.wait(2)
        return original_append(store, entry_type, data, *args, **kwargs)

    monkeypatch.setattr(ConversationStore, "_append_row_unlocked", gate_close_append)
    flow = owner.conversation_channel._delivery_targets[handle].flow
    close = asyncio.create_task(flow.admit_terminal("segment_end"))
    assert await asyncio.to_thread(entered.wait, 2)
    send = asyncio.create_task(
        pending_delivery_module.send_to_run(
            parent, handle, "close first", owner=owner,
            channel=owner.conversation_channel
        )
    )
    release.set()
    terminal = await asyncio.wait_for(close, timeout=10)
    assert terminal.pending is False
    assert terminal.closed_empty is True
    # A segment_end pass that finds nothing pending means the run ended
    # (run_consumer always breaks after it). The seal refuses a send that lands
    # after it with the existing text, instead of queuing a prompt nothing reads.
    refusal = await asyncio.wait_for(send, timeout=10)
    assert refusal is not None and "no live run/child" in refusal
    assert await asyncio.to_thread(child.pending_prompts) == []
    for watcher in watchers:
        watcher.cancel()
    await asyncio.wait_for(asyncio.gather(*watchers, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_settle_terminal_seal_refuses_racing_agent_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A send that lands while settle_terminal closes an ended run is refused.

    settle_terminal seals the queue atomically when it finalizes a run. A
    follow-up that arrives during that close must get the existing refusal text,
    not a durable prompt entry that nothing will ever read.
    """
    parent = ConversationStore(tmp_path / "parent")
    owner = BackgroundAgentOwner(parent)
    handle = "parent:1"
    child = ConversationStore(parent.session_dir / "agents", session_id="1")
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="run",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    owner.conversation_channel.register_delivery_flow(
        handle, pending_delivery_module.StepDeliveryFlow(child)
    )
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    owner.register(handle, watcher.cancel, watcher, parent_store=parent)
    try:
        original_append_many = ConversationStore._append_many_unlocked
        entered = threading.Event()
        release = threading.Event()

        def gate_settle_close(self, rows):
            if self.session_dir == child.session_dir and any(
                entry_type == "pending_queue_closed" for entry_type, _ in rows
            ):
                entered.set()
                assert release.wait(2)
            return original_append_many(self, rows)

        # test-contract: seam holds the settle close so a send lands while the run ends
        monkeypatch.setattr(
            ConversationStore, "_append_many_unlocked", gate_settle_close
        )
        flow = owner.conversation_channel._delivery_targets[handle].flow
        settle = asyncio.create_task(flow.settle_terminal())
        assert await asyncio.to_thread(entered.wait, 2)
        send = asyncio.create_task(
            pending_delivery_module.send_to_run(
                parent, handle, "after settle", owner=owner,
                channel=owner.conversation_channel,
            )
        )
        ticked = asyncio.Event()
        asyncio.get_running_loop().call_soon(ticked.set)
        await asyncio.wait_for(ticked.wait(), timeout=10)
        release.set()
        settled = await asyncio.wait_for(settle, timeout=10)
        assert settled.prompt_pending is False
        refusal = await asyncio.wait_for(send, timeout=10)
        assert refusal is not None and "no live run/child" in refusal
        assert await asyncio.to_thread(child.pending_prompts) == []
    finally:
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
        child.close()
        parent.close()


@pytest.mark.asyncio
async def test_agent_send_in_window_c_is_refused_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """agent_send after a background run ends, before cleanup, is refused.

    End to end through the real agent_send tool: the run reaches its normal
    segment_end, which seals the queue, but cleanup is parked so the owner still
    controls the child (window C). The send must return the model-visible
    refusal and leave no new pending_prompt row, instead of silently queuing a
    follow-up that nothing reads.
    """
    backend = TerminalSendBackend("completed")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    original_close = AgentLoop.close
    in_window_c = asyncio.Event()
    release_close = asyncio.Event()
    parked = False

    async def gated_close(
        self,
        *,
        cancel_background: bool = True,
        background_task_cause: str = "session shutdown",
    ) -> tuple[str, ...]:
        nonlocal parked
        if self.agent_depth > 0 and not cancel_background and not parked:
            parked = True
            in_window_c.set()
            await await_or_fail(
                release_close.wait(), what="window-C close release"
            )
        return await original_close(
            self,
            cancel_background=cancel_background,
            background_task_cause=background_task_cause,
        )

    # test-contract: seam parks the first window-C close so agent_send meets an ended run
    monkeypatch.setattr(AgentLoop, "close", gated_close)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(backend.child_started.wait(), what="child start")
        handle = _run_handle_from_receipt(store)
        backend.release_child.set()
        await await_or_fail(in_window_c.wait(), what="window C")
        child_store = next(iter(loop._agent_child_stores.values()))
        rows_before = [
            entry.type
            for entry in branch_entries(child_store)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ]
        assert loop._background_owner.controls_child(store, handle) is True
        rejected = await loop.tool_registry.execute(
            ToolCall(
                "send-window-c",
                "agent_send",
                {"child_instance_id": handle, "message": "late follow up"},
            )
        )
        assert rejected["isError"] is True
        assert "no live run/child" in rejected["content"][0]["text"]
        assert [
            entry.type
            for entry in branch_entries(child_store)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ] == rows_before
    finally:
        release_close.set()
        loop._background_owner.cancel_all()
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_consume_run_keeps_pending_entry_when_delivery_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed follow-up delivery must leave the queue intact for recovery."""

    child_store = ConversationStore(tmp_path, session_id="run")
    await asyncio.to_thread(child_store.append_pending_prompt, "follow up")

    call_prompts: list[str] = []

    async def fake_consume_child(child_loop, prompt, **kwargs):
        del child_loop, kwargs
        call_prompts.append(prompt)
        if len(call_prompts) == 1:
            return {"content": [], "isError": False, "structuredContent": None}
        return {"content": [], "isError": True, "structuredContent": None}

    child_loop = AgentLoop(
        FakeBackend([]),
        child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    result = await run_consumer_module.consume_run(
        fake_consume_child,
        child_loop,
        "initial",
        child_store=child_store,
    )
    assert result["isError"] is True
    assert call_prompts == ["initial", ""]
    # Ack must not have run since the follow-up delivery errored.
    assert [
        entry.data["text"]
        for entry in await asyncio.to_thread(child_store.pending_prompts)
    ] == ["follow up"]
    terminal = await child_loop.step_delivery.admit_terminal("segment_end")
    assert terminal.pending
    await child_loop.step_delivery.prepare_request("terminal_fallback", [])
    await child_loop.step_delivery.acknowledge_active()
    terminal = await child_loop.step_delivery.admit_terminal("segment_end")
    assert terminal.closed_empty
    with pytest.raises(PendingPromptsClosedError):
        await asyncio.to_thread(child_store.append_pending_prompt, "after failure")


@pytest.mark.asyncio
async def test_restart_keeps_run_lifecycle_open_for_an_in_flight_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_store = ConversationStore(tmp_path, session_id="run")
    child_store.start_agent_lifecycle(
        model="offline", handle="parent:run",
        started_at="2026-09-08T00:00:00+00:00",
        depth=1,
        agent_type="run",
        description="long horizon run",
    )
    await asyncio.to_thread(child_store.append_pending_prompt, "follow up")
    prompts: list[str] = []
    finish_calls = 0

    checked_restart = False

    async def fake_consume_child(child_loop, prompt, **kwargs):
        del kwargs
        nonlocal checked_restart
        if prompts:
            flow = await child_loop._ensure_step_delivery()
            prepared = await flow.prepare_request("terminal_fallback", [])
            assert prepared.prompt_id is not None
            prompt = prepared.messages[-1].content[0].text
            restarted = ConversationStore(tmp_path, session_id="run")
            lifecycle = restarted.agent_lifecycle()
            assert lifecycle is not None
            assert lifecycle["finished_at"] is None
            assert (await asyncio.to_thread(restarted.pending_prompts))[0].data[
                "text"
            ] == "follow up"
            checked_restart = True
            await flow.acknowledge_active()
        prompts.append(prompt)
        return {
            "content": [
                {
                    "text": (
                        f"handled {prompt} · 2 turns · 1.2s · 3 tool calls "
                        "· error=false · canceled=false"
                    )
                }
            ],
            "isError": False,
            "structuredContent": None,
        }

    def finish_lifecycle(state: str, text: str) -> dict[str, object]:
        nonlocal finish_calls
        finish_calls += 1
        child_store.finish_agent_lifecycle(state, final_result=text)
        return {}

    child_loop = AgentLoop(
        FakeBackend([]),
        child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    result = await run_consumer_module.consume_run(
        fake_consume_child,
        child_loop,
        "initial",
        child_store=child_store,
        child_turns=lambda: len(prompts),
        finish_lifecycle=finish_lifecycle,
    )

    assert result["isError"] is False
    assert prompts == ["initial", "follow up"]
    assert checked_restart is True
    assert finish_calls == 1
    lifecycle = child_store.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["state"] == "completed"
    assert lifecycle["finished_at"] is not None
    assert lifecycle["final_result"] == "handled follow up"


@pytest.mark.asyncio
async def test_agent_send_waits_for_blocked_append_before_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(parent_store.session_dir / "agents", session_id="1")
    call = _run_agent_call()
    child_store.mark_agent_parent(call.id, agent_type="run")
    parent_store.allocate_agent_index()
    parent_store.register_agent_child(
        call,
        child_session_path=str(child_store.session_dir),
        description="long horizon run",
        agent_type="run",
        background=True,
        child_instance_id="parent:1",
        accepts_follow_ups=True,
    )

    started = threading.Event()
    release = threading.Event()
    original_commit = step_delivery_store_module._commit_delivery_input

    def blocked_commit(store, item):
        started.set()
        release.wait(timeout=10)
        return original_commit(store, item)

    # test-contract: seam block delivery commit at the race boundary
    monkeypatch.setattr(
        step_delivery_store_module, "_commit_delivery_input", blocked_commit
    )
    registry = ToolRegistry(
        tmp_path, session_store=parent_store, skill_catalog=SkillCatalog.empty()
    )
    owner = BackgroundAgentOwner(parent_store)
    _register_live_delivery(owner, parent_store, "parent:1", child_store)
    registry._agent_owner = owner
    task = asyncio.create_task(
        registry.execute(
            ToolCall(
                "agent-send-call",
                "agent_send",
                {"child_instance_id": "parent:1", "message": "follow up"},
            )
        )
    )
    async with asyncio.timeout(2):
        while not started.is_set():
            await asyncio.sleep(0)

    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    result = await await_or_fail(task, what="committed agent_send result")
    assert result["isError"] is False
    assert result["content"][0]["text"].startswith("queued follow-up ")

    assert [
        entry.data["text"]
        for entry in await asyncio.to_thread(child_store.pending_prompts)
    ] == ["follow up"]


@pytest.mark.asyncio
async def test_agent_send_cancellation_reports_durable_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(parent_store.session_dir / "agents", session_id="1")
    registry: ToolRegistry | None = None
    owner: BackgroundAgentOwner | None = None
    try:
        call = _run_agent_call()
        child_store.mark_agent_parent(call.id, agent_type="run")
        parent_store.allocate_agent_index()
        parent_store.register_agent_child(
            call,
            child_session_path=str(child_store.session_dir),
            description="long horizon run",
            agent_type="run",
            background=True,
            child_instance_id="parent:1",
            accepts_follow_ups=True,
        )

        registry = ToolRegistry(
            tmp_path, session_store=parent_store, skill_catalog=SkillCatalog.empty()
        )
        owner = BackgroundAgentOwner(parent_store)
        delivery_flow = pending_delivery_module.StepDeliveryFlow(child_store)
        await delivery_flow.initialize()
        owner.conversation_channel.register_delivery_flow("parent:1", delivery_flow)
        watcher = asyncio.current_task()
        assert watcher is not None
        owner.register("parent:1", lambda: None, watcher, parent_store=parent_store)
        registry._agent_owner = owner
        canceled = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "agent-send-canceled-before-admission",
                    "agent_send",
                    {"child_instance_id": "parent:1", "message": "not sent"},
                )
            )
        )
        canceled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(canceled, 10)
        assert await asyncio.to_thread(child_store.pending_prompts) == []

        worker_reached = threading.Event()
        release_worker = threading.Event()
        cancellation_seen = asyncio.Event()

        def pause_before_write() -> None:
            worker_reached.set()
            assert release_worker.wait(10)

        def observe_cancellation(_policy: object) -> None:
            cancellation_seen.set()

        # test-contract: seam forces cancellation before write start
        monkeypatch.setattr(
            child_store, "_before_committed_mutation", pause_before_write
        )
        # test-contract: seam observes the selected cancellation policy
        monkeypatch.setattr(
            child_store, "_submitted_mutation_cancelled", observe_cancellation
        )
        task = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "agent-send-call",
                    "agent_send",
                    {"child_instance_id": "parent:1", "message": "follow up"},
                )
            )
        )
        try:
            assert await await_or_fail(
                asyncio.to_thread(worker_reached.wait, 10),
                what="agent_send worker submission",
            )
            task.cancel()
            await await_or_fail(
                cancellation_seen.wait(), what="agent_send cancellation policy"
            )
            release_worker.set()
            result = await await_or_fail(task, what="committed agent_send result")
        finally:
            release_worker.set()
            if not task.done():
                task.cancel()
                await await_or_fail(
                    asyncio.gather(task, return_exceptions=True),
                    what="agent_send cancellation cleanup",
                )
        assert result["isError"] is False
        assert result["content"][0]["text"].startswith("queued follow-up ")
        assert [
            entry.data["text"]
            for entry in resident_entries(child_store)
            if entry.type == "pending_prompt"
        ] == ["follow up"]
        assert [
            entry.data["text"]
            for entry in await asyncio.to_thread(child_store.pending_prompts)
        ] == ["follow up"]
    finally:
        if registry is not None:
            await registry.close()
        if owner is not None:
            owner.cancel_all()
        child_store.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_agent_send_starts_new_episode_after_previous_turn_closed(
    tmp_path: Path,
) -> None:
    """A closed turn does not make its still-resident run unreachable."""

    backend = RunBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)

    # Simulate the race: the previous turn closes its prompt episode after the
    # parent sees the marker, while the background run remains resident.
    marker = store.agent_children()[handle]
    child_path = Path(str(marker["child_session_path"]))
    child_store = ConversationStore(
        child_path.parent, session_id=child_path.name, cwd=store.cwd
    )
    terminal = await pending_delivery_module.StepDeliveryFlow(
        child_store
    ).admit_terminal("foreground_end")
    assert terminal.closed_empty
    assert terminal.pending is False

    assert (
        isinstance(await send_to_run(
            store,
            handle,
            "next episode",
            owner=loop._background_owner,
            channel=loop._background_owner.conversation_channel,
        ), FollowUpQueued)
    )
    prompts = await child_store._to_thread_store(child_store.pending_prompts)
    assert [entry.data["text"] for entry in prompts] == ["next episode"]

    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    await loop.close()


@pytest.mark.asyncio
async def test_a_queued_prompt_stays_out_of_the_run_context(tmp_path: Path) -> None:
    """Only messages reach the model; a queued follow-up must not leak in early."""

    store = ConversationStore(tmp_path, session_id="run")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("work the big task")]),
            MessageOrigin.USER,
        )
    )
    await asyncio.to_thread(store.append_pending_prompt, "secret follow-up")
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())

    assembled = await loop.context_assembler.assemble()

    rendered = "\n".join(
        block.text
        for message in assembled
        for block in message.content
        if isinstance(block, TextContent)
    )
    assert "work the big task" in rendered
    assert "secret follow-up" not in rendered


def _run_handle_from_receipt(store: ConversationStore) -> str:
    """Return the child_instance_id a real model would receive for the run."""

    for message in branch_messages(store):
        result = message.tool_result
        if result is None:
            continue
        structured = result.structured_content
        if structured is None:
            continue
        handle = structured.get("child_instance_id")
        if type(handle) is str and handle:
            return handle
    raise AssertionError("no run receipt with a child_instance_id")


@pytest.mark.asyncio
async def test_a_follow_up_reaches_the_run_at_its_next_turn(tmp_path: Path) -> None:
    backend = RunBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=2)

    # The model queues follow-ups by the child_instance_id it saw in the tool
    # result, not by the provider tool_call.id, so round-trip that handle.
    handle = _run_handle_from_receipt(store)
    assert (
        isinstance(await send_to_run(
            store,
            handle,
            "also check the tests",
            owner=loop._background_owner,
            channel=loop._background_owner.conversation_channel,
        ), FollowUpQueued)
    )

    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    assert backend.child_prompts == ["work the big task", "also check the tests"]
    await loop.close()


@pytest.mark.asyncio
async def test_a_follow_up_reaches_a_worker_at_its_next_turn(tmp_path: Path) -> None:
    backend = WorkerBackend()
    store = ConversationStore(tmp_path)
    worker = AgentPreset(
        name="worker",
        tool_names=None,
        preamble="",
        selection_guidance="implementation worker",
        accepts_follow_ups=True,
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog((worker,)),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)
    assert (
        isinstance(await send_to_run(
            store,
            handle,
            "also check the tests",
            owner=loop._background_owner,
            channel=loop._background_owner.conversation_channel,
        ), FollowUpQueued)
    )

    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    assert backend.child_prompts == ["work the big task", "also check the tests"]
    await loop.close()


@pytest.mark.asyncio
async def test_a_run_with_an_empty_queue_finishes_normally(tmp_path: Path) -> None:
    backend = RunBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    assert backend.child_prompts == ["work the big task"]
    assert not store.agent_children()
    await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_state", "expected_state"),
    [
        ("completed", "completed"),
        ("canceled", "canceled"),
        ("failed", "failed"),
    ],
)
async def test_agent_send_rejects_every_real_terminal_child_without_revival(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_state: str,
    expected_state: str,
) -> None:
    backend = TerminalSendBackend(terminal_state)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    wakes: list[str | None] = []
    wake = loop._background_owner.conversation_channel.wake
    def observe_wake(instance_id: str | None) -> None:
        wakes.append(instance_id)
        wake(instance_id)

    # test-contract: seam counts wake attempts after public terminal rejection
    monkeypatch.setattr(loop._background_owner.conversation_channel, "wake", observe_wake)
    child_store: ConversationStore | None = None
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.child_started.wait(), 10)
        handle = _run_handle_from_receipt(store)
        child_path = Path(store.agent_children()[handle]["child_session_path"])

        if terminal_state in {"completed", "failed"}:
            backend.release_child.set()
            await asyncio.wait_for(loop._background_owner.wait(), 10)
        elif terminal_state == "canceled":
            canceled = await loop.tool_registry.execute(
                ToolCall("cancel-terminal", "agent_cancel", {"handle": handle})
            )
            assert canceled["isError"] is False
            await asyncio.wait_for(loop._background_owner.wait(), 10)
        status = await loop.tool_registry.execute(
            ToolCall("terminal-status", "agent_status", {"handle": handle})
        )
        child_status = status["structuredContent"]["children"][0]
        assert child_status["state"] == expected_state
        child_store = ConversationStore(child_path)
        rows_before = [
            entry.type
            for entry in branch_entries(child_store)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ]
        calls_before = backend.child_calls
        wakes_before = list(wakes)
        rejected = await loop.tool_registry.execute(
            ToolCall(
                "send-terminal",
                "agent_send",
                {"child_instance_id": handle, "message": "do not revive"},
            )
        )
        assert rejected["isError"] is True
        assert "no live run/child" in rejected["content"][0]["text"]
        finished_at = child_status["finished_at"]
        if terminal_state == "canceled":
            next_step = (
                f"; it was canceled at {finished_at} (transcript: `agent_output {handle}`); "
                "canceled children do not take follow-ups; spawn a new child and pass "
                "what it needs"
            )
        else:
            next_step = (
                f"; it finished at {finished_at} with status {expected_state} "
                f"(report: `agent_output {handle}`); finished children do not take "
                "follow-ups; spawn a new child and pass the report"
            )
        assert rejected["content"][0]["text"] == (
            f"agent_send error: no live run/child {handle!r}{next_step}"
        )
        assert backend.child_calls == calls_before
        assert wakes == wakes_before
        assert [
            entry.type
            for entry in branch_entries(child_store)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ] == rows_before
    finally:
        backend.release_child.set()
        loop._background_owner.cancel_all()
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        await loop.close()
        if child_store is not None:
            child_store.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_send_rejects_child_after_owner_lease_is_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="root")
    child = _seed_recoverable_child(store)
    child_path = child.session_dir
    child.close()
    ready = tmp_path / "lease-ready"
    stop = tmp_path / "lease-stop"
    owner_process = _start_child_lease_holder(child, ready, stop)
    owner_process.kill()
    assert owner_process.wait(timeout=10) < 0
    backend = FakeBackend([])
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    wakes: list[str | None] = []
    wake = loop._background_owner.conversation_channel.wake

    def observe_wake(instance_id: str | None) -> None:
        wakes.append(instance_id)
        wake(instance_id)

    # test-contract: seam counts wake attempts after public lost-child rejection
    monkeypatch.setattr(loop._background_owner.conversation_channel, "wake", observe_wake)
    observed = ConversationStore(child_path)
    try:
        status = await loop.tool_registry.execute(
            ToolCall("lost-status", "agent_status", {"handle": "root:1"})
        )
        child_status = status["structuredContent"]["children"][0]
        assert child_status["state"] == "failed"
        assert child_status["reason"] == "lost: owner process exited"
        rows_before = [
            entry.type
            for entry in branch_entries(observed)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ]
        calls_before = len(backend.calls)
        wakes_before = list(wakes)

        rejected = await loop.tool_registry.execute(
            ToolCall(
                "send-lost",
                "agent_send",
                {"child_instance_id": "root:1", "message": "do not revive"},
            )
        )

        assert rejected["isError"] is True
        assert "no live run/child" in rejected["content"][0]["text"]
        assert len(backend.calls) == calls_before
        assert wakes == wakes_before
        assert [
            entry.type
            for entry in branch_entries(observed)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ] == rows_before
    finally:
        _reap_lease_holder(owner_process)
        await loop.close()
        observed.close()
        store.close()


@pytest.mark.asyncio
async def test_send_to_run_rejects_unknown_and_finished_runs(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)

    owner = BackgroundAgentOwner(store)
    channel = owner.conversation_channel
    error = await send_to_run(store, "run-1", "hello", owner=owner, channel=channel)
    assert error == (
        "no live run/child 'run-1'; this agent never started a child with that handle; "
        "list your children with `agent_status`"
    )

    assert await send_to_run(store, "", "hello", owner=owner, channel=channel) == (
        "child_instance_id must be a nonempty string"
    )
    error = await send_to_run(store, "run-1", "  ", owner=owner, channel=channel)
    assert error == "message must be a nonempty string"


@pytest.mark.asyncio
async def test_send_to_run_rejects_non_run_children(tmp_path: Path) -> None:
    """A queued prompt would rot: only consume_run drains the queue."""

    store = ConversationStore(tmp_path)
    child_call = ToolCall(
        "explore-1",
        "agent",
        {"prompt": "look", "description": "explore", "agent_type": "explore"},
    )
    store.register_agent_child(
        child_call,
        child_session_path=str(tmp_path / "agents" / "1"),
        description="explore",
        agent_type="explore",
        background=True,
        child_instance_id="sess:1",
    )

    owner = BackgroundAgentOwner(store)
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    owner.register("sess:1", watcher.cancel, watcher, parent_store=store)
    error = await send_to_run(
        store,
        "sess:1",
        "hello",
        owner=owner,
        channel=owner.conversation_channel,
    )
    watcher.cancel()
    await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
    assert error is not None
    assert "explore" in error and "agent_send" in error
    assert "reviewers are one-shot" not in error
    assert "profile does not accept follow-ups" in error


@pytest.mark.asyncio
async def test_runs_and_send_commands_drive_a_live_run(tmp_path: Path) -> None:
    backend = RunBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    commands = _RunCommands(loop)

    explore_call = ToolCall(
        "explore-1",
        "agent",
        {"prompt": "look", "description": "explore", "agent_type": "explore"},
    )
    store.register_agent_child(
        explore_call,
        child_session_path=str(tmp_path / "agents" / "explore"),
        description="explore",
        agent_type="explore",
        background=True,
        child_instance_id="sess:explore",
    )

    worker_call = ToolCall(
        "worker-1",
        "agent",
        {"prompt": "work", "description": "worker", "agent_type": "worker"},
    )
    store.register_agent_child(
        worker_call,
        child_session_path=str(tmp_path / "agents" / "worker"),
        description="worker",
        agent_type="worker",
        background=True,
        accepts_follow_ups=True,
        child_instance_id="sess:worker",
    )

    assert await commands.slash_runs("") == "no live runs"

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=2)

    listing = await commands.slash_runs("")
    assert "long horizon run" in listing
    assert "[run]" in listing
    assert "explore" not in listing
    handle = _run_handle_from_receipt(store)
    # /runs shows the model-facing handle, not the opaque provider tool_call.id.
    assert handle in listing
    assert "run-1" not in listing

    assert await commands.slash_send("nonsense") == (
        "use /send <run-id> <message>; /runs lists the live ones"
    )
    assert "no live run" in await commands.slash_send("bogus-id hello")
    assert await commands.slash_send(f"{handle} also check the tests") == (
        f"queued for {handle}; a running child receives it after its current tool "
        "call, before its next model call; an idle child receives it at its next "
        "turn"
    )

    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    assert backend.child_prompts == ["work the big task", "also check the tests"]
    await loop.close()


@pytest.mark.asyncio
async def test_child_thinking_only_reply_with_pending_notification_is_nudged(
    tmp_path: Path,
) -> None:
    class Backend(CompletionBackend):
        def __init__(self, store: ConversationStore) -> None:
            self.store = store
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                self.store.append_task_notification(
                    task_id="task", command="work", exit_code=0
                )
                blocks = [ThinkingContent("planning", "sig")]
            else:
                blocks = [TextContent("done")]
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    store = ConversationStore(tmp_path)
    backend = Backend(store)
    loop = AgentLoop(
        backend, store, max_turns=1, agent_depth=1, skill_catalog=SkillCatalog.empty()
    )
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    nudges = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    ]
    assert len(nudges) == 1
    assert len(backend.calls) == 2
    await loop.close()


@pytest.mark.asyncio
async def test_context_retry_of_notification_consumption_is_never_nudged(
    tmp_path: Path,
) -> None:
    class Backend(CompletionBackend):
        def __init__(self, store: ConversationStore) -> None:
            self.store = store
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append(list(messages))
            call = len(self.calls)
            if call == 1:
                flow = await loop._ensure_step_delivery()
                await flow.produce(
                    pending_delivery_module.NotificationInput(
                        "task_exit",
                        {
                            "origin": "notification",
                            "kind": "task_exited",
                            "task_id": "task",
                            "headline": "work",
                            "exit_code": 0,
                            "output_tail": "",
                            "background_owner": "run_background",
                            "background_phase": "natural_exit",
                        },
                        dedupe_key="task",
                    )
                )
                blocks = [TextContent("visible work " * 100)]
            elif call == 2:
                error = RuntimeError("context_length_exceeded: stream error")
                error.code = "context_length_exceeded"
                raise error
            elif not tool_schemas:
                blocks = [TextContent("summary")]
            elif call == 4:
                blocks = [ThinkingContent("quiet", "sig")]
            else:
                blocks = [TextContent("unexpected recovery")]
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("old work")]), MessageOrigin.USER
        )
    )
    backend = Backend(store)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_depth=1,
        token_budget=10_000,
        retained_tail=1,
        skill_catalog=SkillCatalog.empty(),
    )
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert not any(
        message.metadata.get("zeta_event") == "empty_turn_nudge"
        for message in branch_messages(store)
    )
    assert len(backend.calls) == 3
    await loop.close()


@pytest.mark.asyncio
async def test_context_retry_of_ordinary_empty_reply_still_nudged_once(
    tmp_path: Path,
) -> None:
    class Backend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append(list(messages))
            call = len(self.calls)
            if call == 1:
                error = RuntimeError("context_length_exceeded: stream error")
                error.code = "context_length_exceeded"
                raise error
            if not tool_schemas:
                blocks = [TextContent("summary")]
            elif call == 2:
                blocks = [ThinkingContent("quiet", "sig")]
            else:
                blocks = [TextContent("recovered")]
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    store = ConversationStore(tmp_path)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("old reasoning " * 100), TextContent("old work")],
        )
    )
    backend = Backend()
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        agent_depth=1,
        token_budget=10_000,
        retained_tail=1,
        skill_catalog=SkillCatalog.empty(),
    )
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    nudges = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    ]
    assert len(nudges) == 1
    assert len(backend.calls) == 3
    await loop.close()


@pytest.mark.asyncio
async def test_notification_consumption_reply_is_never_nudged(tmp_path: Path) -> None:
    class Backend(CompletionBackend):
        def __init__(self, store: ConversationStore) -> None:
            self.store = store
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            self.calls.append(list(messages))
            notification = any(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in messages
            )
            if len(self.calls) == 1:
                flow = await loop._ensure_step_delivery()
                await flow.produce(
                    pending_delivery_module.NotificationInput(
                        "task_exit",
                        {
                            "origin": "notification",
                            "kind": "task_exited",
                            "task_id": "task",
                            "headline": "work",
                            "exit_code": 0,
                            "output_tail": "",
                            "background_owner": "run_background",
                            "background_phase": "natural_exit",
                        },
                        dedupe_key="task",
                    )
                )
                blocks = [TextContent("visible")]
            else:
                assert notification
                blocks = [ThinkingContent("quiet", "sig")]
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    store = ConversationStore(tmp_path)
    backend = Backend(store)
    loop = AgentLoop(
        backend, store, max_turns=1, agent_depth=1, skill_catalog=SkillCatalog.empty()
    )
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert not any(
        message.metadata.get("zeta_event") == "empty_turn_nudge"
        for message in branch_messages(store)
    )
    assert len(backend.calls) == 2
    await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["anthropic", "codex"])
async def test_nudge_notification_provider_shape(provider: str, tmp_path: Path) -> None:
    class Backend(CompletionBackend):
        def __init__(self, store: ConversationStore) -> None:
            self.store = store
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                self.store.append_task_notification(
                    task_id="task", command="work", exit_code=0
                )
                blocks = [ThinkingContent("planning", "sig")]
            else:
                blocks = [TextContent("done")]
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    store = ConversationStore(tmp_path)
    backend = Backend(store)
    loop = AgentLoop(
        backend, store, max_turns=1, agent_depth=1, skill_catalog=SkillCatalog.empty()
    )
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    request_messages = backend.calls[-1]
    assert any(
        message.metadata.get("zeta_event") == "empty_turn_nudge"
        for message in request_messages
    )
    assert any(
        message.metadata.get("zeta_event") == "agent_notifications"
        for message in request_messages
    )

    if provider == "anthropic":
        from zeta.providers.anthropic import build_messages_payload

        payload = build_messages_payload(
            request_messages, [], model="claude-test", max_tokens=16384
        )
        # the working-directory notice leads as its own user turn; the
        # nudge and notification after it still alternate
        assert "working directory: " in json.dumps(payload["messages"][0]["content"])
        roles = [message["role"] for message in payload["messages"][1:]]
        assert all(left != right for left, right in pairwise(roles))
    else:
        from zeta.providers.codex import build_responses_payload

        payload = build_responses_payload(request_messages, [], model="codex-test")
        assert payload["input"]
    await loop.close()


@pytest.mark.asyncio
async def test_subagent_empty_reply_after_tool_names_last_tool(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("child-call")]),
            ScriptedTurn(tool_calls=[ToolCall("ping-call", "ping", {})]),
            ScriptedTurn(
                [ThinkingContent("planning", "sig-1")], stop_reason="end_turn"
            ),
            ScriptedTurn(
                [ThinkingContent("still empty", "sig-2")], stop_reason="end_turn"
            ),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "ping",
        lambda *_args, **_kwargs: "pong",
        description="ping",
        requires_approval=False,
    )

    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None
    assert result.is_error
    assert "empty final assistant message after tool `ping`" in result.content
    assert "ping-call" in result.content
    assert len(result.content) <= 400


def test_empty_turn_tool_error_reports_ok_for_successful_tool() -> None:
    error = empty_turn_tool_error(
        ToolCall("ping-call", "ping", {}), ToolResult("ping-call", "pong")
    )

    assert "(ping-call) ok" in error.message


@pytest.mark.asyncio
async def test_subagent_empty_after_tools_stops_at_recovery_cap(
    tmp_path: Path,
) -> None:
    turns = [ScriptedTurn(tool_calls=[_agent_call("child-call")])]
    for index in range(4):
        turns.extend(
            [
                ScriptedTurn(tool_calls=[ToolCall(f"ping-{index}", "ping", {})]),
                ScriptedTurn(
                    [ThinkingContent(f"empty-{index}", f"sig-{index}")],
                    stop_reason="end_turn",
                ),
            ]
        )
    backend = FakeBackend(turns)
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "ping",
        lambda *_args, **_kwargs: "pong",
        description="ping",
        requires_approval=False,
    )

    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None
    assert result.is_error
    assert "ping-3" in result.content
    assert len(backend.calls) == 9


@pytest.mark.asyncio
async def test_subagent_pending_delivery_wins_at_recovery_cap(
    tmp_path: Path,
) -> None:
    class Backend(FakeBackend):
        def __init__(self, turns: Sequence[ScriptedTurn]) -> None:
            super().__init__(turns)
            self.loop: AgentLoop | None = None

        @owned_completion
        async def complete(self, messages, tool_schemas):
            async for event in FakeBackend.complete.__wrapped__(
                self, messages, tool_schemas
            ):
                if len(self.calls) == 8 and event.type is StreamEventType.MESSAGE_END:
                    assert self.loop is not None
                    flow = await self.loop._ensure_step_delivery()
                    await flow.produce(
                        pending_delivery_module.NotificationInput(
                            "task_exit",
                            {
                                "origin": "notification",
                                "kind": "task_exited",
                                "task_id": "task",
                                "headline": "work",
                                "exit_code": 0,
                                "output_tail": "",
                                "background_owner": "run_background",
                                "background_phase": "natural_exit",
                            },
                            dedupe_key="task",
                        )
                    )
                yield event

    backend = Backend(
        [
            ScriptedTurn(tool_calls=[ToolCall("ping-1", "ping", {})]),
            ScriptedTurn([ThinkingContent("empty-2", "sig-2")]),
            ScriptedTurn(tool_calls=[ToolCall("ping-3", "ping", {})]),
            ScriptedTurn([ThinkingContent("empty-4", "sig-4")]),
            ScriptedTurn(tool_calls=[ToolCall("ping-5", "ping", {})]),
            ScriptedTurn([ThinkingContent("empty-6", "sig-6")]),
            ScriptedTurn(tool_calls=[ToolCall("ping-7", "ping", {})]),
            ScriptedTurn([ThinkingContent("empty-8", "sig-8")]),
            ScriptedTurn([TextContent("notification consumed")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "ping",
        lambda *_args, **_kwargs: "pong",
        description="ping",
        requires_approval=False,
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=None,
        agent_depth=1,
        agent_instance_id="child",
        skill_catalog=SkillCatalog.empty(),
    )
    backend.loop = loop
    events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    assert not any(
        event.type is StreamEventType.ERROR
        and event.error is not None
        and event.error.code == "empty_turn"
        for event in events
    )
    assert not any(
        message.tool_result is not None
        and message.tool_result.is_error
        and "empty final assistant message" in message.tool_result.content
        for message in branch_messages(store)
    )
    assert len(backend.calls) == 9
    assert any(
        message.metadata.get("zeta_event") == "agent_notifications"
        for message in backend.calls[-1][0]
    )
    assert any(
        message.metadata.get("zeta_event") == "agent_notifications"
        for message in branch_messages(store)
    )
    await loop.close()


@pytest.mark.asyncio
async def test_subagent_tool_recovery_works_after_earlier_empty_nudge(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call("child-call")]),
            ScriptedTurn([ThinkingContent("early", "sig-1")], stop_reason="end_turn"),
            ScriptedTurn(tool_calls=[ToolCall("ping-call", "ping", {})]),
            ScriptedTurn([ThinkingContent("late", "sig-2")], stop_reason="end_turn"),
            ScriptedTurn([TextContent("child recovered")], stop_reason="end_turn"),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "ping",
        lambda *_args, **_kwargs: "pong",
        description="ping",
        requires_approval=False,
    )

    await _collect(
        AgentLoop(
            backend,
            store,
            registry=registry,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None
    assert not result.is_error
    assert "child recovered" in result.content
    assert len(backend.calls) == 5


@pytest.mark.asyncio
async def test_subagent_thinking_only_reply_is_nudged_before_failing(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn(
                [ThinkingContent("planning", "sig-1")], stop_reason="end_turn"
            ),
            ScriptedTurn(
                [TextContent("child complete: answer")], stop_reason="end_turn"
            ),
        ]
    )
    store = ConversationStore(tmp_path)

    await _collect(
        AgentLoop(
            backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    assert result is not None
    assert not result.is_error
    assert "child complete: answer" in result.content
    assert "empty final assistant message" not in result.content


def _python(*parts: str) -> str:
    return shlex.join((sys.executable, "-c", *parts))


def _record_completion_publication(loop: AgentLoop) -> asyncio.Event:
    published = asyncio.Event()

    def record(event: StreamEvent) -> None:
        if event.data.get("notification_id"):
            published.set()

    loop.set_background_event_sink(record)
    return published


async def _completion_after_publication(
    store: ConversationStore, published: asyncio.Event
) -> object:
    while True:
        await asyncio.wait_for(published.wait(), timeout=hang_guard())
        published.clear()
        completed = [
            entry
            for entry in store.agent_notifications(pending_only=False)
            if entry.data.get("kind", "agent_completion") == "agent_completion"
            and entry.data.get("status") == "completed"
        ]
        if completed:
            return completed[-1]


class _TaskOwningChildBackend(OfflineBackend):
    """Root spawns a background child; the child starts a long task then completes."""

    def __init__(self, command: str) -> None:
        self.command = command

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        started = any(
            message.role is MessageRole.TOOL_RESULT
            and any(
                isinstance(block, TextContent)
                and "started background task" in block.text
                for block in message.content
            )
            for message in messages
        )
        if last_user == "start":
            blocks: list = [
                ToolUseContent(
                    ToolCall(
                        "bg-child",
                        "agent",
                        {
                            "prompt": "own a task",
                            "description": "task owner",
                            "background": True,
                        },
                    )
                )
            ]
        elif last_user == "own a task" and not started:
            blocks = [
                ToolUseContent(
                    ToolCall("bg-task", "run_background", {"command": self.command})
                )
            ]
        else:
            blocks = [TextContent("child done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class _TaskFinishGateBackend(OfflineBackend):
    def __init__(
        self,
        command: str,
        action: str = "wait",
        *,
        mixed_child: bool = False,
        gate_delay: bool = False,
        pause_before_gate: bool = False,
    ) -> None:
        self.command = command
        self.action = action
        self.mixed_child = mixed_child
        self.gate_delay = gate_delay
        self.pause_before_gate = pause_before_gate
        self.child_turn_paused = asyncio.Event()
        self.release_child_turn = asyncio.Event()
        self.task_started = asyncio.Event()
        self.gate_seen = asyncio.Event()
        self.gate_delay_cancelled = asyncio.Event()
        self.task_exited = asyncio.Event()
        self.gate_text = ""
        self.grandchild_started = asyncio.Event()
        self.release_grandchild = asyncio.Event()
        self.task_output_read = asyncio.Event()
        self.follow_up_processed = asyncio.Event()
        self.noise_notification_processed = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        gate = next(
            (
                message
                for message in reversed(messages)
                if message.metadata.get("zeta_event") == "agent_finish_gate"
            ),
            None,
        )
        notification = any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        )
        latest_notification = next(
            (
                message
                for message in reversed(messages)
                if message.metadata.get("zeta_event") == "agent_notifications"
            ),
            None,
        )
        noise_notification = latest_notification is not None and all(
            item.get("kind") != "task_exited"
            for item in latest_notification.metadata.get("notifications", [])
        )
        started = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "bg-task"
            for message in messages
        )
        output_read = next(
            (
                message.tool_result.content
                for message in reversed(messages)
                if message.tool_result is not None
                and message.tool_result.tool_call_id == "read-task"
            ),
            None,
        )
        killed = any(
            message.tool_result is not None
            and message.tool_result.tool_call_id == "kill-task"
            for message in messages
        )
        if started:
            self.task_started.set()
        if latest_notification is not None and any(
            item.get("kind") == "task_exited"
            for item in latest_notification.metadata.get("notifications", [])
        ):
            self.task_exited.set()
        if last_user == "grandchild prompt":
            self.grandchild_started.set()
            await await_or_fail(self.release_grandchild.wait(), what="test await")
            blocks: list = [TextContent("grandchild evidence")]
        elif last_user == "start":
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "bg-child",
                        "agent",
                        {
                            "prompt": "own a task",
                            "description": "task owner",
                            "background": True,
                        },
                    )
                )
            ]
        elif last_user == "own a task" and not started:
            blocks = [
                ToolUseContent(
                    ToolCall("bg-task", "run_background", {"command": self.command})
                )
            ]
            if self.mixed_child:
                blocks.append(
                    ToolUseContent(
                        ToolCall(
                            "grandchild",
                            "agent",
                            {
                                "prompt": "grandchild prompt",
                                "description": "collect mixed evidence",
                                "background": True,
                            },
                        )
                    )
                )
        elif last_user == "follow-up while task runs":
            self.follow_up_processed.set()
            blocks = [TextContent("follow-up handled")]
        elif gate is not None and output_read is not None:
            self.task_output_read.set()
            blocks = [TextContent(f"task result: {output_read}")]
        elif gate is not None and notification and killed:
            blocks = [TextContent("child stopped task and finished")]
        elif gate is not None and notification and noise_notification:
            self.noise_notification_processed.set()
            blocks = [TextContent("WAIT")]
        elif gate is not None and notification and self.action == "wait":
            task_id = re.search(r"task-[0-9a-f]+", self.gate_text)
            assert task_id is not None
            blocks = [
                ToolUseContent(
                    ToolCall("read-task", "task_output", {"task_id": task_id.group()})
                )
            ]
        elif gate is not None:
            self.gate_text = next(
                block.text for block in gate.content if isinstance(block, TextContent)
            )
            task_id = re.search(r"task-[0-9a-f]+", self.gate_text)
            if task_id is not None:
                self.gate_seen.set()
                if self.gate_delay:
                    try:
                        await await_or_fail(asyncio.Event().wait(), what="test await")
                    except asyncio.CancelledError:
                        self.gate_delay_cancelled.set()
                        raise
            if self.action == "kill":
                assert task_id is not None
                blocks = [
                    ToolUseContent(
                        ToolCall("kill-task", "task_kill", {"task_id": task_id.group()})
                    )
                ]
                if self.mixed_child:
                    handle = re.search(
                        r"([\w-]+(?::\d+)+): collect mixed evidence", self.gate_text
                    )
                    assert handle is not None
                    blocks.append(
                        ToolUseContent(
                            ToolCall(
                                "cancel-grandchild",
                                "agent_cancel",
                                {"handle": handle.group(1)},
                            )
                        )
                    )
            elif self.action == "handoff":
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "handoff-task",
                            "agent_handoff",
                            {
                                "reason": "CI can finish outside this worker.",
                                "outputs": "The task output remains in the child task archive.",
                            },
                        )
                    )
                ]
            else:
                blocks = [TextContent("WAIT")]
        elif started:
            if self.pause_before_gate:
                self.child_turn_paused.set()
                await await_or_fail(self.release_child_turn.wait(), what="test await")
            blocks = [TextContent("premature child answer")]
        else:
            blocks = [TextContent("root complete")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


async def _start_task_gate(
    tmp_path: Path,
    backend: CompletionBackend,
    *,
    owner: BackgroundAgentOwner | None = None,
) -> tuple[
    ConversationStore, AgentLoop, asyncio.Task[list[StreamEvent]], asyncio.Event
]:
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    completion_published = _record_completion_publication(loop)
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    return store, loop, run, completion_published


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_wait_outlives_default_bound_for_running_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    release = tmp_path / "release"
    command = f"{wait_for_path_command(release)} && echo task-evidence"
    backend = _TaskFinishGateBackend(command, gate_delay=True)
    store = ConversationStore(tmp_path / "session")
    owner = BackgroundAgentOwner(store, finish_gate_timeout=0.05)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    completion_published = _record_completion_publication(loop)
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )

    await await_or_fail(backend.task_started.wait(), what="test await")
    await await_or_fail(backend.gate_seen.wait(), what="test await")
    assert len(deadlines.started) == 1
    state, _configured_timeout = deadlines.started[0]
    deadlines.expire_model_bound(state)
    await await_or_fail(backend.gate_delay_cancelled.wait(), what="test await")
    release.touch()
    notification = await _completion_after_publication(store, completion_published)
    assert "task-evidence" in notification.data["text"]
    assert notification.data.get("killed_task_ids") is None
    await await_or_fail(backend.task_exited.wait(), what="test await")
    await await_or_fail(backend.task_output_read.wait(), what="test await")
    await await_or_fail(run, what="test await")
    await loop.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_task_with_pending_subagent_keeps_task_past_model_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    release = tmp_path / "release"
    command = f"{wait_for_path_command(release)} && echo task-evidence"
    backend = _TaskFinishGateBackend(command, mixed_child=True, gate_delay=True)
    store = ConversationStore(tmp_path / "session")
    owner = BackgroundAgentOwner(store, finish_gate_timeout=0.05)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    completion_published = _record_completion_publication(loop)
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )

    await await_or_fail(backend.task_started.wait(), what="test await")
    await await_or_fail(backend.gate_seen.wait(), what="test await")
    assert len(deadlines.started) == 1
    state, _configured_timeout = deadlines.started[0]
    deadlines.expire_model_bound(state)
    await await_or_fail(backend.gate_delay_cancelled.wait(), what="test await")
    release.touch()
    notification = await _completion_after_publication(store, completion_published)
    assert "task-evidence" in notification.data["text"]
    assert notification.data.get("killed_task_ids") is None
    await await_or_fail(backend.task_exited.wait(), what="test await")
    await await_or_fail(backend.task_output_read.wait(), what="test await")
    backend.release_grandchild.set()
    await await_or_fail(run, what="test await")
    await loop.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_turn_cap_does_not_kill_running_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    release = tmp_path / "release"
    command = f"{wait_for_path_command(release)} && echo task-evidence"
    backend = _TaskFinishGateBackend(command)
    store = ConversationStore(tmp_path / "session")
    owner = BackgroundAgentOwner(
        store,
        finish_gate_max_turns=2,
        finish_gate_timeout=5,
        finish_gate_task_timeout=5,
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    completion_published = _record_completion_publication(loop)
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )

    await await_or_fail(backend.task_started.wait(), what="test await")
    await await_or_fail(backend.gate_seen.wait(), what="test await")
    assert len(deadlines.started) == 1
    child_handle, marker = next(iter(store.agent_children().items()))
    child_path = Path(marker["child_session_path"])
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    for index in range(3):
        await owner.conversation_channel.produce_to(
            child_handle,
            pending_delivery_module.NotificationInput(
                "child_completion",
                child_store._agent_notification_data(
                    f"noise-{index}",
                    child_session_path=f"/tmp/noise-{index}",
                    description="noise notification",
                    status="completed",
                    text=f"noise notification {index}",
                ),
                dedupe_key=f"noise-{index}",
            ),
        )
        if index == 0:
            await await_or_fail(
                backend.noise_notification_processed.wait(), what="test await"
            )
        assert not [
            entry
            for entry in store.agent_notifications(pending_only=False)
            if entry.data.get("status") == "completed"
        ]

    release.touch()
    notification = await _completion_after_publication(store, completion_published)
    assert "task-evidence" in notification.data["text"]
    assert notification.data.get("killed_task_ids") is None
    await await_or_fail(backend.task_exited.wait(), what="test await")
    await await_or_fail(backend.task_output_read.wait(), what="test await")
    await await_or_fail(run, what="test await")
    await loop.close()


@pytest.mark.asyncio
@_finish_gate_hang_guard
async def test_finish_gate_kills_task_past_its_bound_and_keeps_waiting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    backend = _TaskFinishGateBackend(_python("import time; time.sleep(30)"))
    store = ConversationStore(tmp_path / "session")
    owner = BackgroundAgentOwner(store, finish_gate_timeout=0.02)
    owner.finish_gate_task_timeout = 0.05
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    completion_published = _record_completion_publication(loop)
    try:
        run = asyncio.create_task(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        )

        await asyncio.wait_for(backend.gate_seen.wait(), 10)
        state, _configured_timeout = deadlines.started[0]
        deadlines.expire(state)
        await asyncio.wait_for(run, 10)
        notification = await _completion_after_publication(store, completion_published)
        text = notification.data["text"]
        # the gate kills only the overdue task, records its exit, then finishes normally
        assert "background tasks killed on child completion" not in text
        assert notification.data.get("killed_task_ids") is None
        child_session = Path(notification.data["child_session_path"])
        child_store = ConversationStore(child_session.parent, session_id=child_session.name)
        try:
            task_exit = next(
                entry
                for entry in child_store.agent_notifications(pending_only=False)
                if entry.data.get("kind") == "task_exited"
            )
            assert task_exit.data["background_phase"] == "task_kill"
            assert "killed by the task safety bound" in task_exit.data["note"]
        finally:
            child_store.close()
    finally:
        await await_or_fail(loop.close(), what="agent loop close")
        for owned_store in owner.conversation_stores():
            owned_store.close()
        store.close()


@pytest.mark.asyncio
async def test_background_cleanup_keeps_store_close_visible_to_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleanup_entered = asyncio.Event()
    release_cleanup = asyncio.Event()
    original_cleanup = agent_runner_module.ChildApprovalPolicy.cleanup

    async def pause_cleanup(policy: ChildApprovalPolicy) -> None:
        cleanup_entered.set()
        await asyncio.wait_for(release_cleanup.wait(), 10)
        await original_cleanup(policy)

    monkeypatch.setattr(agent_runner_module.ChildApprovalPolicy, "cleanup", pause_cleanup)
    # The task must still run when the child ends its turn, or no finish gate opens.
    release = tmp_path / "release"
    backend = _TaskFinishGateBackend(f"{wait_for_path_command(release)} && echo done")
    store = ConversationStore(tmp_path / "session")
    owner = BackgroundAgentOwner(store)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
        approval_policy=ApprovalPolicy(
            store=store,
            always_allow={"agent", "run_background", "task_output"},
        ),
    )
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )

    owner_wait: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(backend.gate_seen.wait(), timeout=10)
        release.touch()
        await asyncio.wait_for(run, timeout=10)
        await asyncio.wait_for(cleanup_entered.wait(), timeout=10)
        owner_wait = asyncio.create_task(
            asyncio.wait_for(loop._background_owner.wait(), 10)
        )
        await asyncio.sleep(0)
        assert not owner_wait.done(), "owner wait returned before child store close"
        assert loop._background_owner._store_close_tasks
        release_cleanup.set()
        await asyncio.wait_for(owner_wait, timeout=10)
    finally:
        release.touch()
        release_cleanup.set()
        if owner_wait is not None:
            await asyncio.wait_for(
                asyncio.gather(owner_wait, return_exceptions=True), 10
            )
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_cancel_during_child_store_open_closes_the_opened_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_entered = threading.Event()
    release_open = threading.Event()
    opened: list[ConversationStore] = []

    class BlockingChildStore(ConversationStore):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)
            open_entered.set()
            assert release_open.wait(10)

    # test-contract: seam hold the child store open inside its worker thread
    monkeypatch.setattr(agent_runner_module, "ConversationStore", BlockingChildStore)
    backend = FakeBackend([ScriptedTurn(tool_calls=[_agent_call()])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    run = asyncio.create_task(_collect(loop.run_turn("start", origin=MessageOrigin.USER)))
    try:
        assert await await_or_fail(
            asyncio.to_thread(open_entered.wait, 10), what="child store open"
        )
        run.cancel()
        release_open.set()
        await await_or_fail(
            asyncio.gather(run, return_exceptions=True), what="canceled parent turn"
        )
        assert len(opened) == 1
        assert opened[0]._closed, "child store opened during cancellation leaked"
    finally:
        release_open.set()
        run.cancel()
        await await_or_fail(
            asyncio.gather(run, return_exceptions=True), what="parent turn cleanup"
        )
        await loop.close()
        for child_store in opened:
            child_store.close()
        store.close()


@pytest.mark.asyncio
async def test_foreground_child_close_finishes_before_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    close_finished = asyncio.Event()
    original_close = AgentLoop.close

    async def pause_child_close(
        child_loop: AgentLoop, **kwargs: object
    ) -> tuple[str, ...]:
        if child_loop.agent_instance_id is not None:
            close_started.set()
            await asyncio.wait_for(release_close.wait(), 10)
        result = await original_close(child_loop, **kwargs)
        if child_loop.agent_instance_id is not None:
            close_finished.set()
        return result

    monkeypatch.setattr(AgentLoop, "close", pause_child_close)
    child_started = asyncio.Event()

    class StartedBackend(FakeBackend):
        @owned_completion
        async def complete(
            self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
        ) -> AsyncIterator[StreamEvent]:
            async for event in super().complete(
                messages, tool_schemas, control=completion_control()
            ):
                if len(self.calls) == 2 and event.type is StreamEventType.MESSAGE_UPDATE:
                    child_started.set()
                yield event

    backend = StartedBackend(
        [ScriptedTurn(tool_calls=[_agent_call()]), ScriptedTurn([TextContent("slow")], delay=5)]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    run = asyncio.create_task(_collect(loop.run_turn("start", origin=MessageOrigin.USER)))
    try:
        await asyncio.wait_for(child_started.wait(), timeout=10)
        run.cancel()
        await asyncio.wait_for(close_started.wait(), timeout=10)
        run.cancel()
        release_close.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=10)
        assert close_finished.is_set(), "cancellation reached caller before child close"
    finally:
        release_close.set()
        await asyncio.wait_for(asyncio.gather(run, return_exceptions=True), 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_child_finish_gate_lists_task_and_wakes_on_exit(tmp_path: Path) -> None:
    release = tmp_path / "release"
    command = f"{wait_for_path_command(release)} && echo task-evidence"
    backend = _TaskFinishGateBackend(command)
    store, loop, run, completion_published = await _start_task_gate(
        tmp_path / "session", backend
    )

    await asyncio.wait_for(backend.gate_seen.wait(), timeout=10)
    assert "background tasks" in backend.gate_text
    assert "task-" in backend.gate_text
    assert not [
        entry
        for entry in store.agent_notifications(pending_only=False)
        if entry.data.get("status") == "completed"
    ]
    release.touch()

    await asyncio.wait_for(run, timeout=5)
    notification = await _completion_after_publication(store, completion_published)
    assert "task result:" in notification.data["text"]
    assert "task-evidence" in notification.data["text"]
    await loop.close()


@pytest.mark.asyncio
async def test_child_finish_gate_task_kill_path(tmp_path: Path) -> None:
    backend = _TaskFinishGateBackend(
        _python("import time; time.sleep(30)"), action="kill"
    )
    store, loop, run, completion_published = await _start_task_gate(tmp_path, backend)

    await asyncio.wait_for(run, timeout=5)
    notification = await _completion_after_publication(store, completion_published)
    assert notification.data["text"].startswith("child stopped task and finished")
    assert notification.data.get("killed_task_ids") is None
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cancel_mixed_child_and_task_terminal_result(
    tmp_path: Path,
) -> None:
    backend = _TaskFinishGateBackend(
        _python("import time; time.sleep(30)"), action="kill", mixed_child=True
    )
    store, loop, run, completion_published = await _start_task_gate(tmp_path, backend)

    await asyncio.wait_for(backend.grandchild_started.wait(), timeout=10)
    await asyncio.wait_for(run, timeout=10)
    notification = await _completion_after_publication(store, completion_published)
    assert "background sub-agents" in backend.gate_text
    assert "collect mixed evidence" in backend.gate_text
    assert "background tasks" in backend.gate_text
    assert "task-" in backend.gate_text
    assert notification.data["text"].startswith("child stopped task and finished")
    assert not store.agent_children()
    await loop.close()


@pytest.mark.asyncio
async def test_child_finish_gate_task_handoff_kills_task(tmp_path: Path) -> None:
    backend = _TaskFinishGateBackend(
        _python("import time; time.sleep(30)"), action="handoff"
    )
    store, loop, run, completion_published = await _start_task_gate(tmp_path, backend)

    await asyncio.wait_for(run, timeout=10)
    notification = await _completion_after_publication(store, completion_published)
    assert "Handed off running background work" in notification.data["text"]
    assert "CI can finish outside this worker." in notification.data["text"]
    assert "background tasks killed on child completion" in notification.data["text"]
    assert notification.data["killed_task_count"] == 1
    await loop.close()


@pytest.mark.asyncio
async def test_child_finish_gate_task_turn_bound_defers_to_task_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(
        store,
        finish_gate_max_turns=1,
        finish_gate_timeout=60,
        finish_gate_task_timeout=0.05,
    )
    backend = _TaskFinishGateBackend(_python("import time; time.sleep(30)"))
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )

    completion_published = _record_completion_publication(loop)
    run = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    # test-contract: complexity subprocess-backed finish-gate harness needs bounded waits
    await asyncio.wait_for(backend.gate_seen.wait(), timeout=10)
    state, _configured_timeout = deadlines.started[0]
    deadlines.expire(state)
    # test-contract: complexity subprocess-backed finish-gate harness needs bounded waits
    await asyncio.wait_for(run, timeout=10)
    notification = await _completion_after_publication(store, completion_published)
    assert backend.gate_seen.is_set()
    # the turn cap did not end the gate; the bound killed the task, then it finished
    assert "background tasks killed on child completion" not in notification.data["text"]
    assert notification.data.get("killed_task_ids") is None
    await loop.close()


@pytest.mark.asyncio
async def test_child_task_past_its_bound_is_killed_before_completion_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    # the finish gate kills a task that outlived its own bound with a notice that
    # names it; the child then completes with one clean receipt and no kill list.
    backend = _TaskOwningChildBackend(_python("import time; time.sleep(30)"))
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(
        store,
        finish_gate_max_turns=1,
        finish_gate_timeout=60,
        finish_gate_task_timeout=0.05,
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    events = []
    receipt_published = asyncio.Event()

    def collect_event(event: StreamEvent) -> None:
        events.append(event)
        if event.data.get("notification_id"):
            receipt_published.set()

    loop.set_background_event_sink(collect_event)
    try:
        run = asyncio.create_task(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        )
        await asyncio.wait_for(deadlines.started_event.wait(), 10)
        state, _configured_timeout = deadlines.started[0]
        deadlines.expire(state)
        events.extend(await asyncio.wait_for(run, timeout=10))
        await asyncio.wait_for(receipt_published.wait(), timeout=10)
        notifications = store.agent_notifications(pending_only=False)
        # test-contract: durability child completion persists one receipt.
        assert len(notifications) == 1
        notification = notifications[0]
        published = [
            event
            for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END
            and event.data.get("notification_id")
        ]
        # test-contract: durability child completion publishes one terminal event.
        assert len(published) == 1
        text = notification.data["text"]
        assert "background tasks killed on child completion" not in text
        stats_marker = " · error=false · canceled=false"
        assert text.count("error=") == 1
        assert text.count("canceled=") == 1
        assert text.count(stats_marker) == 1
        event = published[0]
        assert event.tool_result is not None
        assert event.tool_result.content.count("error=") == 1
        assert event.tool_result.content.count("canceled=") == 1
        assert notification.data.get("killed_task_ids") is None
        child_session = Path(notification.data["child_session_path"])
        child_store = ConversationStore(child_session.parent, session_id=child_session.name)
        lifecycle = child_store.agent_lifecycle()
        assert lifecycle is not None
        assert lifecycle["final_result"] == text
        task_exit = next(
            entry
            for entry in child_store.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "task_exited"
        )
        assert task_exit.data["background_phase"] == "task_kill"
        task_id = task_exit.data["task_id"]
        assert task_exit.data["note"].startswith(f"task {task_id} ("), task_exit.data["note"]
        assert "killed by the task safety bound: running" in task_exit.data["note"]
        child_store.close()
    finally:
        await await_or_fail(loop.close(), what="agent loop close")
        for owned_store in owner.conversation_stores():
            owned_store.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "secret"),
    [
        (
            _python("import time; time.sleep(30)")
            + " 'Authorization: Bearer auth-secret-123'",
            "auth-secret-123",
        ),
        (
            "TOKEN=token-secret-456 " + _python("import time; time.sleep(30)"),
            "token-secret-456",
        ),
        (
            _python("import time; time.sleep(30)") + " --password=password-secret-789",
            "password-secret-789",
        ),
        ("<'/tmp/password-secret' cat; sleep 30", "password-secret"),
        (
            "3<'url-user:url-pass@example.com' cat; sleep 30",
            "url-user:url-pass@example.com",
        ),
        (
            "<<'heredoc-secret' cat\nbody\nheredoc-secret\nsleep 30",
            "heredoc-secret",
        ),
    ],
    # Stable ids: the commands embed sys.executable, which differs per machine.
    ids=["bearer-arg", "env-token", "password-flag", "stdin-path", "fd-url", "heredoc"],
)
async def test_killed_task_receipt_never_contains_command_secrets(
    tmp_path: Path,
    command: str,
    secret: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingBackend(_TaskOwningChildBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            started = any(
                message.role is MessageRole.TOOL_RESULT
                and any(
                    isinstance(block, TextContent)
                    and "started background task" in block.text
                    for block in message.content
                )
                for message in messages
            )
            if started:
                raise CodexStreamError("permanent", code="model_not_found")
            async for event in super().complete(
                messages, tool_schemas, control=completion_control()
            ):
                yield event

    deadlines = _hold_finish_gate_task_deadlines(monkeypatch)
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store, finish_gate_max_turns=1)
    loop = AgentLoop(
        FailingBackend(command),
        store,
        max_turns=1,
        background_owner=owner,
        skill_catalog=SkillCatalog.empty(),
    )
    receipt_published = asyncio.Event()

    def collect_event(event: StreamEvent) -> None:
        if event.data.get("notification_id"):
            receipt_published.set()

    loop.set_background_event_sink(collect_event)
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(deadlines.started_event.wait(), 10)
    for state, _configured_timeout in deadlines.started:
        deadlines.expire(state)
    await asyncio.wait_for(receipt_published.wait(), timeout=10)
    await wait_background_owner(loop)
    notifications = store.agent_notifications(pending_only=False)
    # test-contract: durability secret filtering preserves one completion receipt.
    assert len(notifications) == 1
    notification = notifications[0]
    killed_task_ids = notification.data.get("killed_task_ids")
    assert isinstance(killed_task_ids, list) and len(killed_task_ids) == 1
    text = notification.data["text"]
    assert "background tasks killed on child completion" in text
    task_id = notification.data["killed_task_ids"][0]
    assert task_id in text
    assert secret not in text
    assert "background command" in text
    assert (
        "archive: " + str(loop.store.session_dir / "agents/1/background-output.archive")
        in text
    )
    assert "command unavailable" not in text
    await loop.close()


@pytest.mark.asyncio
async def test_child_task_exit_does_not_wake_root(tmp_path: Path) -> None:
    # S3: a child-owned task exit is appended to the child store and must never
    # wake the shared-owner root.
    root_store = ConversationStore(tmp_path, session_id="root")
    root = AgentLoop(
        FakeBackend([]), root_store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    woke: list[int] = []
    root.set_background_wake_callback(lambda: woke.append(1))
    child_store = ConversationStore(tmp_path, session_id="child")
    child = AgentLoop(
        FakeBackend([]),
        child_store,
        max_turns=1,
        agent_depth=1,
        background_owner=root._background_owner,
        agent_instance_id="child",
        skill_catalog=SkillCatalog.empty(),
    )
    task_id, _ = await child.tool_registry.background_tasks.start(
        _python("print('x')"), Path.cwd()
    )
    await asyncio.wait_for(
        child.tool_registry.background_tasks.wait(task_id), timeout=30
    )
    await asyncio.sleep(0.05)
    child_task_exits = [
        entry
        for entry in child_store.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "task_exited"
    ]
    assert len(child_task_exits) == 1
    assert child_task_exits[0].data["task_id"] == task_id
    assert woke == []
    assert [
        entry
        for entry in root_store.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "task_exited"
    ] == []
    await child.close()
    await root.close()


class _ChildConsumeBackend(CompletionBackend):
    """Emit a task_exited mid-turn, then acknowledge it on the notification turn."""

    def __init__(self, store: ConversationStore) -> None:
        self.store = store
        self.loop: AgentLoop | None = None
        self.saw_notification = False

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        is_notification = any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        )
        if is_notification:
            self.saw_notification = True
            blocks = [TextContent("acknowledged task exit")]
        else:
            assert self.loop is not None
            flow = await self.loop._ensure_step_delivery()
            await flow.produce(
                pending_delivery_module.NotificationInput(
                    "task_exit",
                    {
                        "origin": "notification",
                        "kind": "task_exited",
                        "task_id": "task-mid",
                        "headline": "sleep",
                        "exit_code": 0,
                        "output_tail": "",
                        "background_owner": "run_background",
                        "background_phase": "natural_exit",
                    },
                    dedupe_key="task-mid",
                )
            )
            blocks = [TextContent("did work")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.asyncio
async def test_child_consumes_pending_task_notification_before_completing(
    tmp_path: Path,
) -> None:
    # S3: a child that finds pending notifications at its own turn boundary runs
    # a notification turn to consume them before completing.
    root_store = ConversationStore(tmp_path, session_id="root")
    root = AgentLoop(
        FakeBackend([]), root_store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    child_store = ConversationStore(tmp_path, session_id="child")
    backend = _ChildConsumeBackend(child_store)
    child = AgentLoop(
        backend,
        child_store,
        max_turns=None,
        agent_depth=1,
        background_owner=root._background_owner,
        agent_instance_id="child",
        skill_catalog=SkillCatalog.empty(),
    )
    backend.loop = child
    await _collect(child.run_turn("do work", origin=MessageOrigin.USER))
    assert backend.saw_notification is True
    assert child_store.agent_notifications() == []
    assert any(
        message.metadata.get("zeta_event") == "agent_notifications"
        for message in branch_messages(child_store)
    )
    await child.close()
    await root.close()


class _RecordingBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        self.calls.append(list(messages))
        blocks = [TextContent("noted")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[0])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.asyncio
async def test_root_task_exit_wakes_idle_loop_into_notification_turn(
    tmp_path: Path,
) -> None:
    # S4: a root-owned task exit appends to the root store BEFORE the depth-aware
    # wake callback fires, waking the idle root into a notification turn whose
    # system message includes the task_exited entry.
    backend = _RecordingBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    order: list[bool] = []
    wake_task: asyncio.Task[None] | None = None
    wake_started = asyncio.Event()

    async def consume_wake() -> None:
        async for _ in loop.run_notification_turn():
            pass

    def wake() -> None:
        nonlocal wake_task
        order.append(
            bool(
                [
                    entry
                    for entry in store.agent_notifications()
                    if entry.data.get("kind") == "task_exited"
                ]
            )
        )
        if wake_task is None:
            wake_task = asyncio.create_task(consume_wake())
            wake_started.set()

    loop.set_background_wake_callback(wake)
    task_id, _ = await loop.tool_registry.background_tasks.start(
        _python("print('done')"), Path.cwd()
    )
    await asyncio.wait_for(
        loop.tool_registry.background_tasks.wait(task_id), timeout=30
    )
    await asyncio.wait_for(wake_started.wait(), timeout=10)
    assert wake_task is not None
    await asyncio.wait_for(wake_task, timeout=10)
    assert order and order[0] is True
    notif_message = next(
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "agent_notifications"
    )
    text = notif_message.content[0].text
    assert "task_exited" in text
    assert task_id in text
    await loop.close()


# Agent cwd behavior tests ported from the split PR.


def _last_user_prompt(messages: Sequence[Message]) -> str:
    for message in reversed(messages):
        if message.role is MessageRole.USER:
            for block in message.content:
                if isinstance(block, TextContent):
                    return block.text
    return ""


def _pending_tool_result(messages: Sequence[Message]) -> Message | None:
    for message in reversed(messages):
        if message.role is MessageRole.TOOL_RESULT:
            return message
        if message.role is MessageRole.USER:
            return None
    return None


class ChildCwdBackend(OfflineBackend):
    """Drive one child (and optionally a grandchild) that runs a single tool.

    The child inherits the parent's backend, so one instance serves the parent
    turn, the child turns, and any grandchild turns; branches key off the last
    user prompt each turn saw.
    """

    def __init__(
        self,
        *,
        child_arguments: dict[str, object],
        child_tool_call: ToolCall | None = None,
        grandchild_arguments: dict[str, object] | None = None,
        grandchild_tool_call: ToolCall | None = None,
    ) -> None:
        self.child_arguments = child_arguments
        self.child_tool_call = child_tool_call
        self.grandchild_arguments = grandchild_arguments
        self.grandchild_tool_call = grandchild_tool_call

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = _last_user_prompt(messages)
        pending = _pending_tool_result(messages)
        child_prompt = self.child_arguments["prompt"]
        grandchild_prompt = (
            self.grandchild_arguments["prompt"]
            if self.grandchild_arguments is not None
            else None
        )
        if last_user == "start":
            blocks = [
                ToolUseContent(ToolCall("child-1", "agent", dict(self.child_arguments)))
            ]
        elif grandchild_prompt is not None and last_user == grandchild_prompt:
            if pending is None and self.grandchild_tool_call is not None:
                blocks = [ToolUseContent(self.grandchild_tool_call)]
            else:
                blocks = [TextContent("grandchild done")]
        elif last_user == child_prompt:
            if pending is not None:
                blocks = [TextContent("child done")]
            elif self.grandchild_arguments is not None:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "grandchild-1", "agent", dict(self.grandchild_arguments)
                        )
                    )
                ]
            elif self.child_tool_call is not None:
                blocks = [ToolUseContent(self.child_tool_call)]
            else:
                blocks = [TextContent("child done")]
        else:
            blocks = [TextContent("done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


def _first_tool_result(store: ConversationStore) -> ToolResult:
    return next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )


@pytest.mark.asyncio
async def test_first_turn_mcp_setup_does_not_recreate_removed_shell_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_cwd = tmp_path / "removed-cwd"
    session_cwd.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=session_cwd)
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("removed-cwd", "bash", {"command": "pwd"})]
            ),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    probe_entered = threading.Event()
    loop_ready = threading.Event()
    release_probe = threading.Event()
    ready_before_release = False
    original_is_dir = Path.is_dir

    def held_is_dir(path: Path) -> bool:
        if path == session_cwd:
            probe_entered.set()
            assert release_probe.wait(10)
        return original_is_dir(path)

    event_loop = asyncio.get_running_loop()

    def check_loop_readiness() -> None:
        nonlocal ready_before_release
        assert probe_entered.wait(10)
        event_loop.call_soon_threadsafe(loop_ready.set)
        ready_before_release = loop_ready.wait(1)
        release_probe.set()

    monkeypatch.setattr(Path, "is_dir", held_is_dir)
    readiness_thread = threading.Thread(target=check_loop_readiness)
    readiness_thread.start()
    try:
        session_cwd.rmdir()
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.to_thread(readiness_thread.join, 10)

        assert ready_before_release
        result = _first_tool_result(store)
        assert result.is_error is False
        assert result.structured_content["stdout"].strip() == str(tmp_path)
        assert not session_cwd.exists()
    finally:
        release_probe.set()
        await asyncio.to_thread(readiness_thread.join, 10)
        await loop.close()


@pytest.mark.asyncio
async def test_child_cwd_replacement_fails_closed_for_all_tools(
    tmp_path: Path,
) -> None:
    parent_cwd = tmp_path / "parent"
    child_cwd = tmp_path / "child"
    parent_cwd.mkdir()
    child_cwd.mkdir()
    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    parent_registry = ToolRegistry(parent_cwd, skill_catalog=SkillCatalog.empty())
    child_registry = parent_registry.clone_for_session(child_store, cwd=child_cwd)

    child_cwd.rename(tmp_path / "child-original")
    child_cwd.mkdir()

    calls = (
        ToolCall("replaced-read", "read", {"path": "target.txt"}),
        ToolCall(
            "replaced-write",
            "write",
            {"path": "target.txt", "content": "replacement"},
        ),
        ToolCall("replaced-bash", "bash", {"command": "touch bash-marker"}),
        ToolCall(
            "replaced-background",
            "run_background",
            {"command": "touch background-marker"},
        ),
    )
    for call in calls:
        result = await child_registry.execute(call)
        assert result["isError"] is True
        assert "session cwd was replaced" in result["content"][0]["text"]

    fake_loop = SimpleNamespace(
        store=parent_store,
        context_assembler=SimpleNamespace(system_prompt="parent prompt"),
        active_home=str(tmp_path / "home"),
        tool_registry=parent_registry,
        root_project_id=None,
    )
    with pytest.raises(ValueError, match="session cwd was replaced"):
        _child_base_system_prompt(fake_loop, str(child_cwd), child_registry)

    assert not (child_cwd / "target.txt").exists()
    assert not (child_cwd / "bash-marker").exists()
    assert not (child_cwd / "background-marker").exists()
    await child_registry.close()
    await parent_registry.close()


@pytest.mark.asyncio
async def test_agent_cwd_sets_child_bash_session_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "worktree child",
            "cwd": str(worktree),
        },
        child_tool_call=ToolCall(
            "child-bash", "bash", {"command": "touch bash_marker"}
        ),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop_thread = threading.get_ident()
    discovery_threads: list[int] = []
    real_discover = child_context_module.discover_project

    def discover_project(*args: object, **kwargs: object):
        discovery_threads.append(threading.get_ident())
        return real_discover(*args, **kwargs)

    monkeypatch.setattr(child_context_module, "discover_project", discover_project)

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert discovery_threads and loop_thread not in discovery_threads
    assert (worktree / "bash_marker").exists()
    assert not (parent_dir / "bash_marker").exists()
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cwd_relative_paths_resolve_in_child_cwd(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "worktree child",
            "cwd": str(worktree),
        },
        child_tool_call=ToolCall(
            "child-write",
            "write",
            {"path": "notes.txt", "content": "from child"},
        ),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert (worktree / "notes.txt").read_text(encoding="utf-8") == "from child"
    assert not (parent_dir / "notes.txt").exists()
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cwd_rejects_missing_directory(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    missing = tmp_path / "does-not-exist"
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "worktree child",
            "cwd": str(missing),
        },
        child_tool_call=ToolCall("child-bash", "bash", {"command": "true"}),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    result = _first_tool_result(store)
    assert result.is_error is True
    assert "existing directory" in result.content
    assert str(missing) in result.content
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cwd_defaults_to_parent_cwd(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={"prompt": "child-work", "description": "inherit child"},
        child_tool_call=ToolCall(
            "child-bash", "bash", {"command": "touch default_marker"}
        ),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert (parent_dir / "default_marker").exists()
    await loop.close()


@pytest.mark.asyncio
async def test_grandchild_inherits_child_cwd(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "worktree child",
            "cwd": str(worktree),
        },
        grandchild_arguments={
            "prompt": "gc-work",
            "description": "grandchild",
        },
        grandchild_tool_call=ToolCall(
            "gc-bash", "bash", {"command": "touch gc_marker"}
        ),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert (worktree / "gc_marker").exists()
    assert not (parent_dir / "gc_marker").exists()
    await loop.close()


class ChildToolSequenceBackend(OfflineBackend):
    """Drive one child that issues a fixed sequence of tool calls, one per turn."""

    def __init__(
        self,
        *,
        child_arguments: dict[str, object],
        child_tool_calls: Sequence[ToolCall],
    ) -> None:
        self.child_arguments = child_arguments
        self.child_tool_calls = list(child_tool_calls)
        self.child_prompt = child_arguments["prompt"]

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = _last_user_prompt(messages)
        if last_user == "start":
            blocks = [
                ToolUseContent(ToolCall("child-1", "agent", dict(self.child_arguments)))
            ]
        elif last_user == self.child_prompt:
            done = sum(
                1 for message in messages if message.role is MessageRole.TOOL_RESULT
            )
            if done < len(self.child_tool_calls):
                blocks = [ToolUseContent(self.child_tool_calls[done])]
            else:
                blocks = [TextContent("child done")]
        else:
            blocks = [TextContent("done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


def _child_store_for(
    store: ConversationStore, session_id: str = "1"
) -> ConversationStore:
    return ConversationStore(store.session_dir / "agents", session_id=session_id)


@pytest.mark.asyncio
async def test_agent_cwd_relative_to_parent_bash_cwd(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    (parent_dir / "sub" / "worktree").mkdir(parents=True)
    (parent_dir / "worktree").mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "relative cwd child",
            "cwd": "worktree",
        },
        child_tool_call=ToolCall(
            "child-bash", "bash", {"command": "touch relative_marker"}
        ),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    try:
        changed = await loop.tool_registry.execute(
            ToolCall("cd", "bash", {"command": "cd sub"})
        )
        assert changed["structuredContent"]["cwd_after"] == str(parent_dir / "sub")
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

        assert (parent_dir / "sub" / "worktree" / "relative_marker").exists()
        assert not (parent_dir / "worktree" / "relative_marker").exists()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_child_without_cwd_edits_after_cd(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    sub = parent_dir / "sub"
    sub.mkdir(parents=True)
    (parent_dir / "data.txt").write_text("original in primary")
    (sub / "data.txt").write_text("original in sub")
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildToolSequenceBackend(
        child_arguments={"prompt": "child-work", "description": "edit after cd"},
        child_tool_calls=[
            ToolCall("cd", "bash", {"command": "cd sub"}),
            ToolCall(
                "edit", "edit",
                {"path": "data.txt", "old_string": "original", "new_string": "edited"},
            ),
        ],
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

        assert (sub / "data.txt").read_text() == "edited in sub"
        assert (parent_dir / "data.txt").read_text() == "original in primary"
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_cwd_applies_to_read_and_edit(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / "data.txt").write_text("OLD-CONTENT", encoding="utf-8")
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildToolSequenceBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "read/edit child",
            "cwd": str(worktree),
        },
        child_tool_calls=[
            ToolCall("child-read", "read", {"path": "data.txt"}),
            ToolCall(
                "child-edit",
                "edit",
                {
                    "path": "data.txt",
                    "old_string": "OLD-CONTENT",
                    "new_string": "NEW-CONTENT",
                },
            ),
        ],
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_messages = branch_messages(_child_store_for(store))
    results = {
        message.tool_result.tool_call_id: message.tool_result
        for message in child_messages
        if message.tool_result is not None
    }
    assert not results["child-read"].is_error
    assert "OLD-CONTENT" in results["child-read"].content
    assert not results["child-edit"].is_error
    assert (worktree / "data.txt").read_text(encoding="utf-8") == "NEW-CONTENT"
    assert not (parent_dir / "data.txt").exists()
    await loop.close()


class ChildRunBackgroundBackend(OfflineBackend):
    """Drive a child that starts a run_background task, then reads its output.

    Using task_output before the child finishes keeps the assertion off the
    child-teardown race: the file exists by the time the child replies.
    """

    def __init__(
        self,
        *,
        cwd: str,
        command: str,
        background_child: bool = False,
    ) -> None:
        self.cwd = cwd
        self.command = command
        self.background_child = background_child
        self.child_prompt = "child-work"
        self.task_output_requested = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = _last_user_prompt(messages)
        if last_user == "start":
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "child-1",
                        "agent",
                        {
                            "prompt": self.child_prompt,
                            "description": "run_background child",
                            "cwd": self.cwd,
                            "background": self.background_child,
                        },
                    )
                )
            ]
        elif last_user == self.child_prompt:
            results = {
                message.tool_result.tool_call_id: message.tool_result
                for message in messages
                if message.tool_result is not None
            }
            if "child-bg" not in results:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "child-bg", "run_background", {"command": self.command}
                        )
                    )
                ]
            elif "child-wait" not in results:
                task_id = re.search(
                    r"task-[0-9a-f]+", results["child-bg"].content
                ).group(0)
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "child-wait",
                            "task_output",
                            {"task_id": task_id},
                        )
                    )
                ]
                self.task_output_requested.set()
            else:
                blocks = [TextContent("child done")]
        else:
            blocks = [TextContent("done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.asyncio
async def test_agent_cwd_applies_to_child_run_background(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildRunBackgroundBackend(cwd=str(worktree), command="touch bg_marker")
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    assert (worktree / "bg_marker").exists()
    assert not (parent_dir / "bg_marker").exists()
    await loop.close()


@pytest.mark.asyncio
async def test_parent_abort_cancels_child_waiting_on_task_output_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    abort_errors: list[BaseException] = []
    child_abort_calls = 0
    child_registry: ToolRegistry | None = None
    child_execute_entered = asyncio.Event()
    release_child_execute = asyncio.Event()
    child_abort_signaled = asyncio.Event()
    child_abort_entered = asyncio.Event()
    original_execute = ToolRegistry.execute
    original_abort = ToolRegistry.abort
    original_abort_approval = ToolRegistry.abort_approval

    async def pause_child_before_execute(
        registry: ToolRegistry,
        tool_call: ToolCall,
        **kwargs: object,
    ) -> dict[str, object]:
        nonlocal child_registry
        if tool_call.name == "task_output":
            assert isinstance(registry.approval_policy, ChildApprovalPolicy)
            child_registry = registry
            child_execute_entered.set()
            await asyncio.wait_for(release_child_execute.wait(), timeout=10)
        return await original_execute(registry, tool_call, **kwargs)

    def observe_child_abort(registry: ToolRegistry) -> None:
        if registry is child_registry:
            child_abort_signaled.set()
        original_abort(registry)

    async def record_child_abort_error(
        registry: ToolRegistry,
        tool_call: ToolCall,
    ) -> ApprovalDecision | None:
        nonlocal child_abort_calls
        is_child = registry is child_registry
        if is_child:
            child_abort_calls += 1
            child_abort_entered.set()
        try:
            return await original_abort_approval(registry, tool_call)
        except BaseException as exc:
            if is_child:
                abort_errors.append(exc)
            raise

    monkeypatch.setattr(ToolRegistry, "execute", pause_child_before_execute)
    # test-contract: seam observe the child abort signal before releasing its tool.
    monkeypatch.setattr(ToolRegistry, "abort", observe_child_abort)
    monkeypatch.setattr(ToolRegistry, "abort_approval", record_child_abort_error)
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=worktree)
    backend = ChildRunBackgroundBackend(
        cwd=str(worktree),
        command=_python("import time; time.sleep(30)"),
        background_child=True,
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        approval_policy=ApprovalPolicy(
            store=store,
            always_allow={"agent", "run_background", "task_output"},
        ),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(child_execute_entered.wait(), timeout=10)
    child_store = _child_store_for(store)
    assert any(
        message.role is MessageRole.ASSISTANT
        and any(
            isinstance(block, ToolUseContent) and block.tool_call.name == "task_output"
            for block in message.content
        )
        for message in branch_messages(child_store)
    )

    try:
        loop.abort()
        await asyncio.wait_for(child_abort_signaled.wait(), timeout=10)
        release_child_execute.set()
        await asyncio.wait_for(child_abort_entered.wait(), timeout=10)
        assert child_abort_calls > 0
        assert abort_errors == []
        await wait_background_owner(loop)
        notification = store.agent_notifications(pending_only=False)[-1]
        assert notification.data["status"] == "canceled"

        assert notification.data["killed_task_count"] == 1
        assert "abort_or_winner" not in notification.data["text"]
        refreshed_child = ConversationStore(
            child_store.root_dir,
            session_id=child_store.session_id,
        )
        try:
            lifecycle = refreshed_child.agent_lifecycle()
            assert lifecycle["state"] == "canceled"
            # the canceled lifecycle keeps the receipt the parent saw, not the cancel marker's text
            assert {key: lifecycle.get(key) for key in (
                "final_result", "final_result_is_receipt", "turns_used",
                "killed_task_ids", "killed_task_count",
            )} == {
                "final_result": notification.data["text"],
                "final_result_is_receipt": True,
                "turns_used": notification.data["stats"]["turns_used"],
                "killed_task_ids": notification.data["killed_task_ids"],
                "killed_task_count": 1,
            }
            assert lifecycle["turns_used"] > 0
        finally:
            refreshed_child.close()
    finally:
        release_child_execute.set()
        await loop.close()


@pytest.mark.asyncio
async def test_child_generator_close_after_allowed_edit_does_not_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target.txt"
    target.write_text("before", encoding="utf-8")
    parent_store = ConversationStore(tmp_path / "parent", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store, always_allow={"edit"})
    child_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "edit child",
        "child-edit",
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_approval_policy(child_policy)
    abort_errors: list[BaseException] = []
    original_abort_approval = registry.abort_approval

    async def record_abort_error(tool_call: ToolCall) -> ApprovalDecision | None:
        try:
            return await original_abort_approval(tool_call)
        except BaseException as exc:
            abort_errors.append(exc)
            raise

    monkeypatch.setattr(registry, "abort_approval", record_abort_error)
    call = ToolCall(
        "child-edit-call",
        "edit",
        {"path": str(target), "old_string": "before", "new_string": "after"},
    )
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=[call])]),
        child_store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    turn = loop.run_turn("edit the file", origin=MessageOrigin.USER)

    async for event in turn:
        if (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_result is not None
            and event.tool_result.tool_call_id == call.id
        ):
            break
    await turn.aclose()

    assert target.read_text(encoding="utf-8") == "after"
    results = [
        message.tool_result
        for message in branch_messages(child_store)
        if message.tool_result is not None
        and message.tool_result.tool_call_id == call.id
    ]
    assert len(results) == 1
    assert results[0].is_error is False
    assert abort_errors == []
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cwd_with_explore_preset(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / "only.txt").write_text("EXPLORE-CWD-CONTENT", encoding="utf-8")
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildToolSequenceBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "explore child",
            "agent_type": "explore",
            "cwd": str(worktree),
        },
        child_tool_calls=[ToolCall("child-read", "read", {"path": "only.txt"})],
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_messages = branch_messages(_child_store_for(store))
    read_result = next(
        message.tool_result
        for message in child_messages
        if message.tool_result is not None
        and message.tool_result.tool_call_id == "child-read"
    )
    assert not read_result.is_error
    assert "EXPLORE-CWD-CONTENT" in read_result.content
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cwd_rejects_symlinked_directory(tmp_path: Path) -> None:
    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = ChildCwdBackend(
        child_arguments={
            "prompt": "child-work",
            "description": "symlink child",
            "cwd": str(link),
        },
        child_tool_call=ToolCall("child-bash", "bash", {"command": "true"}),
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    result = _first_tool_result(store)
    assert result.is_error is True
    assert "symlink" in result.content
    await loop.close()


@pytest.mark.asyncio
async def test_agent_cwd_uses_child_worktree_agents_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child with an explicit cwd walks AGENTS.md from that cwd, not the parent's."""

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "AGENTS.md").write_text("HOME-IDENTITY-MARKER", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))

    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    (parent_dir / "AGENTS.md").write_text(
        "PARENT-RULE-repo-specific-content", encoding="utf-8"
    )
    child_dir = tmp_path / "worktree"
    child_dir.mkdir()
    (child_dir / "AGENTS.md").write_text(
        "CHILD-RULE-repo-specific-content", encoding="utf-8"
    )

    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "child-1",
                        "agent",
                        {
                            "prompt": "child-work",
                            "description": "worktree child",
                            "cwd": str(child_dir),
                        },
                    )
                ]
            ),
            ScriptedTurn([TextContent("child done")]),
        ]
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        system_prompt="PARENT-RULE-repo-specific-content",
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_system = backend.calls[1][0][0]
    system_text = " ".join(
        block.text for block in child_system.content if isinstance(block, TextContent)
    )
    assert "CHILD-RULE-repo-specific-content" in system_text
    assert "PARENT-RULE-repo-specific-content" not in system_text
    assert "HOME-IDENTITY-MARKER" in system_text
    await loop.close()


@pytest.mark.asyncio
async def test_child_cwd_context_uses_active_home_and_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit-cwd children use the loop's active home and skill catalog."""

    ambient_home = tmp_path / "ambient-home"
    ambient_home.mkdir(mode=0o700)
    (ambient_home / "AGENTS.md").write_text("AMBIENT-HOME-IDENTITY", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(ambient_home))

    custom_home = tmp_path / "custom-home"
    custom_home.mkdir(mode=0o700)
    (custom_home / "AGENTS.md").write_text("CUSTOM-HOME-IDENTITY", encoding="utf-8")
    skill_path = tmp_path / "expected-skill.md"
    skill_path.write_text("skill body", encoding="utf-8")
    catalog = SkillCatalog(
        (
            SkillMeta(
                "expected-skill",
                "EXPECTED-SKILL-DESCRIPTION",
                ["expected"],
                skill_path,
            ),
        )
    )

    parent_dir = tmp_path / "primary"
    parent_dir.mkdir()
    (parent_dir / "AGENTS.md").write_text(
        "PARENT-RULE-repo-specific-content", encoding="utf-8"
    )
    child_dir = tmp_path / "worktree"
    child_dir.mkdir()
    (child_dir / "AGENTS.md").write_text(
        "CHILD-RULE-repo-specific-content", encoding="utf-8"
    )

    store = ConversationStore(tmp_path / "sessions", cwd=parent_dir)
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "child-1",
                        "agent",
                        {
                            "prompt": "child-work",
                            "description": "worktree child",
                            "cwd": str(child_dir),
                        },
                    )
                ]
            ),
            ScriptedTurn([TextContent("child done")]),
        ]
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        system_prompt="PARENT-RULE-repo-specific-content",
        skill_catalog=catalog,
    )
    loop.set_mcp_scope(home=custom_home, project_dir=parent_dir)
    assert loop.active_home == str(custom_home)

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_system = backend.calls[1][0][0]
    system_text = " ".join(
        block.text for block in child_system.content if isinstance(block, TextContent)
    )
    assert "CHILD-RULE-repo-specific-content" in system_text
    assert "PARENT-RULE-repo-specific-content" not in system_text
    assert "CUSTOM-HOME-IDENTITY" in system_text
    assert "AMBIENT-HOME-IDENTITY" not in system_text
    assert "- expected-skill: EXPECTED-SKILL-DESCRIPTION" in system_text
    await loop.close()


def test_agent_status_text_shows_cwd() -> None:
    from zeta.tools.agent import _status_response

    base_row: dict[str, object] = {
        "state": "running",
        "started_at": "2024-01-01T00:00:00+00:00",
        "finished_at": "",
        "elapsed": 1.0,
        "turns_used": 1,
        "tool_calls": 1,
        "current_step": "thinking",
        "depth": 1,
        "agent_type": "general",
        "description": "child",
    }
    with_cwd = {**base_row, "handle": "sess:1", "cwd": "/tmp/worktree"}
    without_cwd = {**base_row, "handle": "sess:2", "cwd": ""}

    shown = _status_response(
        [with_cwd],
        offset=0,
        total=1,
        truncated=False,
        next_offset=None,
        finished_omitted=0,
    )
    assert "cwd: /tmp/worktree" in shown["content"][0]["text"]

    hidden = _status_response(
        [without_cwd],
        offset=0,
        total=1,
        truncated=False,
        next_offset=None,
        finished_omitted=0,
    )
    assert "cwd:" not in hidden["content"][0]["text"]


def test_child_startup_runs_one_git_discovery_in_repo_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import project_context
    from zeta.project_registry import ProjectRegistry
    from zeta.runtime.project_registry_state import ProjectRegistryState

    home = tmp_path / "zeta-home"
    root = tmp_path / "repo"
    child_cwd = root / "src"
    child_cwd.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("repo", "test", root)
    real_run = subprocess.run
    commands: list[list[str]] = []

    def count_git(command: list[str], *args: object, **kwargs: object):
        commands.append(command)
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(project_context.subprocess, "run", count_git)
    loop = SimpleNamespace(
        store=SimpleNamespace(cwd=root),
        context_assembler=SimpleNamespace(system_prompt="parent"),
        active_home=str(home),
        tool_registry=SimpleNamespace(
            skill_catalog=SkillCatalog.empty(),
            project_registry_state=ProjectRegistryState(registry),
        ),
        root_project_id=project.project_id,
        project_registry=registry,
    )

    _child_base_system_prompt(loop, str(child_cwd))

    assert len(commands) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ignored_project", ["project-a", "project-b"])
async def test_child_agent_with_other_project_cwd_loads_its_own_project_file(
    tmp_path: Path,
    ignored_project: str,
) -> None:
    from zeta.project_registry import ProjectRegistry

    home = tmp_path / "zeta-home"
    parent_cwd = tmp_path / "project-a"
    child_cwd = tmp_path / "project-b"
    parent_cwd.mkdir()
    child_cwd.mkdir()
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    parent_project = await asyncio.to_thread(
        registry.create_project, "project-a", "test", parent_cwd
    )
    child_project = await asyncio.to_thread(
        registry.create_project, "project-b", "test", child_cwd
    )
    (home / "projects" / parent_project.project_id / "AGENTS.md").write_text(
        "PARENT-PRIVATE-MARKER", encoding="utf-8"
    )
    (home / "projects" / child_project.project_id / "AGENTS.md").write_text(
        "CHILD-PRIVATE-MARKER", encoding="utf-8"
    )
    parent_memory = home / "projects" / parent_project.project_id / "memory"
    (parent_memory / "brief.md").write_text("HEALTHY-PARENT-MEMORY", encoding="utf-8")
    (parent_memory / "state.md").write_bytes(b"MALFORMED-\xff-MEMORY")
    (child_cwd / "AGENTS.md").write_text("CHILD-REPO-MARKER", encoding="utf-8")
    _ignore_repo_agents = ignored_project == "project-a"
    ignored_id = (
        parent_project.project_id if _ignore_repo_agents else child_project.project_id
    )
    for project in (parent_project, child_project):
        record = json.loads(
            (home / "projects" / project.project_id / "project.json").read_text(
                encoding="utf-8"
            )
        )
        record["repo_agents"] = "include"
        record_path = home / "projects" / project.project_id / "project.json"
        record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        record_path.chmod(0o600)
    record = json.loads(
        (home / "projects" / ignored_id / "project.json").read_text(encoding="utf-8")
    )
    record["repo_agents"] = "ignore"
    ignored_record = home / "projects" / ignored_id / "project.json"
    ignored_record.write_text(json.dumps(record) + "\n", encoding="utf-8")
    ignored_record.chmod(0o600)
    store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    tools = ToolRegistry(
        parent_cwd,
        project_id=parent_project.project_id,
        project_registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )

    class RecordingBackgroundBackend(BackgroundBackend):
        def __init__(self, calls: Sequence[ToolCall]) -> None:
            super().__init__(calls)
            self.recorded: list[list[Message]] = []

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            self.recorded.append(list(messages))
            async for event in super().complete(
                messages, tool_schemas, control=completion_control()
            ):
                yield event

    backend = RecordingBackgroundBackend(
        [
            ToolCall(
                "child-1",
                "agent",
                {
                    "prompt": "inspect the task",
                    "description": "other project child",
                    "cwd": str(child_cwd),
                    "background": True,
                },
            )
        ]
    )
    loop = AgentLoop(
        backend,
        store,
        registry=tools,
        max_turns=1,
        system_prompt="parent prompt",
        skill_catalog=SkillCatalog.empty(),
        root_project_id=parent_project.project_id,
        project_registry=registry,
    )
    loop.set_mcp_scope(home=home, project_dir=parent_cwd)

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    child_loops = getattr(loop._background_owner, "project_context_loops", {})
    assert child_loops, "spawned child did not publish its project-context state"
    child_loop = next(iter(child_loops.values()))
    assert child_loop.project_context_health is not None
    assert child_loop.project_context_health.code == "malformed_memory"

    child_system = backend.recorded[1][0]
    system_text = " ".join(
        block.text for block in child_system.content if isinstance(block, TextContent)
    )
    assert "CHILD-PRIVATE-MARKER" in system_text
    assert "HEALTHY-PARENT-MEMORY" in system_text
    assert "MALFORMED" not in system_text
    assert "PARENT-PRIVATE-MARKER" not in system_text
    from zeta.core.project_context import load_project_context

    cwd_project = await asyncio.to_thread(
        registry.show_project, child_project.project_id
    )
    context = await asyncio.to_thread(
        load_project_context,
        cwd=child_cwd,
        repo_root=child_cwd,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        session_project=parent_project,
        cwd_project=cwd_project,
        inbox_enabled=False,
        registry=registry,
    )
    assert any("repository AGENTS.md" in notice for notice in context.notices) is (
        ignored_project == "project-b"
    )
    backend.release_child.set()
    await loop.close()


@pytest.mark.asyncio
async def test_same_cwd_child_starts_with_owned_project_memory(
    tmp_path: Path,
) -> None:
    from zeta.core.project_context import load_project_context
    from zeta.project_registry import ProjectRegistry

    home = tmp_path / "zeta-home"
    workspace = tmp_path / "project"
    workspace.mkdir()
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = await asyncio.to_thread(registry.find_or_create_for_directory, workspace)
    await asyncio.to_thread(
        registry._replace_entry_kind, project.project_id, "state", "PROJECT MEMORY"
    )
    context = await asyncio.to_thread(
        load_project_context,
        cwd=workspace,
        repo_root=workspace,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        session_project=project,
        cwd_project=project,
        inbox_enabled=False,
        registry=registry,
    )
    assert "project_memory" in context.prompt_components
    store = ConversationStore(tmp_path / "sessions", cwd=workspace)
    tools = ToolRegistry(
        workspace,
        project_id=project.project_id,
        project_registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )
    backend = BackgroundBackend(
        [
            ToolCall(
                "child-1",
                "agent",
                {
                    "prompt": "inspect the task",
                    "description": "same project child",
                    "background": True,
                },
            )
        ]
    )
    loop = AgentLoop(
        backend,
        store,
        registry=tools,
        max_turns=1,
        runtime_prompt=RuntimePrompt(
            context.system_prompt,
            context.prompt_components,
        ),
        skill_catalog=SkillCatalog.empty(),
        root_project_id=project.project_id,
        project_registry=registry,
    )
    loop.set_mcp_scope(home=home, project_dir=workspace)
    loop._runtime_prompt = RuntimePrompt(
        context.system_prompt, context.prompt_components
    )

    try:
        events = await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        result = next(
            event.tool_result.content
            for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_result is not None
            and event.tool_result.tool_call_id == "child-1"
        )
        assert "agent error" not in result
        await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    finally:
        backend.release_child.set()
        await loop.close()


@pytest.mark.asyncio
async def test_child_cwd_inherits_parent_project_memory_and_tools(
    tmp_path: Path,
) -> None:
    from zeta.project_registry import ProjectRegistry
    from zeta.runtime.project_registry_state import ProjectRegistryState

    parent_cwd = tmp_path / "project-a"
    child_cwd = tmp_path / "project-b"
    parent_cwd.mkdir()
    child_cwd.mkdir()
    home = tmp_path / "zeta-home"
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project_a = await asyncio.to_thread(
        registry.find_or_create_for_directory, parent_cwd
    )
    project_b = await asyncio.to_thread(
        registry.find_or_create_for_directory, child_cwd
    )
    await asyncio.to_thread(
        registry._replace_entry_kind,
        project_a.project_id,
        "state",
        "PROJECT A MEMORY",
    )
    await asyncio.to_thread(
        registry._replace_entry_kind,
        project_b.project_id,
        "state",
        "PROJECT B MEMORY",
    )
    (child_cwd / "AGENTS.md").write_text("CHILD CWD INSTRUCTIONS")

    parent_store = ConversationStore(tmp_path / "sessions", cwd=parent_cwd)
    parent_tools = ToolRegistry(
        parent_cwd,
        project_id=project_a.project_id,
        project_registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )
    parent_tools.project_registry_state = ProjectRegistryState(registry)
    child_store = ConversationStore(tmp_path / "children", cwd=child_cwd)
    child_tools = parent_tools.clone_for_session(child_store, cwd=child_cwd)
    loop = SimpleNamespace(
        store=parent_store,
        context_assembler=SimpleNamespace(system_prompt="parent prompt"),
        active_home=str(home),
        tool_registry=parent_tools,
        root_project_id=project_a.project_id,
        project_registry=registry,
    )

    child_context = await asyncio.to_thread(
        _child_base_system_prompt, loop, str(child_cwd), child_tools
    )
    prompt = child_context.system_prompt

    assert "PROJECT A MEMORY" in prompt
    assert "PROJECT B MEMORY" not in prompt
    assert "CHILD CWD INSTRUCTIONS" in prompt
    assert child_tools.project_id == project_a.project_id
    assert child_tools.project_id != project_b.project_id
    await child_tools.close()
    await parent_tools.close()
    child_store.close()
    parent_store.close()


@pytest.mark.asyncio
async def test_child_assignment_origin_is_agent_prompt(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_agent_call()]),
            ScriptedTurn([TextContent("child done")]),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    assignment = next(
        message
        for message in branch_messages(child_store)
        if message.role is MessageRole.USER
    )
    assert assignment.metadata["zeta.origin"] == MessageOrigin.AGENT_PROMPT.value
    await loop.close()


@pytest.mark.asyncio
async def test_run_followup_message_row_origin_is_agent_send(tmp_path: Path) -> None:
    backend = RunBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)
    marker = store.agent_children()[handle]
    child_path = Path(str(marker["child_session_path"]))
    assert (
        isinstance(await send_to_run(
            store,
            handle,
            "also check the tests",
            owner=loop._background_owner,
            channel=loop._background_owner.conversation_channel,
        ), FollowUpQueued)
    )
    backend.release_child.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    followup = next(
        message
        for message in branch_messages(child_store)
        if any(
            isinstance(block, TextContent) and block.text == "also check the tests"
            for block in message.content
        )
    )
    assert followup.metadata["zeta.origin"] == MessageOrigin.AGENT_SEND.value
    await loop.close()


class _ExplicitFinishLoop:
    def __init__(
        self, registry: ToolRegistry, owner: BackgroundAgentOwner | None = None
    ) -> None:
        self.tool_registry = registry
        self._child_run_owner = ChildRunTransitionOwner(
            registry._session_store, "test-call", explicit_finish=True,
        )
        self._background_owner = owner or BackgroundAgentOwner(registry._session_store)
        self.agent_instance_id = "root:1"
        self.agent_depth = 1
        self.explicit_finish = True
        self._explicit_finish_report = None
        self._yield_for_pending_prompt = False
        self.step_delivery = None
        self.background_events: list[StreamEvent] = []

    async def _ensure_step_delivery(self):
        if self.step_delivery is None:
            self.step_delivery = pending_delivery_module.StepDeliveryFlow(
                self.tool_registry._session_store,
                wake_sink=lambda _source: (
                    self._background_owner.conversation_channel.wake(
                        self.agent_instance_id
                    )
                ),
            )
            self._background_owner.conversation_channel.register_delivery_flow(
                self.agent_instance_id, self.step_delivery
            )
            self.step_delivery.initialize_resident_edges()
        return self.step_delivery

    def _publish_background_event(self, event: StreamEvent) -> None:
        self.background_events.append(event)

    @property
    def background_work_descriptions(self) -> tuple[str, ...]:
        return self._background_owner.active_descriptions + tuple(
            item.headline
            for item in self.tool_registry.background_tasks.snapshot()
            if item.running
        )


def _explicit_finish_registry(
    tmp_path: Path,
) -> tuple[ConversationStore, ToolRegistry, _ExplicitFinishLoop]:
    from zeta.tools.finish import register

    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    loop = _ExplicitFinishLoop(registry)
    register(registry, child_loop=loop)
    return store, registry, loop


def test_finish_tool_description_and_child_prompt_say_finish_ends_the_run(
    tmp_path: Path,
) -> None:
    _store, registry, _loop = _explicit_finish_registry(tmp_path)
    prompt = _compose_child_system_prompt(
        "parent instructions",
        GENERAL_PRESET,
        explicit_finish=True,
    )
    description = registry.definitions_by_name["finish"].description

    assert "this run ends only when you call the `finish` tool" in prompt
    assert "Ending a turn without calling `finish` leaves you idle" in prompt
    assert "end this run" in description
    assert "status" in description
    assert "summary" in description


class _ParentTaskExplicitFinishBackend(OfflineBackend):
    def __init__(self, command: str) -> None:
        self.command = command

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        prompt = _last_user_prompt(messages)
        results = {
            message.tool_result.tool_call_id
            for message in messages
            if message.tool_result is not None
        }
        if prompt == "root" and "lead" not in results:
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "lead",
                        "agent",
                        {
                            "prompt": "lead",
                            "description": "parent lead",
                            "preset": "nested-lead",
                            "background": True,
                        },
                    )
                )
            ]
        elif prompt == "lead" and "parent-task" not in results:
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "parent-task",
                        "run_background",
                        {"command": self.command},
                    )
                )
            ]
        elif prompt == "lead" and "child" not in results:
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "child",
                        "agent",
                        {
                            "prompt": "child",
                            "description": "explicit finisher",
                            "preset": "nested-finisher",
                            "background": True,
                        },
                    )
                )
            ]
        elif prompt == "child" and "finish" not in results:
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "finish",
                        "finish",
                        {"status": "done", "summary": "child done"},
                    )
                )
            ]
        else:
            blocks = [TextContent(f"{prompt} remains available")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.asyncio
async def test_explicit_finish_ignores_parent_run_background_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _ParentTaskExplicitFinishBackend(_python("import sys; sys.stdin.read()"))
    store = ConversationStore(tmp_path)
    catalog = _nested_handler_catalog()
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )
    loop.explicit_finish = True
    finish_seen = asyncio.Event()
    child_finished = asyncio.Event()
    child_registries: list[ToolRegistry] = []
    finish_result: ToolResult | None = None
    original_clone = ToolRegistry.clone_for_session
    original_unregister = loop._background_owner.unregister

    def observe_clone(
        registry: ToolRegistry, *args: object, **kwargs: object
    ) -> ToolRegistry:
        clone = original_clone(registry, *args, **kwargs)
        child_registries.append(clone)
        return clone

    def observe_unregister(instance_id: str) -> None:
        if loop._background_owner._descriptions.get(instance_id) == "explicit finisher":
            child_finished.set()
        original_unregister(instance_id)

    def collect_event(event: StreamEvent) -> None:
        nonlocal finish_result
        if (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_call is not None
            and event.tool_call.name == "finish"
        ):
            finish_result = event.tool_result
            finish_seen.set()

    monkeypatch.setattr(ToolRegistry, "clone_for_session", observe_clone)
    monkeypatch.setattr(loop._background_owner, "unregister", observe_unregister)
    loop.set_background_event_sink(collect_event)
    try:
        await _collect(loop.run_turn("root", origin=MessageOrigin.USER))
        await await_or_fail(finish_seen.wait(), what="explicit child finish result")
        assert finish_result is not None
        assert finish_result.content == "finish accepted; no more work or prose is needed"
        await await_or_fail(child_finished.wait(), what="explicit child completion")
        assert len(child_registries) == 2
        lead_registry = child_registries[0]
        assert any(task.running for task in lead_registry.background_tasks.snapshot())
    finally:
        await loop.close()
        store.close()


@pytest.mark.parametrize(
    "construct",
    [None, "[cut here {}](https://example.com/report)", "`cut here {}`", "```text\ncut here {}\n```"],
    ids=["fits", "link", "code-span", "fence"],
)
@pytest.mark.asyncio
async def test_explicit_finish_background_child_preserves_report_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, construct: str | None
) -> None:
    from zeta.tui.render import render_event

    # The link leads so it stays in the parent's collapsed receipt head.
    prefix = "[exact-head remote tests](https://example.com/ci) passed with `pytest`.\n\n"
    prefix += "\n\n".join(
        f"Check {i}: verified that the integration wrapper returns the expected "
        "result when a background build completes. Replayed the parent session "
        "and confirmed that each completed job still has its own report. "
        "The existing workflow needs no configuration changes."
        for i in range(1, 18 if construct else 13)
    )
    report = {
        "status": "done",
        "summary": f"{prefix}\n\n{construct.format('segment ' * 150)}" if construct else prefix,
        "head_sha": "abcdef0",
        "verdict": "pass",
    }
    finish_call = ToolCall("finish-1", "finish", report)
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[_run_agent_call()]),
            ScriptedTurn(tool_calls=[finish_call]),
            ScriptedTurn(),
            ScriptedTurn([TextContent("empty-turn recovery should be unreachable")]),
        ]
    )
    monkeypatch.setitem(
        AGENT_PRESETS,
        "run",
        replace(AGENT_PRESETS["run"], explicit_finish=True),
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True
    background_events: list[StreamEvent] = []
    terminal_published = asyncio.Event()

    def collect_event(event: StreamEvent) -> None:
        background_events.append(event)
        if (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_call is not None
            and event.tool_call.name == "agent"
        ):
            terminal_published.set()

    loop.set_background_event_sink(collect_event)

    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await wait_background_owner(loop)
        notifications = store.agent_notifications(pending_only=False)
        assert len(backend.calls) == 2
        assert not any(
            message.metadata.get("zeta_event") == "empty_turn_nudge"
            for message in branch_messages(store)
        )
        assert len(notifications) == 1
        notification = notifications[0]
        assert notification.data["status"] == "completed"
        # Persistence precedes terminal-card publication, so synchronize on the sink too.
        await asyncio.wait_for(terminal_published.wait(), timeout=10)
        terminal = next(
            event
            for event in background_events
            if event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_call is not None
            and event.tool_call.name == "agent"
        )

        assert terminal.tool_result is not None
        assert terminal.tool_result.structured_content is not None
        console_output = StringIO()
        console = Console(file=console_output, width=120, color_system=None)
        console.print(render_event(terminal))
        rendered = console_output.getvalue()
        assert "done: exact-head remote tests" in rendered
        assert "… +" in rendered
        summary = prefix
        if construct:
            from zeta.server.event_contract import notification_payload, tool_end

            handle = notification.data["child_instance_id"]
            marker = f"[truncated] Ask this agent for the full report: agent_output handle={handle}"
            assert "[truncated]" in rendered, "completion card cut the report without a visible marker"
            # The agent_output pointer is model text; the TUI card does not show it.
            assert "agent_output handle=" not in rendered
            assert "cut here" not in rendered
            summary += f"\n\n{marker}"
            wire = tool_end(terminal, fidelity=True)["tool_result"]
            assert wire["structured_content"]["summary"] == summary
            assert wire["content"].startswith(f"done: {summary}")
            assert notification_payload(notification.data)["summary"] == summary

            transcript = ""
            offset = 0
            while True:
                page = await loop.tool_registry.execute(
                    ToolCall(f"output-{offset}", "agent_output", {"handle": handle, "offset": offset})
                )
                assert page["isError"] is False
                transcript += page["content"][0]["text"]
                next_offset = page["structuredContent"].get("next_offset")
                if next_offset is None:
                    break
                assert next_offset > offset
                offset = next_offset
            # Tool arguments are rendered as JSON when reading the transcript.
            assert json.dumps(report["summary"], ensure_ascii=False) in transcript
            child_path = Path(notification.data["child_session_path"])
            with ConversationStore(child_path.parent, session_id=child_path.name, _read_only=True) as child:
                assert any(
                    block.tool_call == finish_call
                    for message in branch_messages(child)
                    for block in message.content
                    if isinstance(block, ToolUseContent)
                )

        console_output.seek(0)
        console_output.truncate()
        console.print(render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notification.data)))
        notification_card = console_output.getvalue()
        assert "Check 2: verified" in notification_card
        if construct:
            assert "[truncated]" in notification_card
        assert "agent_output handle=" not in notification_card
        assert "exact-head remote tests (https://example.com/ci) passed with pytest." in rendered
        assert "[exact-head remote tests]" not in rendered
        assert "`pytest`" not in rendered
        expected = {
            "report_status": report["status"],
            "summary": summary,
            "head_sha": report["head_sha"],
            "verdict": report["verdict"],
        }
        assert {
            key: terminal.tool_result.structured_content[key] for key in expected
        } == expected
        assert {key: notification.data[key] for key in expected} == expected
        from zeta.tools.agent import _read_agent_status

        status = _read_agent_status(
            store,
            requested_handle=str(notification.data["child_instance_id"]),
        )
        assert status[0]["report_status"] == "done"
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_explicit_finish_refused_for_owned_work_then_ends_when_accepted(
    tmp_path: Path,
) -> None:
    from zeta.tools.finish import register as register_finish

    report = {"status": "done", "summary": "done"}
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("finish-1", "finish", report)]),
            ScriptedTurn(tool_calls=[ToolCall("finish-2", "finish", report)]),
            ScriptedTurn(),
            ScriptedTurn([TextContent("empty-turn recovery should be unreachable")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=4,
        agent_depth=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    loop.explicit_finish = True
    loop._child_run_owner = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)
    register_finish(registry, child_loop=loop)
    # test-contract: seam task intentionally stays live until owner cancellation
    owned = asyncio.create_task(asyncio.Event().wait())
    loop._background_owner.register(
        "root:1:1",
        owned.cancel,
        owned,
        parent_store=store,
        description="owned child",
        parent_instance_id="root:1",
    )
    raw_complete = FakeBackend.complete.__wrapped__

    @owned_completion
    async def release_owned_work(self, messages, tool_schemas):
        if len(backend.calls) == 1:
            loop._background_owner.unregister("root:1:1")
            owned.cancel()
        async for event in raw_complete(self, messages, tool_schemas):
            yield event

    backend.complete = MethodType(release_owned_work, backend)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.AGENT_PROMPT))
        assert len(backend.calls) == 2
        refused = store.tool_result("finish-1")
        assert refused is not None and refused.is_error
        accepted = store.tool_result("finish-2")
        assert accepted is not None and not accepted.is_error
        assert not any(
            message.metadata.get("zeta_event") == "empty_turn_nudge"
            for message in branch_messages(store)
        )
    finally:
        loop._background_owner.unregister("root:1:1")
        owned.cancel()
        await await_or_fail(
            asyncio.gather(owned, return_exceptions=True),
            what="owned task cleanup",
        )
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_explicit_finish_ends_after_other_tool_in_same_batch(
    tmp_path: Path,
) -> None:
    from zeta.tools.finish import register as register_finish

    ran: list[bool] = []

    async def other_tool(_arguments: dict[str, object]) -> str:
        ran.append(True)
        return "other tool complete"

    report = {"status": "done", "summary": "done"}
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall("other-1", "other", {}),
                    ToolCall("finish-1", "finish", report),
                ]
            ),
            ScriptedTurn(),
            ScriptedTurn([TextContent("empty-turn recovery should be unreachable")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register("other", other_tool, requires_approval=False)
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=3,
        agent_depth=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    loop.explicit_finish = True
    loop._child_run_owner = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)
    register_finish(registry, child_loop=loop)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.AGENT_PROMPT))
        assert ran == [True]
        assert len(backend.calls) == 1
        assert store.tool_result("other-1") is not None
        finish_result = store.tool_result("finish-1")
        assert finish_result is not None and not finish_result.is_error
        assert not any(
            message.metadata.get("zeta_event") == "empty_turn_nudge"
            for message in branch_messages(store)
        )
    finally:
        await loop.close()
        store.close()


@pytest.mark.parametrize("wake_kind", ["task", "child"])
@pytest.mark.asyncio
async def test_child_finishes_during_notification_turn_that_woke_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wake_kind: str,
) -> None:
    class Backend(OfflineBackend):
        def __init__(self) -> None:
            self.child_replied = asyncio.Event()
            self.finish_sent = False

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            last_user = next(
                (
                    block.text
                    for message in reversed(messages)
                    if message.role is MessageRole.USER
                    for block in message.content
                    if isinstance(block, TextContent)
                ),
                "",
            )
            notification = any(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in messages
            )
            if last_user == "start":
                blocks = [ToolUseContent(_run_agent_call())]
            elif notification and not self.finish_sent:
                self.finish_sent = True
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "finish-1",
                            "finish",
                            {"status": "done", "summary": f"read {wake_kind} notice"},
                        )
                    )
                ]
            elif last_user == "work the big task":
                self.child_replied.set()
                blocks = [TextContent("WAIT")]
            else:
                blocks = [TextContent("parent continued")]
            yield StreamEvent(StreamEventType.MESSAGE_START)
            for block in blocks:
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    monkeypatch.setitem(
        AGENT_PRESETS,
        "run",
        replace(AGENT_PRESETS["run"], explicit_finish=True),
    )
    backend = Backend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True
    idle_published = asyncio.Event()
    publish_idle = loop._background_owner.conversation_channel.publish_idle

    async def publish_idle_and_signal(**kwargs: object) -> object:
        notification = await publish_idle(**kwargs)
        idle_published.set()
        return notification

    # test-contract: seam child-idle has no public publication event.
    monkeypatch.setattr(
        loop._background_owner.conversation_channel,
        "publish_idle",
        publish_idle_and_signal,
    )
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_replied.wait(), timeout=10)
    await asyncio.wait_for(idle_published.wait(), timeout=10)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "child_idle"
    )
    handle = _run_handle_from_receipt(store)
    marker = store.agent_children()[handle]
    child_path = Path(marker["child_session_path"])
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)

    if wake_kind == "task":
        item = pending_delivery_module.NotificationInput(
            "task_exit",
            {
                "origin": "notification",
                "kind": "task_exited",
                "task_id": "task-1",
                "headline": "true",
                "exit_code": 0,
                "output_tail": "",
                "background_owner": "run_background",
                "background_phase": "natural_exit",
            },
            dedupe_key="task-1",
        )
    else:
        item = pending_delivery_module.NotificationInput(
            "child_completion",
            child_store._agent_notification_data(
                f"{handle}:1",
                child_session_path=str(child_path / "agents" / "1"),
                description="direct child",
                status="completed",
                text="direct child completed",
            ),
            dedupe_key=f"{handle}:1",
        )
    child_store.close()
    await loop._background_owner.conversation_channel.produce_to(handle, item)

    await wait_background_owner(loop)
    notification = store.agent_notifications(pending_only=False)[-1]
    assert notification.data["status"] == "completed"
    completions = [
        item
        for item in store.agent_notifications(pending_only=False)
        if item.data.get("kind") == "agent_completion"
        and item.data.get("child_instance_id") == handle
    ]
    assert len(completions) == 1
    assert notification.data["summary"] == f"read {wake_kind} notice"
    await loop.close()


@pytest.mark.asyncio
async def test_explicit_finish_done_publishes_canonical_report(tmp_path: Path) -> None:
    store, registry, loop = _explicit_finish_registry(tmp_path)
    result = await registry.execute(
        ToolCall(
            "finish-1",
            "finish",
            {"status": "done", "summary": " shipped ", "head_sha": "abcdef0"},
        )
    )
    assert result["isError"] is False
    assert result["structuredContent"] == {
        "status": "done",
        "summary": "shipped",
        "head_sha": "abcdef0",
    }
    assert loop._explicit_finish_report == result["structuredContent"]
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_explicit_finish_blocked_and_failed_map_to_receipts(
    tmp_path: Path,
) -> None:
    from zeta.agent.receipt import build_explicit_finish_receipt

    blocked = build_explicit_finish_receipt(
        {"status": "blocked", "summary": "need approval", "verdict": "inconclusive"},
        {},
        child_instance_id="root:1",
    )
    failed = build_explicit_finish_receipt(
        {"status": "failed", "summary": "tests failed", "verdict": "fail"},
        {},
        child_instance_id="root:1",
    )
    assert blocked["isError"] is False
    assert blocked["content"][0]["text"].startswith("blocked: need approval")
    assert failed["isError"] is True
    assert failed["content"][0]["text"].startswith("failed: tests failed")


async def _ack_fake_delivery(
    store: ConversationStore, kwargs: dict[str, object]
) -> None:
    prompt_id = kwargs.get("delivering_prompt_id")
    if isinstance(prompt_id, str):
        await asyncio.to_thread(store.acknowledge_pending_prompt, prompt_id)


def _reminder_loop(
    tmp_path: Path,
) -> tuple[ConversationStore, ToolRegistry, _ExplicitFinishLoop]:
    store, registry, loop = _explicit_finish_registry(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    loop._child_run_owner = ChildRunTransitionOwner(
        store, "test-call", explicit_finish=True,
        owned_work=lambda: loop.background_work_descriptions,
        delivering_prompt_id=lambda: getattr(loop, "_delivering_prompt_id", None),
    )
    loop._background_owner.conversation_channel.register_loop("root:1")
    return store, registry, loop


def _stalled_text(text: str) -> str:
    return child_stalled_prefix("root:1") + text


async def _idle_notice_fixture(
    tmp_path: Path,
) -> tuple[
    ConversationStore,
    ConversationStore,
    ToolRegistry,
    _ExplicitFinishLoop,
    pending_delivery_module.StepDeliveryFlow,
    list[str],
]:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(tmp_path / "child")
    registry_path = tmp_path / "registry"
    registry_path.mkdir()
    registry = ToolRegistry(registry_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(child)
    owner = BackgroundAgentOwner(parent)
    loop = _ExplicitFinishLoop(registry, owner)
    owner.event_sink = loop._publish_background_event
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="work",
        agent_type="worker",
        background=True,
        child_instance_id="root:1",
        accepts_follow_ups=True,
        explicit_finish=True,
    )
    child.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    loop._child_run_owner = ChildRunTransitionOwner(
        child, "test-call", explicit_finish=True,
        owned_work=lambda: loop.background_work_descriptions,
        delivering_prompt_id=lambda: getattr(loop, "_delivering_prompt_id", None),
    )
    loop._child_run_owner.run_id = "root:1"
    owner._runs["root:1"] = loop._child_run_owner
    owner.conversation_channel.register_loop("root:1")
    wakes: list[str] = []
    parent_flow = pending_delivery_module.StepDeliveryFlow(
        parent, wake_sink=lambda source: wakes.append(source)
    )
    owner.conversation_channel.register_delivery_flow(None, parent_flow)
    await loop._ensure_step_delivery()
    return parent, child, registry, loop, parent_flow, wakes


async def _run_until_idle_wait(
    loop: _ExplicitFinishLoop,
    child: ConversationStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replies: list[str] | None = None,
    wait_for_idle: bool = True,
    child_instance_id: str = "root:1",
) -> tuple[asyncio.Task[dict[str, object]], asyncio.Event, list[str]]:
    idle_waiting = asyncio.Event()
    prompts: list[str] = []
    reply_texts = iter(replies or ["last child message"])

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(child, kwargs)
        prompts.append(prompt)
        return {
            "content": [
                {
                    "type": "text",
                    "text": next(reply_texts, "later child message"),
                }
            ],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(_wake, _timeout):
        idle_waiting.set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        return True

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume,
            loop,
            "work",
            child_store=child,
            child_turns=lambda: len(prompts),
            child_path=str(child.session_dir),
            explicit_finish_metadata={
                "child_instance_id": child_instance_id,
                "description": "work",
            },
            idle_wait=wait_idle,
        )
    )
    if wait_for_idle:
        await asyncio.wait_for(idle_waiting.wait(), 10)
    return run, idle_waiting, prompts


async def _cancel_idle_fixture(
    run: asyncio.Task[dict[str, object]],
    registry: ToolRegistry,
    parent: ConversationStore,
    child: ConversationStore,
) -> None:
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, 10)
    await asyncio.wait_for(registry.close(), 10)
    parent.close()
    child.close()


@pytest.mark.parametrize(
    "wake_source", ["task", "child", "idle_child", "question"]
)
@pytest.mark.asyncio
async def test_owned_work_parks_without_notifying_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wake_source: str,
) -> None:
    parent, child, registry, loop, parent_flow, wakes = await _idle_notice_fixture(
        tmp_path
    )
    owned_child: asyncio.Task[None] | None = None
    owned_child_store: ConversationStore | None = None
    if wake_source == "task":
        monkeypatch.setattr(
            registry.background_tasks,
            "snapshot",
            lambda: (
                SimpleNamespace(
                    running=True, task_id="task-owned", headline="owned task"
                ),
            ),
        )
    elif wake_source in {"child", "idle_child"}:
        # test-contract: seam task intentionally stays live until owner cancellation
        owned_child = asyncio.create_task(asyncio.Event().wait())
        if wake_source == "idle_child":
            owned_child_store = ConversationStore(tmp_path / "idle-owned-child")
            child.register_agent_child(
                _run_agent_call("idle-owned"),
                child_session_path=str(owned_child_store.session_dir),
                description="idle owned child",
                agent_type="worker",
                background=True,
                child_instance_id="root:1:1",
                accepts_follow_ups=True,
                explicit_finish=True,
            )
            owned_child_store.start_agent_lifecycle(
                model="offline", handle="root:1:1",
                started_at="2026-01-01T00:00:00+00:00",
                depth=2,
                agent_type="worker",
                description="idle owned child",
            )
            owned_child_store.update_agent_lifecycle(
                state="idle",
                current_step="idle, waiting for follow-up",
                idle_since="2026-01-01T00:01:00+00:00",
            )
        loop._background_owner.register(
            "root:1:1",
            owned_child.cancel,
            owned_child,
            active_store=owned_child_store,
            parent_instance_id="root:1",
            description="owned child",
        )
    else:
        await loop._background_owner.conversation_channel.publish_question(
            child_instance_id="root:1",
            question_id="q-pending",
            question="approve?",
            options=None,
        )
        prepared = await parent_flow.prepare_request("idle_start", [])
        assert prepared.notification_ids
        await parent_flow.acknowledge_active()
        wakes.clear()

    run, _idle_waiting, prompts = await _run_until_idle_wait(loop, child, monkeypatch)
    try:
        assert prompts == (
            ["work", run_consumer_module._IMMEDIATE_FINISH_REMINDER]
            if wake_source == "question"
            else ["work"]
        )
        lifecycle = child.agent_lifecycle()
        assert lifecycle["state"] == ("idle" if wake_source == "question" else "parked")
        if wake_source != "question":
            assert lifecycle["current_step"] == "parked on 1 item"
        else:
            [idle] = [entry for entry in parent.agent_notifications(pending_only=False)
                      if entry.data.get("kind") == "child_idle"]
            assert idle.data["display_only"] is True
        assert not parent_flow.pending_ids()
        assert not (await parent_flow.prepare_request("idle_start", [])).messages
        assert wakes == []
        if owned_child_store is not None:
            marker = child.agent_children()["root:1:1"]
            assert marker["explicit_finish"] is True
            assert owned_child_store.agent_lifecycle()["state"] == "idle"
    finally:
        if owned_child is not None:
            loop._background_owner.cancel_subtree("root:1:1")
            await asyncio.wait_for(
                asyncio.gather(owned_child, return_exceptions=True), 10
            )
            loop._background_owner.unregister("root:1:1")
        if owned_child_store is not None:
            owned_child_store.close()
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.parametrize("child_instance_id", ["root:1", "root:1:1"])
@pytest.mark.asyncio
async def test_owned_task_parks_without_a_finish_reminder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_instance_id: str,
) -> None:
    parent, child, registry, loop, _parent_flow, wakes = await _idle_notice_fixture(
        tmp_path
    )
    # Explicit finish admission can lack an owned-work callback (e.g. a legacy owner).
    # The consumer, not nudge admission, must skip the reminder when parking.
    loop._child_run_owner._owned_work = tuple
    loop._child_run_owner.run_id = child_instance_id
    loop._background_owner._runs[child_instance_id] = loop._child_run_owner
    monkeypatch.setattr(
        registry.background_tasks,
        "snapshot",
        lambda: (
            SimpleNamespace(
                running=True, task_id="task-owned", headline="owned task"
            ),
        ),
    )
    run, _idle_waiting, prompts = await _run_until_idle_wait(
        loop,
        child,
        monkeypatch,
        child_instance_id=child_instance_id,
    )
    try:
        assert prompts == ["work"]
        assert child.agent_lifecycle()["parked_count"] == 1
        assert not parent.agent_notifications(pending_only=False)
        assert wakes == []
    finally:
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.asyncio
async def test_idle_notice_waits_for_finish_reminder_and_carries_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, child, registry, loop, _parent_flow, wakes = await _idle_notice_fixture(
        tmp_path
    )
    run, _idle_waiting, prompts = await _run_until_idle_wait(
        loop,
        child,
        monkeypatch,
        replies=["status before reminder", "status after reminder"],
    )
    try:
        notices = [
            entry
            for entry in parent.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_idle"
        ]
        assert prompts == ["work", run_consumer_module._IMMEDIATE_FINISH_REMINDER]
        # a waiting child is told to hand in through ask_parent, which then skips the reminder
        assert "hand in your current result or question with `ask_parent`" in prompts[1]
        assert len(notices) == 1
        assert notices[0].data["text"] == _stalled_text("status after reminder")
        assert wakes == ["notification"]
    finally:
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.asyncio
@pytest.mark.parametrize("later_user_turn", [False, True])
async def test_child_that_handed_in_through_ask_parent_gets_no_finish_reminder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later_user_turn: bool
) -> None:
    parent, child, registry, loop, _parent_flow, wakes = await _idle_notice_fixture(
        tmp_path
    )
    child.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("work")]), MessageOrigin.AGENT_PROMPT
        )
    )
    call = ToolCall("ask-1", "ask_parent", {"question": "PR #1 ready", "kind": "note"})
    child.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    child.append_message(
        Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call.id, "note sent"))
    )
    child.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("handed in; waiting for review")])
    )
    if later_user_turn:
        # the hand-in belongs to an earlier turn, so this turn is reminded
        child.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("next")]), MessageOrigin.AGENT_PROMPT
            )
        )
        child.append_message(Message(MessageRole.ASSISTANT, [TextContent("done")]))
    run, _idle_waiting, prompts = await _run_until_idle_wait(
        loop, child, monkeypatch, replies=["handed in; waiting for review"]
    )
    try:
        notices = [
            entry
            for entry in parent.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_idle"
        ]
        if later_user_turn:
            assert prompts == ["work", run_consumer_module._IMMEDIATE_FINISH_REMINDER]
            assert notices[0].data["text"] == _stalled_text("later child message")
        else:
            assert prompts == ["work"]
            assert notices[0].data["text"] == _stalled_text("handed in; waiting for review")
        assert len(notices) == 1
        assert wakes == ["notification"]
    finally:
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.asyncio
async def test_child_that_finishes_after_reminder_never_notifies_parent_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.tools.finish import register

    parent, child, registry, loop, _parent_flow, wakes = await _idle_notice_fixture(
        tmp_path
    )
    register(registry, child_loop=loop)
    prompts: list[str] = []

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(child, kwargs)
        prompts.append(prompt)
        if prompt == run_consumer_module._IMMEDIATE_FINISH_REMINDER:
            result = await registry.execute(
                ToolCall("finish", "finish", {"status": "done", "summary": "finished"})
            )
            assert result["isError"] is False
            return {
                "content": [],
                "isError": False,
                "structuredContent": {"status": "done"},
                "explicitFinishReport": loop._explicit_finish_report,
            }
        return {
            "content": [{"type": "text", "text": "status before reminder"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    try:
        await await_or_fail(
            run_consumer_module.consume_run(
                consume,
                loop,
                "work",
                child_store=child,
                child_turns=lambda: len(prompts),
                child_path=str(child.session_dir),
                explicit_finish_metadata={
                    "child_instance_id": "root:1",
                    "description": "work",
                },
            ),
            what="reminded child run",
        )
        assert prompts == ["work", run_consumer_module._IMMEDIATE_FINISH_REMINDER]
        assert [
            entry.data.get("kind")
            for entry in parent.agent_notifications(pending_only=False)
        ] == []
        assert wakes == []
    finally:
        await asyncio.wait_for(registry.close(), 10)
        parent.close()
        child.close()


@pytest.mark.asyncio
async def test_follow_up_commit_suppresses_racing_stalled_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, child, registry, loop, _parent_flow, _wakes = await _idle_notice_fixture(
        tmp_path
    )
    task_running = True
    monkeypatch.setattr(
        registry.background_tasks,
        "snapshot",
        lambda: (
            SimpleNamespace(
                running=True, task_id="task-owned", headline="owned task"
            ),
        )
        if task_running
        else (),
    )
    commit_entered = asyncio.Event()
    release_commit = asyncio.Event()
    idle_waiting = asyncio.Event()
    order: list[str] = []
    original_commit = child.commit_delivery_input
    channel = loop._background_owner.conversation_channel
    original_idle = channel.publish_idle

    async def blocked_commit(item: object, **kwargs: bool) -> object:
        if isinstance(item, pending_delivery_module.PromptInput):
            commit_entered.set()
            await asyncio.wait_for(release_commit.wait(), 10)
            result = await original_commit(item, **kwargs)
            order.append("follow_up")
            return result
        return await original_commit(item, **kwargs)

    async def observed_idle(**kwargs):
        if kwargs.get("priority", True):
            order.append("stalled")
        return await original_idle(**kwargs)

    async def consume(_loop, _prompt, **kwargs):
        await _ack_fake_delivery(child, kwargs)
        return {
            "content": [{"type": "text", "text": "idle"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(wake, _timeout):
        idle_waiting.set()
        await wake()
        asyncio.get_running_loop().call_soon(release_commit.set)
        return True

    # test-contract: seam force input commit to overlap stalled admission
    monkeypatch.setattr(child, "commit_delivery_input", blocked_commit)
    monkeypatch.setattr(channel, "publish_idle", observed_idle)
    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume,
            loop,
            "work",
            child_store=child,
            child_turns=lambda: 1,
            child_path=str(child.session_dir),
            explicit_finish_metadata={
                "child_instance_id": "root:1",
                "description": "work",
            },
            idle_wait=wait_idle,
        )
    )
    send: asyncio.Task[object] | None = None
    try:
        await asyncio.wait_for(idle_waiting.wait(), 10)
        send = asyncio.create_task(
            channel.produce_to(
                "root:1",
                pending_delivery_module.PromptInput(
                    "new work", MessageOrigin.AGENT_SEND, None
                ),
            )
        )
        await asyncio.wait_for(commit_entered.wait(), 10)
        task_running = False
        channel.wake("root:1")
        await asyncio.wait_for(send, 10)
        assert order[0] == "follow_up"
    finally:
        release_commit.set()
        if send is not None:
            send.cancel()
            await asyncio.wait_for(
                asyncio.gather(send, return_exceptions=True), 10
            )
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.asyncio
async def test_stalled_admission_commits_before_racing_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, child, registry, loop, _parent_flow, _wakes = await _idle_notice_fixture(
        tmp_path
    )
    channel = loop._background_owner.conversation_channel
    child_flow = loop.step_delivery
    idle_entered = asyncio.Event()
    release_idle = asyncio.Event()
    send_started = asyncio.Event()
    order: list[str] = []
    original_idle = channel.publish_idle
    original_produce = child_flow.produce

    async def blocked_idle(**kwargs):
        idle_entered.set()
        await asyncio.wait_for(release_idle.wait(), 10)
        result = await original_idle(**kwargs)
        order.append("idle")
        return result

    async def observed_produce(item):
        send_started.set()
        result = await original_produce(item)
        order.append("follow_up")
        return result

    monkeypatch.setattr(channel, "publish_idle", blocked_idle)
    monkeypatch.setattr(child_flow, "produce", observed_produce)
    run, idle_waiting, _prompts = await _run_until_idle_wait(
        loop, child, monkeypatch, wait_for_idle=False
    )
    send: asyncio.Task[object] | None = None
    try:
        try:
            await asyncio.wait_for(idle_entered.wait(), 10)
            send = asyncio.create_task(
                channel.produce_to(
                    "root:1",
                    pending_delivery_module.PromptInput(
                        "new work", MessageOrigin.AGENT_SEND, None
                    ),
                )
            )
            await asyncio.wait_for(send_started.wait(), 10)
        finally:
            release_idle.set()
        assert send is not None
        await asyncio.wait_for(send, 10)
        await asyncio.wait_for(idle_waiting.wait(), 10)
        assert order[:2] == ["idle", "follow_up"]
        assert any(
            entry.data.get("kind") == "child_idle"
            for entry in parent.agent_notifications(pending_only=False)
        )
    finally:
        release_idle.set()
        if send is not None:
            send.cancel()
            await asyncio.wait_for(
                asyncio.gather(send, return_exceptions=True), 10
            )
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.asyncio
async def test_last_owned_source_exit_publishes_stall_without_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, child, registry, loop, _parent_flow, wakes = await _idle_notice_fixture(
        tmp_path
    )
    task_running = True
    monkeypatch.setattr(
        registry.background_tasks,
        "snapshot",
        lambda: (
            (
                SimpleNamespace(
                    running=True, task_id="task-owned", headline="owned task"
                ),
            )
            if task_running
            else ()
        ),
    )
    idle_entries: asyncio.Queue[None] = asyncio.Queue()

    async def consume(_loop, _prompt, **kwargs):
        await _ack_fake_delivery(child, kwargs)
        return {
            "content": [{"type": "text", "text": "waiting for task"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(wake, _timeout):
        idle_entries.put_nowait(None)
        await wake()
        return True

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume,
            loop,
            "work",
            child_store=child,
            child_turns=lambda: 1,
            child_path=str(child.session_dir),
            explicit_finish_metadata={
                "child_instance_id": "root:1",
                "description": "work",
            },
            idle_wait=wait_idle,
        )
    )
    try:
        await asyncio.wait_for(idle_entries.get(), 10)
        # While the owned task runs the child is parked: the parent sees no idle notice.
        assert child.agent_lifecycle()["state"] == "parked"
        assert parent.agent_notifications(pending_only=False) == []
        assert wakes == []
        task_running = False
        loop._background_owner.conversation_channel.wake("root:1")
        await asyncio.wait_for(idle_entries.get(), 10)
        notices = [
            entry
            for entry in parent.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_idle"
        ]
        assert len(notices) == 1
        assert "display_only" not in notices[0].data
        assert notices[0].data["text"] == _stalled_text("waiting for task")
        assert child.agent_lifecycle()["state"] == "idle"
        assert wakes == ["notification"]
    finally:
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.parametrize("extra_idle_wake", [False, True])
@pytest.mark.asyncio
async def test_question_answer_then_later_stall_starts_new_notice_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_idle_wake: bool
) -> None:
    parent, child, registry, loop, parent_flow, _wakes = await _idle_notice_fixture(
        tmp_path
    )
    idle_entries: asyncio.Queue[None] = asyncio.Queue()
    forced_extra_idle = asyncio.Event()
    answer_notice_started = asyncio.Event()
    release_answer_notice = asyncio.Event()
    answer_notice_published = asyncio.Event()
    answer_ack_started = asyncio.Event()
    release_answer_ack = asyncio.Event()
    answer_progress = asyncio.Event()
    force_extra_idle = False
    answer_consumed = False
    gate_answer_ack = False
    prompts: list[str] = []

    channel = loop._background_owner.conversation_channel
    original_publish_idle = channel.publish_idle
    original_produce_to_live_parent = channel.produce_to_live_parent

    async def gated_produce_to_live_parent(child_instance_id, build):
        nonlocal gate_answer_ack
        if gate_answer_ack:
            gate_answer_ack = False
            answer_ack_started.set()
            await await_or_fail(
                release_answer_ack.wait(), what="release question answer ack"
            )
        return await original_produce_to_live_parent(child_instance_id, build)

    monkeypatch.setattr(
        channel, "produce_to_live_parent", gated_produce_to_live_parent
    )

    answered_idle_text = f"after {run_consumer_module._IMMEDIATE_FINISH_REMINDER}"

    async def gated_publish_idle(**kwargs):
        # The answered turn gets its finish reminder first; the notice carries the reminder reply.
        if answer_consumed and kwargs.get("text") == answered_idle_text:
            answer_notice_started.set()
            answer_progress.set()
            await await_or_fail(
                release_answer_notice.wait(),
                what="release answered child idle notice",
            )
            result = await original_publish_idle(**kwargs)
            answer_notice_published.set()
            return result
        return await original_publish_idle(**kwargs)

    monkeypatch.setattr(channel, "publish_idle", gated_publish_idle)

    async def consume(_loop, prompt, **kwargs):
        nonlocal answer_consumed
        await _ack_fake_delivery(child, kwargs)
        if not prompt and loop.step_delivery.has_prompt_edge:
            prepared = await loop.step_delivery.prepare_request(
                "terminal_fallback", []
            )
            assert prepared.prompt_id is not None
            prompt = prepared.messages[-1].content[0].text
            await loop.step_delivery.acknowledge_active()
        prompts.append(prompt)
        if prompt == "Re q-reset: approved":
            answer_consumed = True
        if prompt == "ask now":
            await loop._background_owner.conversation_channel.publish_question(
                child_instance_id="root:1",
                question_id="q-reset",
                question="approve?",
                options=None,
            )
        return {
            "content": [{"type": "text", "text": f"after {prompt}"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(wake, _timeout):
        idle_entries.put_nowait(None)
        if force_extra_idle and not answer_consumed:
            forced_extra_idle.set()
        if answer_consumed:
            answer_progress.set()
        await await_or_fail(wake(), what="idle notice wake")
        return True

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume,
            loop,
            "work",
            child_store=child,
            child_turns=lambda: len(prompts),
            child_path=str(child.session_dir),
            explicit_finish_metadata={
                "child_instance_id": "root:1",
                "description": "work",
            },
            idle_wait=wait_idle,
        )
    )
    loop._background_owner.register(
        "root:1", run.cancel, run, parent_store=parent, active_store=child
    )
    answer_send: asyncio.Task[FollowUpQueued | str] | None = None
    try:
        await await_or_fail(idle_entries.get(), what="first idle entry")
        assert (
            isinstance(await send_to_run(
                parent,
                "root:1",
                "ask now",
                owner=loop._background_owner,
                channel=loop._background_owner.conversation_channel,
            ), FollowUpQueued)
        )
        await await_or_fail(idle_entries.get(), what="question idle entry")
        idle = [entry for entry in parent.agent_notifications(pending_only=False)
                if entry.data.get("kind") == "child_idle"]
        assert [entry.data.get("display_only") for entry in idle] == [None, True]
        prepared = await parent_flow.prepare_request("idle_start", [])
        assert prepared.notification_ids
        await parent_flow.acknowledge_active()
        if extra_idle_wake:
            force_extra_idle = True
            loop._background_owner.conversation_channel.wake("root:1")
            await await_or_fail(
                forced_extra_idle.wait(), what="forced extra idle entry"
            )
        gate_answer_ack = True
        answer_send = asyncio.create_task(
            send_to_run(
                parent,
                "root:1",
                "Re q-reset: approved",
                owner=loop._background_owner,
                channel=loop._background_owner.conversation_channel,
            )
        )
        await await_or_fail(answer_ack_started.wait(), what="question answer ack start")
        await await_or_fail(answer_progress.wait(), what="answered child idle progress")
        assert answer_notice_started.is_set(), (
            "answered child must start its new idle notice while the answer ack is held"
        )
        release_answer_ack.set()
        assert isinstance(await await_or_fail(answer_send, what="question answer send"), FollowUpQueued)
        release_answer_notice.set()
        await await_or_fail(
            answer_notice_published.wait(), what="answered idle notice publication"
        )
        notices = [
            entry
            for entry in parent.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_idle" and entry.data.get("display_only") is not True
        ]
        assert len(notices) == 2
        assert notices[0].id != notices[1].id
        assert notices[1].data["text"] == _stalled_text(answered_idle_text)
    finally:
        release_answer_ack.set()
        release_answer_notice.set()
        if answer_send is not None:
            answer_send.cancel()
            await await_or_fail(
                asyncio.gather(answer_send, return_exceptions=True),
                what="question answer send cleanup",
            )
        loop._background_owner.unregister("root:1")
        await _cancel_idle_fixture(run, registry, parent, child)


@pytest.mark.asyncio
async def test_real_input_wins_over_immediate_reminder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    calls: list[str] = []
    original = loop._child_run_owner.reserve_idle_nudge

    async def reserve() -> bool:
        await loop.step_delivery.produce(
            pending_delivery_module.PromptInput(
                "real input",
                MessageOrigin.AGENT_SEND,
                asyncio.get_running_loop().time() + 5,
            )
        )
        return await original()

    loop._child_run_owner.reserve_idle_nudge = reserve

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        if not prompt and loop.step_delivery.has_prompt_edge:
            prepared = await loop.step_delivery.prepare_request(
                "terminal_fallback", []
            )
            assert prepared.prompt_id is not None
            prompt = prepared.messages[-1].content[0].text
            await loop.step_delivery.acknowledge_active()
        calls.append(prompt)
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "done" if len(calls) == 2 else "running"},
        }

    await await_or_fail(
        run_consumer_module.consume_run(consume, loop, "work", child_store=store),
        what="consume run with real input",
    )
    assert calls == ["work", "real input"]
    assert run_consumer_module._IMMEDIATE_FINISH_REMINDER not in calls
    await registry.close()
    store.close()


@pytest.mark.parametrize("owned_kind", ["task", "child"])
@pytest.mark.asyncio
async def test_no_immediate_reminder_while_child_owns_running_task_or_live_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owned_kind: str,
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    owned_child: asyncio.Task[None] | None = None
    if owned_kind == "task":
        monkeypatch.setattr(
            registry.background_tasks,
            "snapshot",
            lambda: (
                SimpleNamespace(
                    running=True, task_id="task-owned", headline="owned task"
                ),
            ),
        )
    else:
        # test-contract: seam task intentionally stays live until owner cancellation
        owned_child = asyncio.create_task(asyncio.Event().wait())
        loop._background_owner.register(
            "root:1:1",
            lambda: None,
            owned_child,
            parent_instance_id="root:1",
            description="owned child",
        )
    prompts: list[str] = []
    idle_waiting = asyncio.Event()

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        prompts.append(prompt)
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(_wake, _timeout):
        idle_waiting.set()
        await await_or_fail(asyncio.Event().wait(), what="idle wait")
        return True

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume, loop, "work", child_store=store, idle_wait=wait_idle
        )
    )
    await asyncio.wait_for(idle_waiting.wait(), 10)
    assert prompts == ["work"]
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(run, what="cancelled reminder run")
    if owned_child is not None:
        owned_child.cancel()
        await await_or_fail(
            asyncio.gather(owned_child, return_exceptions=True),
            what="owned child cleanup",
        )
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_reminder_not_repeated_when_child_ends_again_without_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    prompts: list[str] = []
    idle_waiting = asyncio.Event()
    release_idle = asyncio.Event()

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        prompts.append(prompt)
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(_wake, _timeout):
        idle_waiting.set()
        await await_or_fail(release_idle.wait(), what="release idle wait")
        return True

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume, loop, "work", child_store=store, idle_wait=wait_idle
        )
    )
    await asyncio.wait_for(idle_waiting.wait(), 2)
    assert prompts == ["work", run_consumer_module._IMMEDIATE_FINISH_REMINDER]
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(run, what="cancelled reminder run")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_reminded_child_that_calls_finish_completes_with_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    prompts: list[str] = []

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        prompts.append(prompt)
        if prompt == run_consumer_module._IMMEDIATE_FINISH_REMINDER:
            result = await registry.execute(
                ToolCall(
                    "finish",
                    "finish",
                    {
                        "status": "done",
                        "summary": "finished",
                        "verdict": "pass",
                    },
                )
            )
            assert result["isError"] is False
            return {
                "content": [],
                "isError": False,
                "structuredContent": {"status": "done"},
                "explicitFinishReport": loop._explicit_finish_report,
            }
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    result = await run_consumer_module.consume_run(
        consume, loop, "work", child_store=store
    )
    expected = {
        "status": "done",
        "summary": "finished",
        "verdict": "pass",
    }
    assert prompts == ["work", run_consumer_module._IMMEDIATE_FINISH_REMINDER]
    assert result["explicitFinishReport"] == expected
    assert loop._explicit_finish_report == expected
    assert (
        await asyncio.to_thread(store.pending_prompt_queue.explicit_finish_report)
        == expected
    )
    await registry.close()
    store.close()


@pytest.mark.parametrize("terminal_action", ["cancel", "finish"])
@pytest.mark.asyncio
async def test_cancel_or_accepted_finish_racing_reminder_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_action: str,
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    admission_reached = asyncio.Event()
    release_admission = asyncio.Event()
    idle_waiting = asyncio.Event()
    prompts: list[str] = []
    original = loop._child_run_owner.reserve_idle_nudge

    async def reserve() -> bool:
        admission_reached.set()
        await await_or_fail(release_admission.wait(), what="release admission")
        return await original()

    async def wait_idle(_wake, _timeout):
        idle_waiting.set()
        await await_or_fail(asyncio.Event().wait(), what="park idle child")
        return True

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        prompts.append(prompt)
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    loop._child_run_owner.reserve_idle_nudge = reserve
    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume, loop, "work", child_store=store, idle_wait=wait_idle
        )
    )
    await await_or_fail(admission_reached.wait(), what="idle nudge admission")
    if terminal_action == "cancel":
        assert await loop._child_run_owner.cancel("unspecified") is True
        accepted_report = None
    else:
        result = await registry.execute(
            ToolCall(
                "finish-race",
                "finish",
                {"status": "done", "summary": "won admission race"},
            )
        )
        assert result["isError"] is False
        accepted_report = await asyncio.to_thread(
            store.pending_prompt_queue.explicit_finish_report
        )
    release_admission.set()
    await asyncio.wait_for(idle_waiting.wait(), 10)

    report = await asyncio.to_thread(store.pending_prompt_queue.explicit_finish_report)
    assert (terminal_action == "cancel" and report is None) or (
        terminal_action == "finish" and report == accepted_report
    )
    assert prompts == ["work"]
    assert run_consumer_module._IMMEDIATE_FINISH_REMINDER not in prompts
    assert await loop._child_run_owner.cancel("unspecified") is False
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(run, what="join canceled child")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_immediate_reminder_counts_toward_nudge_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    prompts: list[str] = []
    limit_reached = asyncio.Event()
    wait_calls = 0

    async def wait_idle(_wake, timeout):
        nonlocal wait_calls
        wait_calls += 1
        if timeout is not None:
            return False
        limit_reached.set()
        await await_or_fail(asyncio.Event().wait(), what="park idle child")
        return True

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        prompts.append(prompt)
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume, loop, "work", child_store=store, idle_wait=wait_idle
        )
    )
    await asyncio.wait_for(limit_reached.wait(), 2)
    assert wait_calls == 3
    assert prompts == [
        "work",
        run_consumer_module._IMMEDIATE_FINISH_REMINDER,
        run_consumer_module._IDLE_NUDGE_PROMPT,
        run_consumer_module._IDLE_NUDGE_PROMPT,
    ]
    # waiting is not a reason to wake the parent: the nudge must not ask for ask_parent
    assert "ask_parent" not in prompts[2]
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(run, what="join idle child")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_non_explicit_finish_child_gets_no_reminder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, registry, loop = _reminder_loop(tmp_path)
    loop.explicit_finish = False
    prompts: list[str] = []
    terminal_write_started = asyncio.Event()
    terminal_write_completed = asyncio.Event()
    release_terminal_write = asyncio.Event()
    original_admit = ConversationStore.admit_step_delivery_terminal

    async def gated_admit(
        target: ConversationStore,
        intent: str,
        *,
        _store: ConversationStore = store,
    ):
        if target is _store:
            terminal_write_started.set()
            await await_or_fail(
                release_terminal_write.wait(),
                what="release non-explicit child terminal store write",
            )
            result = await original_admit(target, intent)
            terminal_write_completed.set()
            return result
        return await original_admit(target, intent)

    async def consume(_loop, prompt, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        prompts.append(prompt)
        return {
            "content": [{"type": "text", "text": "reply"}],
            "isError": False,
            "structuredContent": {"status": "done"},
        }

    monkeypatch.setattr(ConversationStore, "admit_step_delivery_terminal", gated_admit)
    run = asyncio.create_task(
        run_consumer_module.consume_run(consume, loop, "work", child_store=store)
    )
    try:
        await await_or_fail(
            terminal_write_started.wait(),
            what="non-explicit child terminal store write",
        )
        release_terminal_write.set()
        await await_or_fail(run, what="non-explicit child completion")
        await await_or_fail(
            terminal_write_completed.wait(),
            what="non-explicit child terminal store write completion",
        )
        assert terminal_write_completed.is_set()
        assert prompts == ["work"]
        assert run_consumer_module._IMMEDIATE_FINISH_REMINDER not in prompts
    finally:
        release_terminal_write.set()
        if not run.done():
            run.cancel()
        await await_or_fail(
            asyncio.gather(run, return_exceptions=True),
            what="non-explicit child cleanup",
        )
        await registry.close()
        store.close()


@pytest.mark.asyncio
async def test_explicit_finish_child_ending_with_text_gets_one_immediate_reminder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    store = ConversationStore(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    owner = BackgroundAgentOwner(store)
    owner.conversation_channel.register_loop("root:1")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    loop = _ExplicitFinishLoop(registry, owner)
    loop._child_run_owner = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)

    idle_waiting = asyncio.Event()

    async def fake_consume(*args, **kwargs):
        nonlocal calls
        calls += 1
        kwargs["finish_lifecycle"]("idle", "WAIT")
        return {
            "content": [{"type": "text", "text": "WAIT"}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(_wake, _timeout):
        idle_waiting.set()
        await await_or_fail(asyncio.Event().wait(), what="park idle child")
        return True

    task = asyncio.create_task(
        run_consumer_module.consume_run(
            fake_consume,
            loop,
            "work",
            child_store=store,
            child_turns=lambda: 1,
            finish_lifecycle=lambda *_: {},
            idle_wait=wait_idle,
        )
    )
    await asyncio.wait_for(idle_waiting.wait(), 2)
    assert calls == 2
    assert store.agent_lifecycle()["state"] == "idle"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="join idle child")
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_idle_child_is_running_during_wake_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_store = ConversationStore(tmp_path, session_id="parent")
    child_store = ConversationStore(parent_store.session_dir / "agents", session_id="1")
    call = _run_agent_call()
    parent_store.register_agent_child(
        call,
        child_session_path=str(child_store.session_dir),
        description="run",
        agent_type="run",
        background=True,
        child_instance_id="parent:1",
        accepts_follow_ups=True,
        explicit_finish=True,
    )
    child_store.start_agent_lifecycle(
        model="offline", handle="parent:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="run",
        description="run",
    )
    owner = BackgroundAgentOwner(parent_store)
    owner.conversation_channel.register_loop("parent:1")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(child_store)
    loop = _ExplicitFinishLoop(registry, owner)
    loop.agent_instance_id = "parent:1"
    loop._child_run_owner = ChildRunTransitionOwner(child_store, "test-call", explicit_finish=True)
    first_idle = asyncio.Event()
    wake_started = asyncio.Event()
    release_wake = asyncio.Event()
    second_idle = asyncio.Event()
    second_idle_lifecycle: dict[str, object] | None = None
    calls = 0

    async def fake_consume(_loop, _prompt, **kwargs):
        nonlocal calls, second_idle_lifecycle
        await _ack_fake_delivery(child_store, kwargs)
        if not _prompt and loop.step_delivery.has_prompt_edge:
            await loop.step_delivery.prepare_request("terminal_fallback", [])
            await loop.step_delivery.acknowledge_active()
        calls += 1
        if calls == 2:
            wake_started.set()
            await await_or_fail(release_wake.wait(), what="wake turn release")
        kwargs["finish_lifecycle"]("idle", "WAIT")
        if calls == 1:
            first_idle.set()
        elif calls == 2:
            second_idle_lifecycle = child_store.agent_lifecycle()
            second_idle.set()
        return {
            "content": [{"type": "text", "text": ""}],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    task = asyncio.create_task(
        run_consumer_module.consume_run(
            fake_consume,
            loop,
            "work",
            child_store=child_store,
            child_turns=lambda: calls,
            finish_lifecycle=lambda *_: {},
        )
    )
    owner.register("parent:1", task.cancel, task, parent_store=parent_store)
    try:
        await await_or_fail(first_idle.wait(), what="first idle transition")
        assert (
            isinstance(await send_to_run(
                parent_store,
                "parent:1",
                "continue",
                owner=owner,
                channel=owner.conversation_channel,
            ), FollowUpQueued)
        )
        await await_or_fail(wake_started.wait(), what="external wake turn start")
        assert child_store.agent_lifecycle()["state"] == "running"

        release_wake.set()
        try:
            await await_or_fail(second_idle.wait(), what="second idle transition")
        except pytest.fail.Exception as failure:
            failure.add_note(f"child lifecycle: {child_store.agent_lifecycle()!r}")
            raise
        assert second_idle_lifecycle is not None
        assert second_idle_lifecycle["state"] == "idle"
        assert second_idle_lifecycle["idle_since"] is not None
    finally:
        release_wake.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="cancelled wake run")
        owner.conversation_channel.release("parent:1")
        await registry.close()
        child_store.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_account_lock_exhaustion_keeps_child_alive_for_follow_up(
    tmp_path: Path,
) -> None:
    class Backend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0
            self.exhausted = asyncio.Event()
            self.follow_up_succeeded = asyncio.Event()
            self._completion_wait = no_wait

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            self.calls += 1
            if self.calls <= 5:
                if self.calls == 5:
                    self.exhausted.set()
                raise AccountCredentialLockTimeoutError()
            assert "continue" in _user_texts(messages)
            self.follow_up_succeeded.set()
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(
                    MessageRole.ASSISTANT,
                    [TextContent("follow-up succeeded")],
                ),
            )

    async def no_wait(_delay: float) -> None:
        return None

    def child_result(
        text: str,
        *,
        state: str | None = None,
        error: bool | None = None,
        status: str | None = None,
        **_kwargs: object,
    ) -> dict[str, object]:
        return {
            "content": [{"type": "text", "text": text}],
            "isError": error if error is not None else state == "failed",
            "structuredContent": {"status": status or state},
        }

    store = ConversationStore(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    backend = Backend()
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=1,
        agent_depth=1,
        agent_instance_id="root:1",
        skill_catalog=SkillCatalog.empty(),
    )
    loop.explicit_finish = True
    flow = await loop._ensure_step_delivery()
    channel = loop._background_owner.conversation_channel
    channel.register_loop("root:1")
    loop._child_run_owner = ChildRunTransitionOwner(
        store, "test-call", explicit_finish=True,
        notification_pending=lambda: flow.has_pending_edge,
    )
    run = asyncio.create_task(
        run_consumer_module.consume_run(
            agent_runner_module.consume_child,
            loop,
            "start",
            child_store=store,
            child_path=str(tmp_path),
            publish=lambda _status: None,
            child_turns=lambda: 0,
            update_turns=lambda _turns: None,
            update_step=lambda _step: None,
            record_tool_call=lambda: None,
            finish_lifecycle=lambda _state, _text: {},
            publish_lifecycle=lambda *_args, **_kwargs: None,
            child_result=child_result,
            error_message=str,
        )
    )
    follow_up: asyncio.Task[bool] | None = None
    try:
        await await_or_fail(backend.exhausted.wait(), what="account retries exhausted")
        produced = await channel.produce_to(
            "root:1",
            pending_delivery_module.PromptInput(
                "continue",
                MessageOrigin.AGENT_SEND,
                asyncio.get_running_loop().time() + 10,
            ),
        )
        assert produced is not None
        follow_up = asyncio.create_task(
            await_or_fail(
                backend.follow_up_succeeded.wait(), what="successful child follow-up"
            )
        )
        done, _ = await await_or_fail(
            asyncio.wait(
                {follow_up, run},
                timeout=10,
                return_when=asyncio.FIRST_COMPLETED,
            ),
            what="child follow-up or terminal result",
        )
        assert follow_up in done, "child terminated before the follow-up succeeded"
        assert follow_up.result() is True
        assert backend.calls == 6
        assert not run.done()
        assert store.agent_lifecycle()["state"] in {"running", "idle"}
    finally:
        if follow_up is not None and not follow_up.done():
            follow_up.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(follow_up, what="cancelled follow-up waiter")
        if not run.done():
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(run, what="cancelled child run")
        elif not run.cancelled():
            run.exception()
        channel.release("root:1")
        await loop.close()


@pytest.mark.asyncio
async def test_non_account_error_still_terminates_child(tmp_path: Path) -> None:
    class Backend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("auth_error", "invalid credentials"),
            )

    store = ConversationStore(tmp_path)
    loop = AgentLoop(Backend(), store, max_turns=1, skill_catalog=SkillCatalog.empty())

    def child_result(text: str, *, state=None, **_kwargs):
        return {
            "content": [{"type": "text", "text": text}],
            "isError": state == "failed",
            "structuredContent": {"status": state},
        }

    try:
        result = await agent_runner_module.consume_child(
            loop,
            "start",
            origin=MessageOrigin.AGENT_PROMPT,
            child_path=str(tmp_path),
            publish=lambda _status: None,
            child_turns=lambda: 0,
            update_turns=lambda _turns: None,
            update_step=lambda _step: None,
            record_tool_call=lambda: None,
            finish_lifecycle=lambda _state, _text: {},
            publish_lifecycle=lambda *_args, **_kwargs: None,
            child_result=child_result,
            error_message=str,
        )
    finally:
        await loop.close()
    assert result["isError"] is True
    assert result["structuredContent"] == {"status": "failed"}


@pytest.mark.asyncio
async def test_idle_child_wakes_for_task_and_child_completion_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    owner = BackgroundAgentOwner(store)
    owner.conversation_channel.register_loop("root:1")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    loop = _ExplicitFinishLoop(registry, owner)
    loop._child_run_owner = ChildRunTransitionOwner(
        store, "test-call", explicit_finish=True,
        notification_pending=lambda: bool(
            loop.step_delivery and loop.step_delivery.has_pending_edge
        ),
    )
    turns: list[MessageOrigin] = []

    async def fake_consume(_loop, _prompt, *, origin, **kwargs):
        await _ack_fake_delivery(store, kwargs)
        if not _prompt and loop.step_delivery.has_pending_edge:
            await loop.step_delivery.prepare_request("terminal_fallback", [])
            await loop.step_delivery.acknowledge_active()
        turns.append(origin)
        if len(turns) < 4:
            kwargs["finish_lifecycle"]("idle", "WAIT")
            return {
                "content": [],
                "isError": False,
                "structuredContent": {"status": "running"},
            }
        return {
            "content": [],
            "isError": False,
            "structuredContent": {"status": "done"},
        }

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            fake_consume,
            loop,
            "work",
            child_store=store,
            child_turns=lambda: len(turns),
            finish_lifecycle=lambda *_: {},
        )
    )
    await asyncio.sleep(0.02)
    # Reads and unrelated notices do not call wake, so they cannot start a turn.
    assert len(turns) == 1
    await owner.conversation_channel.produce_to(
        "root:1",
        pending_delivery_module.PromptInput(
            "follow up",
            MessageOrigin.AGENT_SEND,
            asyncio.get_running_loop().time() + 5,
        ),
    )
    await asyncio.sleep(0.02)
    await owner.conversation_channel.produce_to(
        "root:1",
        pending_delivery_module.NotificationInput(
            "task_exit",
            {
                "origin": "notification",
                "kind": "task_exited",
                "task_id": "task-a",
                "headline": "echo",
                "exit_code": 0,
                "output_tail": "done",
                "background_owner": "run_background",
                "background_phase": "natural_exit",
            },
            dedupe_key="task-a",
        ),
    )
    await asyncio.sleep(0.02)
    await owner.conversation_channel.produce_to(
        "root:1",
        pending_delivery_module.NotificationInput(
            "child_completion",
            store._agent_notification_data(
                "root:1:1",
                child_session_path=str(tmp_path / "child"),
                description="child",
                status="completed",
                text="done",
            ),
            dedupe_key="root:1:1",
        ),
    )
    await asyncio.wait_for(run, 1)
    assert len(turns) == 4
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.parametrize(
    "task_count", [1, 2], ids=["first-task-after-long-idle", "later-task-after-drain"]
)
@pytest.mark.asyncio
async def test_idle_task_safety_timer_restarts_after_tasks_drain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_count: int,
) -> None:
    store = ConversationStore(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    owner = BackgroundAgentOwner(store, finish_gate_task_timeout=5)
    owner.conversation_channel.register_loop("root:1")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    loop = _ExplicitFinishLoop(registry, owner)
    loop._child_run_owner = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)
    now = 0.0
    idle_entries = [asyncio.Event() for _ in range(task_count * 2)]
    idle_releases = [asyncio.Event() for _ in idle_entries]
    safety_calls: asyncio.Queue[tuple[float, asyncio.Event, asyncio.Event]] = (
        asyncio.Queue()
    )
    idle_call = 0

    async def consume(_loop, _prompt, **kwargs):
        kwargs["finish_lifecycle"]("idle", "WAIT")
        return {
            "content": [],
            "isError": False,
            "structuredContent": {"status": "running"},
        }

    async def wait_idle(_wake, _timeout):
        nonlocal idle_call
        call = idle_call
        idle_call += 1
        idle_entries[call].set()
        await asyncio.wait_for(idle_releases[call].wait(), timeout=10)
        return True

    async def controlled_task_deadline(_task_registry, timeout):
        # like the real timer loop: it returns once no task runs
        drained = asyncio.Event()
        returned = asyncio.Event()
        safety_calls.put_nowait((timeout, drained, returned))
        await asyncio.wait_for(drained.wait(), timeout=10)
        returned.set()

    monkeypatch.setattr(
        run_consumer_module,
        "asyncio",
        SimpleNamespace(
            get_running_loop=lambda: SimpleNamespace(time=lambda: now),
            create_task=asyncio.create_task,
            gather=asyncio.gather,
        ),
    )
    monkeypatch.setattr(
        run_consumer_module, "kill_tasks_after_deadline", controlled_task_deadline
    )
    run = asyncio.create_task(
        run_consumer_module.consume_run(
            consume,
            loop,
            "work",
            child_store=store,
            child_turns=lambda: 1,
            finish_lifecycle=lambda *_: {},
            idle_clock=lambda: now,
            idle_wait=wait_idle,
        )
    )
    try:
        await asyncio.wait_for(idle_entries[0].wait(), timeout=10)
        for task_index in range(task_count):
            now += 10
            task_id, _pid = await asyncio.wait_for(
                registry.background_tasks.start(
                    _python("import time; time.sleep(60)"), tmp_path
                ),
                timeout=10,
            )
            idle_releases[task_index * 2].set()
            timeout, drained, returned = await asyncio.wait_for(
                safety_calls.get(), timeout=10
            )

            task = next(
                item
                for item in registry.background_tasks.snapshot()
                if item.task_id == task_id
            )
            assert task.running, "a task started after a long idle was killed at once"
            assert safety_calls.empty()
            assert timeout == owner.finish_gate_task_timeout

            await asyncio.wait_for(
                registry.background_tasks.kill(
                    task_id, cause="test requested task stop"
                ),
                timeout=10,
            )
            drained.set()
            await asyncio.wait_for(returned.wait(), timeout=10)
            if task_index + 1 < task_count:
                await asyncio.wait_for(
                    idle_entries[task_index * 2 + 1].wait(), timeout=10
                )
                idle_releases[task_index * 2 + 1].set()
                await asyncio.wait_for(
                    idle_entries[(task_index + 1) * 2].wait(), timeout=10
                )
    finally:
        run.cancel()
        await asyncio.wait_for(asyncio.gather(run, return_exceptions=True), timeout=10)
        owner.conversation_channel.release("root:1")
        await asyncio.wait_for(registry.close(), timeout=10)
        store.close()


async def _idle_nudge_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    idle_wait,
    fence=None,
    finish_after_calls: int | None = None,
):
    store = ConversationStore(tmp_path)
    store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    owner = BackgroundAgentOwner(store)
    owner.conversation_channel.register_loop("root:1")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    if fence is None:
        fence = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)
    loop = _ExplicitFinishLoop(registry, owner)
    loop._child_run_owner = fence
    prompts: list[str] = []
    notices: list[Message] = []

    async def fake_consume(_loop, prompt, **kwargs):
        notice = kwargs.get("harness_notice_message")
        if isinstance(notice, Message):
            notices.append(notice)
        await _ack_fake_delivery(store, kwargs)
        if not prompt and loop.step_delivery.has_prompt_edge:
            prepared = await loop.step_delivery.prepare_request(
                "terminal_fallback", []
            )
            assert prepared.prompt_id is not None
            prompt = prepared.messages[-1].content[0].text
            await loop.step_delivery.acknowledge_active()
        prompts.append(prompt)
        done = finish_after_calls is not None and len(prompts) >= finish_after_calls
        if not done:
            kwargs["finish_lifecycle"]("idle", "WAIT")
        return {
            "content": [{"type": "text", "text": "done" if done else "WAIT"}],
            "isError": False,
            "structuredContent": {"status": "done" if done else "running"},
        }

    run = asyncio.create_task(
        run_consumer_module.consume_run(
            fake_consume,
            loop,
            "work",
            child_store=store,
            child_turns=lambda: len(prompts),
            finish_lifecycle=lambda *_: {},
            idle_clock=lambda: 0.0,
            idle_wait=idle_wait,
        )
    )
    return run, prompts, notices, owner, registry, store


@pytest.mark.asyncio
async def test_idle_nudge_after_ten_minutes_without_running_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float | None] = []

    async def expire(_wait, timeout):
        waits.append(timeout)
        return False

    run, prompts, notices, owner, registry, store = await _idle_nudge_run(
        tmp_path, monkeypatch, idle_wait=expire, finish_after_calls=3
    )
    await asyncio.wait_for(run, 10)
    assert waits == [600.0]
    assert prompts[1].startswith("you ended your turn without calling `finish`")
    assert [notice.role for notice in notices] == [
        MessageRole.SYSTEM,
        MessageRole.SYSTEM,
    ]
    assert notices[1].content[0].text.startswith("[zeta] idle reminder:")
    assert "user asked" not in notices[1].content[0].text.casefold()
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_idle_nudge_waits_for_task_child_active_turn_and_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Fence:
        finish_waits_for_answer = False

        def __init__(self) -> None:
            self.checks = iter([False, False, False, False, False, True, True])

        async def idle_nudge_eligible(self):
            return next(self.checks)

        async def reserve_idle_nudge(self):
            return next(self.checks)

    waits: list[float | None] = []

    async def wake_then_expire(_wait, timeout):
        waits.append(timeout)
        return len(waits) < 5

    run, prompts, _notices, owner, registry, store = await _idle_nudge_run(
        tmp_path,
        monkeypatch,
        idle_wait=wake_then_expire,
        fence=Fence(),
        finish_after_calls=2,
    )
    await asyncio.wait_for(run, 10)
    assert waits == [None, None, 600.0]
    assert len(prompts) == 2
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_idle_nudge_loses_to_prompt_committed_after_eligibility_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timed_out = False
    eligibility_checked = asyncio.Event()
    prompt_committed = asyncio.Event()
    real_fence: ChildRunTransitionOwner | None = None

    class PromptAfterEligibilityFence:
        finish_waits_for_answer = False

        async def idle_nudge_eligible(self) -> bool:
            assert real_fence is not None
            eligible = await real_fence.idle_nudge_eligible()
            if timed_out and eligible:
                eligibility_checked.set()
                await await_or_fail(prompt_committed.wait(), what="prompt commit")
            return eligible

        async def reserve_idle_nudge(self) -> bool:
            assert real_fence is not None
            eligibility_checked.set()
            await await_or_fail(prompt_committed.wait(), what="prompt commit")
            return await real_fence.reserve_idle_nudge()

    async def expire(_wait, _timeout):
        nonlocal timed_out
        timed_out = True
        return False

    fence = PromptAfterEligibilityFence()
    run, prompts, _notices, owner, registry, store = await _idle_nudge_run(
        tmp_path,
        monkeypatch,
        idle_wait=expire,
        fence=fence,
        finish_after_calls=2,
    )
    real_fence = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)

    async def commit_prompt() -> None:
        await await_or_fail(eligibility_checked.wait(), what="eligibility check")
        await owner.conversation_channel.produce_to(
            "root:1",
            pending_delivery_module.PromptInput(
                "real follow-up",
                MessageOrigin.AGENT_SEND,
                asyncio.get_running_loop().time() + 5,
            ),
        )
        prompt_committed.set()

    commit = asyncio.create_task(commit_prompt())
    await await_or_fail(run, what="idle nudge yields to the committed prompt")
    await await_or_fail(commit, what="join prompt commit")
    assert prompts == ["work", "real follow-up"]
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_idle_wake_resets_nudge_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float | None] = []

    async def wake_then_expire(_wait, timeout):
        waits.append(timeout)
        return len(waits) == 1

    run, prompts, _notices, owner, registry, store = await _idle_nudge_run(
        tmp_path, monkeypatch, idle_wait=wake_then_expire, finish_after_calls=3
    )
    await asyncio.wait_for(run, 1)
    assert waits == [600.0, 600.0]
    assert len(prompts) == 3
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_idle_nudge_stops_after_three_lifetime_nudges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fourth_wait = asyncio.Event()

    async def expire_then_block(wait, timeout):
        if timeout is not None:
            return False
        fourth_wait.set()
        await wait()
        return True

    run, prompts, _notices, owner, registry, store = await _idle_nudge_run(
        tmp_path, monkeypatch, idle_wait=expire_then_block
    )
    await asyncio.wait_for(fourth_wait.wait(), 1)
    assert len(prompts) == 4
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(run, what="cancelled idle run")
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_idle_child_never_auto_finishes_for_time_or_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent.explicit_finish import idle_resource_usage
    from zeta.tools.agent import _status_response

    blocked = asyncio.Event()

    async def expire_then_block(wait, timeout):
        if timeout is not None:
            return False
        blocked.set()
        await wait()
        return True

    run, prompts, _notices, owner, registry, store = await _idle_nudge_run(
        tmp_path, monkeypatch, idle_wait=expire_then_block
    )
    await asyncio.wait_for(blocked.wait(), 1)
    usage = idle_resource_usage([{"state": "idle"}] * 17)
    assert usage == {
        "idle_child_count": 17,
        "idle_child_fd_floor": 51,
        "idle_child_warning": True,
    }
    rows = [
        {
            "handle": f"root:{index}",
            "state": "idle",
            "started_at": "2026-01-01T00:00:00+00:00",
            "finished_at": None,
            "elapsed": 600.0,
            "turns_used": 1,
            "tool_calls": 0,
            "current_step": "idle, waiting for follow-up",
            "depth": 1,
            "agent_type": "worker",
            "description": "work",
            "cwd": "",
            "idle_since": "2026-01-01T00:00:00+00:00",
        }
        for index in range(17)
    ]
    status = _status_response(
        rows,
        offset=0,
        total=17,
        truncated=False,
        next_offset=None,
        finished_omitted=0,
    )
    assert status["structuredContent"]["idle_child_count"] == 17
    assert status["structuredContent"]["idle_child_fd_floor"] == 51
    assert status["structuredContent"]["idle_child_warning"] is True
    assert not run.done()
    assert len(prompts) == 4
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(run, what="cancelled idle run")
    owner.conversation_channel.release("root:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_explicit_finish_refuses_owned_work_until_clear(tmp_path: Path) -> None:
    store, registry, loop = _explicit_finish_registry(tmp_path)
    watcher = asyncio.create_task(_bounded_pending_watcher())
    loop._background_owner.register(
        "root:1:1",
        watcher.cancel,
        watcher,
        parent_store=store,
        description="child-a",
        parent_instance_id="root:1",
    )
    refused = await registry.execute(
        ToolCall("f1", "finish", {"status": "done", "summary": "done"})
    )
    assert refused["isError"] is True
    assert "child-a" in refused["content"][0]["text"]
    loop._background_owner.unregister("root:1:1")
    watcher.cancel()
    await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
    accepted = await registry.execute(
        ToolCall("f2", "finish", {"status": "done", "summary": "done"})
    )
    assert accepted["isError"] is False
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_explicit_finish_twice_rejects_second_call(tmp_path: Path) -> None:
    store, registry, _loop = _explicit_finish_registry(tmp_path)
    first = await registry.execute(
        ToolCall("f1", "finish", {"status": "done", "summary": "done"})
    )
    second = await registry.execute(
        ToolCall("f2", "finish", {"status": "done", "summary": "again"})
    )
    assert first["isError"] is False
    assert second["isError"] is True
    assert "child is finishing" in second["content"][0]["text"]
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_tool_call_after_successful_finish_is_rejected(tmp_path: Path) -> None:
    store, registry, _loop = _explicit_finish_registry(tmp_path)
    await registry.execute(
        ToolCall("f1", "finish", {"status": "done", "summary": "done"})
    )
    result = await registry.execute(
        ToolCall("read-1", "read", {"path": str(tmp_path / "missing")})
    )
    assert result["isError"] is True
    assert "child is finishing" in result["content"][0]["text"]
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_provider_error_after_successful_finish_keeps_report(
    tmp_path: Path,
) -> None:
    class Child(_ExplicitFinishLoop):
        async def run_turn(self, *args, **kwargs):
            call = ToolCall("finish-1", "finish", {"status": "done", "summary": "kept"})
            result = ToolResult(
                call.id,
                "accepted",
                structured_content={"status": "done", "summary": "kept"},
            )
            yield StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=result,
            )
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("server_error", "provider failed"),
            )

    store, registry, _loop = _explicit_finish_registry(tmp_path)
    loop = Child(registry)
    result = await agent_runner_module.consume_child(
        loop,
        "work",
        origin=MessageOrigin.AGENT_PROMPT,
        child_path=str(tmp_path),
        publish=lambda _: None,
        child_turns=lambda: 0,
        update_turns=lambda _: None,
        update_step=lambda _: None,
        record_tool_call=lambda: None,
        finish_lifecycle=lambda *_: {},
        publish_lifecycle=lambda *a, **k: None,
        child_result=lambda text, **kw: {
            "content": [{"text": text}],
            "isError": kw.get("state") == "failed",
            "structuredContent": kw,
        },
        error_message=str,
    )
    assert result["explicitFinishReport"]["status"] == "done"
    assert result["explicitFinishReport"]["summary"] == "kept"
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_parent_exit_cancels_idle_child_subtree_and_cleans_receipts(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store)
    canceled: list[str] = []

    async def waiting() -> None:
        await asyncio.Event().wait()

    child_task = asyncio.create_task(waiting())
    grandchild_task = asyncio.create_task(waiting())
    owner.register(
        "root:1",
        lambda: (canceled.append("root:1"), child_task.cancel()),
        child_task,
        parent_store=store,
        description="idle",
        parent_instance_id=None,
    )
    owner.register(
        "root:1:1",
        lambda: (canceled.append("root:1:1"), grandchild_task.cancel()),
        grandchild_task,
        parent_store=store,
        description="nested",
        parent_instance_id="root:1",
    )
    owner.cancel_all()
    await asyncio.wait_for(owner.wait(), timeout=10)
    assert set(canceled) == {"root:1", "root:1:1"}
    assert not owner.running
    store.close()


def _start_child_lease_holder(
    child: ConversationStore,
    ready: Path,
    stop: Path,
    *,
    append_started: Path | None = None,
    recovery_done: Path | None = None,
    append_finished: Path | None = None,
) -> subprocess.Popen[str]:
    script = """
import os
import sys
import time
from pathlib import Path
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)

store = ConversationStore(Path(sys.argv[1]), session_id=sys.argv[2])
store.activate_runtime_lease()
Path(sys.argv[3]).write_text("ready")
stop = Path(sys.argv[4])
append_started = None if sys.argv[5] == "-" else Path(sys.argv[5])
recovery_done = None if sys.argv[6] == "-" else Path(sys.argv[6])
append_finished = None if sys.argv[7] == "-" else Path(sys.argv[7])
owner_pid = int(sys.argv[8])
deadline = time.monotonic() + 120

def owner_is_alive():
    try:
        os.kill(owner_pid, 0)
    except ProcessLookupError:
        return False
    return True

if append_started is not None:
    index = 0
    while (
        not recovery_done.exists()
        and not stop.exists()
        and owner_is_alive()
        and time.monotonic() < deadline
    ):
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"concurrent append {index}")]),
                MessageOrigin.AGENT_PROMPT,
            )
        )
        index += 1
        if index == 1:
            append_started.write_text("started")
    if recovery_done.exists():
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"concurrent append {index}")]),
                MessageOrigin.AGENT_PROMPT,
            )
        )
        append_finished.write_text("finished")
while (
    not stop.exists()
    and owner_is_alive()
    and time.monotonic() < deadline
):
    time.sleep(0.1)
store.close()
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(child.root_dir),
            child.session_id,
            str(ready),
            str(stop),
            str(append_started) if append_started is not None else "-",
            str(recovery_done) if recovery_done is not None else "-",
            str(append_finished) if append_finished is not None else "-",
            str(os.getpid()),
        ],
        text=True,
    )
    import time

    deadline = time.monotonic() + SPAWN_DEADLINE_SECONDS
    while time.monotonic() < deadline:
        if ready.exists():
            return process
        if process.poll() is not None:
            raise AssertionError(f"lease holder exited with {process.returncode}")
        time.sleep(0.01)
    _reap_lease_holder(process)
    raise AssertionError("lease holder did not become ready")


def _reap_lease_holder(process: subprocess.Popen[str]) -> None:
    """Kill and reap a lease holder so a failed test cannot leave it running."""

    process.kill()
    process.wait(timeout=10)


def _stop_lease_holder(process: subprocess.Popen[str], stop: Path) -> None:
    stop.write_text("stop")
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        _reap_lease_holder(process)
        raise


def _seed_recoverable_child(
    parent: ConversationStore,
    *,
    number: str = "1",
    parent_handle: str = "root",
) -> ConversationStore:
    child = ConversationStore(parent.session_dir / "agents", session_id=number)
    call = ToolCall(
        f"agent-{number}",
        "agent",
        {"prompt": "work", "description": "worker", "background": True},
    )
    parent.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    child.mark_agent_parent(call.id, agent_type="worker")
    child.start_agent_lifecycle(
        model="offline", handle=f"{parent_handle}:{number}",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    parent.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="worker",
        agent_type="worker",
        background=True,
        child_instance_id=f"{parent_handle}:{number}",
        accepts_follow_ups=True,
        explicit_finish=True,
    )
    return child


@pytest.mark.asyncio
async def test_recovery_skips_child_owned_by_other_process(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = _seed_recoverable_child(root)
    dead_child = _seed_recoverable_child(root, number="2")
    seed_child_question(root,
        child_instance_id="root:1", question_id="busy-question", question="wait?"
    )
    seed_child_question(root,
        child_instance_id="root:1:1",
        question_id="busy-descendant-question",
        question="wait?",
    )
    seed_child_question(root,
        child_instance_id="root:2", question_id="dead-question", question="wait?"
    )
    child.close()
    dead_child.close()
    ready = tmp_path / "ready"
    stop = tmp_path / "stop"
    seed_child_idle(root,
        "root:1",
        child_session_path=str(child.session_dir),
        description="worker",
        text="WAIT",
    )
    seed_child_idle(root,
        "root:1:1",
        child_session_path=str(child.session_dir / "agents" / "1"),
        description="worker",
        text="WAIT",
    )
    busy_notice_ids = {
        entry.id
        for entry in root.agent_notifications(pending_only=False)
        if (
            entry.data.get("child_instance_id") == "root:1"
            or str(entry.data.get("child_instance_id", "")).startswith("root:1:")
        )
        and entry.data.get("kind") in {"agent_completion", "child_idle"}
    }
    append_started = tmp_path / "append-started"
    recovery_done = tmp_path / "recovery-done"
    append_finished = tmp_path / "append-finished"
    holder = _start_child_lease_holder(
        child,
        ready,
        stop,
        append_started=append_started,
        recovery_done=recovery_done,
        append_finished=append_finished,
    )
    try:
        for _ in range(500):
            if append_started.exists():
                break
            await asyncio.sleep(0.01)
        assert append_started.exists()

        loop = AgentLoop(FakeBackend([]), root, skill_catalog=SkillCatalog.empty())
        await loop.activate()
        recovery_done.write_text("done")
        for _ in range(500):
            if append_finished.exists():
                break
            await asyncio.sleep(0.01)
        assert append_finished.exists()
        _stop_lease_holder(holder, stop)

        observed = ConversationStore(
            root.session_dir / "agents", session_id="1", _read_only=True
        )
        all_appends = [
            message.content[0].text
            for message in branch_messages(observed)
            if message.role is MessageRole.USER
            and len(message.content) == 1
            and isinstance(message.content[0], TextContent)
            and message.content[0].text.startswith("concurrent append ")
        ]
        observed.close()
        appends_before_recovery_returned = all_appends[:-1]
        assert appends_before_recovery_returned

        assert set(root.agent_children()) == {"root:1"}
        active_questions = {
            entry.data["question_id"]
            for entry in root.agent_notifications()
            if entry.data.get("kind") == "child_question"
        }
        all_notifications = root.agent_notifications(pending_only=False)
        withdrawn_questions = {
            entry.data.get("question_id")
            for entry in all_notifications
            if entry.data.get("kind") == "child_question_withdrawn"
        }
        assert active_questions == {"busy-question", "busy-descendant-question"}
        assert "busy-question" not in withdrawn_questions
        assert "busy-descendant-question" not in withdrawn_questions
        assert "dead-question" in withdrawn_questions

        busy_status_notices = [
            entry
            for entry in all_notifications
            if (
                entry.data.get("child_instance_id") == "root:1"
                or str(entry.data.get("child_instance_id", "")).startswith("root:1:")
            )
            and entry.data.get("kind") in {"agent_completion", "child_idle"}
        ]
        assert {entry.id for entry in busy_status_notices} == busy_notice_ids
        pending_notice_ids = {entry.id for entry in root.agent_notifications()}
        assert busy_notice_ids <= pending_notice_ids
        acknowledged_notice_ids = {
            entry.data["notification_id"]
            for entry in branch_entries(root)
            if entry.type == "notification_ack"
        }
        assert busy_notice_ids.isdisjoint(acknowledged_notice_ids)

        dead_completions = [
            entry
            for entry in all_notifications
            if entry.data.get("kind") == "agent_completion"
            and entry.data.get("child_instance_id") == "root:2"
        ]
        assert len(dead_completions) == 1
        dead_observed = ConversationStore(
            root.session_dir / "agents", session_id="2", _read_only=True
        )
        assert dead_observed.agent_lifecycle()["state"] == "canceled"
        assert dead_observed.agent_canceled() is not None
        dead_observed.close()

        observed = ConversationStore(
            root.session_dir / "agents", session_id="1", _read_only=True
        )
        assert observed.agent_canceled() is None
        all_appends = [
            message.content[0].text
            for message in branch_messages(observed)
            if message.role is MessageRole.USER
            and len(message.content) == 1
            and isinstance(message.content[0], TextContent)
            and message.content[0].text.startswith("concurrent append ")
        ]
        observed.close()
        assert len(all_appends) > len(appends_before_recovery_returned)
        assert all_appends == [
            f"concurrent append {index}" for index in range(len(all_appends))
        ]
        await loop.close()
    finally:
        _stop_lease_holder(holder, stop)
    root.close()

    repaired_root = ConversationStore(tmp_path, session_id="root")
    repaired_loop = AgentLoop(
        FakeBackend([]), repaired_root, skill_catalog=SkillCatalog.empty()
    )
    await repaired_loop.activate()
    assert repaired_root.agent_children() == {}
    repaired_completions = [
        entry
        for entry in repaired_root.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "agent_completion"
    ]
    assert [
        entry.data.get("child_instance_id") for entry in repaired_completions
    ].count("root:1") == 1
    assert [
        entry.data.get("child_instance_id") for entry in repaired_completions
    ].count("root:2") == 1
    assert not [
        entry
        for entry in repaired_root.agent_notifications()
        if entry.data.get("kind") == "child_question"
    ]
    assert {
        entry.data.get("question_id")
        for entry in repaired_root.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "child_question_withdrawn"
    } == {"busy-question", "busy-descendant-question", "dead-question"}
    repaired_child = ConversationStore(
        repaired_root.session_dir / "agents", session_id="1"
    )
    assert repaired_child.agent_canceled() is not None
    repaired_child.close()
    await repaired_loop.close()
    repaired_root.close()


@pytest.mark.asyncio
async def test_recovery_skips_ancestor_when_descendant_is_leased(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = _seed_recoverable_child(root)
    descendant = _seed_recoverable_child(child, number="1", parent_handle="root:1")
    descendant.close()
    child.close()
    ready = tmp_path / "ready"
    stop = tmp_path / "stop"
    holder = _start_child_lease_holder(descendant, ready, stop)
    try:
        loop = AgentLoop(FakeBackend([]), root, skill_catalog=SkillCatalog.empty())
        await loop.activate()
        assert root.agent_children()
        observed = ConversationStore(root.session_dir / "agents", session_id="1")
        assert observed.agent_children()
        assert observed.agent_canceled() is None
        observed.close()
        await loop.close()
    finally:
        _stop_lease_holder(holder, stop)
    root.close()


@pytest.mark.asyncio
async def test_recovery_refresh_never_runs_on_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    child = _seed_recoverable_child(store)
    child.close()
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    owner_thread = threading.get_ident()
    refresh_threads: list[int] = []
    original_before = ConversationStore._before_committed_mutation

    def guarded_refresh_load(target: ConversationStore) -> None:
        refresh_threads.append(threading.get_ident())
        if threading.get_ident() == owner_thread:
            raise RuntimeError("refresh load ran on event-loop thread")
        original_before(target)

    # test-contract: seam private hook proves the refresh worker thread
    monkeypatch.setattr(
        ConversationStore, "_before_committed_mutation", guarded_refresh_load
    )

    await loop.activate()

    assert refresh_threads
    assert owner_thread not in refresh_threads
    await loop.close()


@pytest.mark.asyncio
async def test_idle_child_restart_recovers_as_canceled(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    call = ToolCall(
        "agent-1",
        "agent",
        {"prompt": "work", "description": "worker", "background": True},
    )
    child.mark_agent_parent(call.id, agent_type="worker")
    child.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="work",
    )
    child.update_agent_lifecycle(
        state="idle",
        current_step="idle, waiting for follow-up",
        idle_since="2026-01-01T00:01:00+00:00",
    )
    root.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="worker",
        agent_type="worker",
        background=True,
        child_instance_id="root:1",
        accepts_follow_ups=True,
        explicit_finish=True,
    )
    child.close()
    root.close()
    reopened = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), reopened, skill_catalog=SkillCatalog.empty())
    await loop.activate()
    assert reopened.agent_children() == {}
    recovered = ConversationStore(reopened.session_dir / "agents", session_id="1")
    assert recovered.agent_lifecycle()["state"] == "canceled"
    recovered.close()
    await loop.close()
    reopened.close()


@pytest.mark.asyncio
async def test_explicit_finish_never_enters_run_finish_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)

    class Child(_ExplicitFinishLoop):
        async def run_turn(self, *args, **kwargs):
            yield StreamEvent(StreamEventType.TURN_START)
            message = Message(MessageRole.ASSISTANT, [TextContent("WAIT")])
            yield StreamEvent(
                StreamEventType.TURN_END, message=message, data={"tool_calls": 0}
            )

    loop = Child(registry)
    # test-contract: seam task intentionally stays live until owner cancellation
    watcher = asyncio.create_task(asyncio.Event().wait())
    loop._background_owner.register(
        "root:1:1",
        watcher.cancel,
        watcher,
        parent_store=store,
        description="child",
        parent_instance_id="root:1",
    )

    async def fail_gate(*args, **kwargs):
        raise AssertionError("run_finish_gate entered")

    monkeypatch.setattr(agent_runner_module, "run_finish_gate", fail_gate)
    # A no-tool turn with owned work is idle for opted-in children, not inferred completion.
    result = await agent_runner_module.consume_child(
        loop,
        "work",
        origin=MessageOrigin.AGENT_PROMPT,
        child_path=str(tmp_path),
        publish=lambda _: None,
        child_turns=lambda: 0,
        update_turns=lambda _: None,
        update_step=lambda _: None,
        record_tool_call=lambda: None,
        finish_lifecycle=lambda *_: {},
        publish_lifecycle=lambda *a, **k: None,
        child_result=lambda text, **kw: {
            "content": [{"text": text}],
            "isError": False,
            "structuredContent": {"status": kw.get("status", kw.get("state"))},
        },
        error_message=str,
    )
    assert result["structuredContent"]["status"] == "running"
    watcher.cancel()
    await await_or_fail(
        asyncio.gather(watcher, return_exceptions=True), what="watcher cancellation"
    )
    loop._background_owner.unregister("root:1:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_setting_off_preserves_legacy_finish_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    class Child(_ExplicitFinishLoop):
        async def run_turn(self, *args, **kwargs):
            yield StreamEvent(StreamEventType.TURN_START)
            message = Message(MessageRole.ASSISTANT, [TextContent("done")])
            yield StreamEvent(
                StreamEventType.TURN_END, message=message, data={"tool_calls": 0}
            )

    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(store)
    loop = Child(registry)
    loop.explicit_finish = False
    # test-contract: seam task intentionally stays live until owner cancellation
    watcher = asyncio.create_task(asyncio.Event().wait())
    loop._background_owner.register(
        "root:1:1",
        watcher.cancel,
        watcher,
        parent_store=store,
        description="child",
        parent_instance_id="root:1",
    )

    async def gate(*args, **kwargs):
        nonlocal called
        called = True
        return SimpleNamespace(handoff=None, reason="stopped")

    monkeypatch.setattr(agent_runner_module, "run_finish_gate", gate)
    await agent_runner_module.consume_child(
        loop,
        "work",
        origin=MessageOrigin.AGENT_PROMPT,
        child_path=str(tmp_path),
        publish=lambda _: None,
        child_turns=lambda: 0,
        update_turns=lambda _: None,
        update_step=lambda _: None,
        record_tool_call=lambda: None,
        finish_lifecycle=lambda *_: {},
        publish_lifecycle=lambda *a, **k: None,
        child_result=lambda text, **kw: {
            "content": [{"text": text}],
            "isError": False,
            "structuredContent": kw,
        },
        error_message=str,
    )
    assert called is True
    watcher.cancel()
    await await_or_fail(
        asyncio.gather(watcher, return_exceptions=True), what="watcher cancellation"
    )
    loop._background_owner.unregister("root:1:1")
    await registry.close()
    store.close()


@pytest.mark.asyncio
async def test_agent_cancel_returns_within_bound_when_cleanup_is_stuck(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store)
    release = asyncio.Event()
    watcher = asyncio.create_task(_bounded_event_wait(release))

    def cancel() -> CancellationRequest:
        confirmation = asyncio.create_task(asyncio.sleep(0, result=True))
        return CancellationRequest(confirmation, watcher)

    owner.register("root:1", cancel, watcher)

    assert await await_or_fail(owner.cancel_and_wait("root:1", "unspecified"), what="cancel root:1")

    release.set()
    await asyncio.wait_for(owner.wait(), timeout=10)
    store.close()


@pytest.mark.asyncio
async def test_agent_cancel_reports_failed_confirmation_and_allows_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    registry = ToolRegistry(
        tmp_path,
        session_store=parent_store,
        skill_catalog=SkillCatalog.empty(),
        register_builtin=True,
    )
    owner = BackgroundAgentOwner(parent_store)
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    attempts = 0
    fence = ChildRunTransitionOwner(child_store, "test-call", explicit_finish=True)

    async def fail_confirmation() -> bool:
        raise OSError("durable write failed")

    def cancel() -> CancellationRequest:
        nonlocal attempts
        attempts += 1
        confirmation = asyncio.create_task(
            fail_confirmation() if attempts == 1 else fence.cancel("unspecified")
        )
        return CancellationRequest(confirmation, watcher)

    owner.register("root:1", cancel, watcher, parent_store=parent_store)
    registry._agent_owner = owner
    # test-contract: seam Control the agent status read while exercising cancellation.
    monkeypatch.setattr(
        "zeta.tools.agent._read_agent_status", lambda _: [{"handle": "root:1"}]
    )
    try:
        failed = await registry.execute(
            ToolCall("cancel-1", "agent_cancel", {"handle": "root:1"})
        )
        retried = await registry.execute(
            ToolCall("cancel-2", "agent_cancel", {"handle": "root:1"})
        )

        assert failed["isError"] is True
        assert failed["structuredContent"]["handle"] == "root:1"
        assert failed["structuredContent"]["status"] == "cancellation_failed"
        assert (
            failed["structuredContent"]["confirmation_error"] == "durable write failed"
        )
        assert retried["isError"] is False
        assert retried["structuredContent"]["status"] == "cancellation_confirmed"
        assert attempts == 2
        assert (
            sum(
                entry.type == "terminal_transition"
                for entry in branch_entries(child_store)
            )
            == 1
        )
    finally:
        owner.unregister("root:1")
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
        await registry.close()
        child_store.close()


@pytest.mark.asyncio
async def test_agent_cancel_reports_unconfirmed_on_timeout_without_claiming_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.agent import background_owner

    parent_store = ConversationStore(tmp_path / "parent")
    child_store = ConversationStore(tmp_path / "child")
    registry = ToolRegistry(
        tmp_path,
        session_store=parent_store,
        skill_catalog=SkillCatalog.empty(),
        register_builtin=True,
    )
    owner = BackgroundAgentOwner(parent_store)
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.wait_for(asyncio.Event().wait(), 60))
    release = asyncio.Event()
    wait_started = asyncio.Event()
    wait_gate = asyncio.Event()
    fence = ChildRunTransitionOwner(child_store, "test-call", explicit_finish=True)
    attempts = 0

    async def confirm() -> bool:
        await asyncio.wait_for(release.wait(), 10)
        return await fence.cancel("unspecified")

    def cancel() -> CancellationRequest:
        nonlocal attempts
        attempts += 1
        confirmation = asyncio.create_task(confirm())
        return CancellationRequest(confirmation, watcher)

    owner.register("root:1", cancel, watcher, parent_store=parent_store)
    registry._agent_owner = owner
    original_wait = agent_background_module.asyncio.wait
    first_wait = True
    confirm_timeouts: list[object] = []

    async def controlled_wait(awaitables, *, timeout=None, **kwargs):
        nonlocal first_wait
        # agent_background_module.asyncio is the shared module: the handler
        # owner's own wait (it passes return_when=) must stay real.
        if kwargs:
            return await original_wait(awaitables, timeout=timeout, **kwargs)
        if first_wait:
            first_wait = False
            confirm_timeouts.append(timeout)
            wait_started.set()
            await asyncio.wait_for(wait_gate.wait(), 10)
            return set(), set(awaitables)
        return await original_wait(awaitables, timeout=timeout)

    monkeypatch.setattr(agent_background_module.asyncio, "wait", controlled_wait)
    # test-contract: seam Control the agent status read while exercising cancellation.
    monkeypatch.setattr(
        "zeta.tools.agent._read_agent_status", lambda _: [{"handle": "root:1"}]
    )
    try:
        call = ToolCall("cancel-1", "agent_cancel", {"handle": "root:1"})
        pending = asyncio.create_task(registry.execute(call))
        # wait_for: await_or_fail uses the patched asyncio.wait.
        await asyncio.wait_for(wait_started.wait(), 10)
        assert confirm_timeouts == [background_owner.AGENT_CANCEL_CONFIRM_TIMEOUT_SECONDS]
        wait_gate.set()
        unconfirmed = await asyncio.wait_for(pending, 10)
        assert unconfirmed["isError"] is True
        assert unconfirmed["structuredContent"]["status"] == "cancellation_unconfirmed"
        assert "not confirmed" in unconfirmed["content"][0]["text"]
        rendered = render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(
                    call.id,
                    unconfirmed["content"][0]["text"],
                    is_error=True,
                    structured_content=unconfirmed["structuredContent"],
                ),
            )
        )
        assert rendered is not None
        output = StringIO()
        Console(file=output, width=120, color_system=None).print(rendered)
        assert (
            "agent cancellation not confirmed within "
            f"{background_owner.AGENT_CANCEL_CONFIRM_TIMEOUT_SECONDS:g} seconds; "
            "it may still complete: root:1"
            in output.getvalue()
        )

        release.set()
        retried = await registry.execute(
            ToolCall("cancel-2", "agent_cancel", {"handle": "root:1"})
        )
        assert retried["isError"] is False
        assert retried["structuredContent"]["status"] == "cancellation_confirmed"
        assert attempts == 1
        assert (
            sum(
                entry.type == "terminal_transition"
                for entry in branch_entries(child_store)
            )
            == 1
        )
    finally:
        wait_gate.set()
        owner.unregister("root:1")
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
        await registry.close()
        child_store.close()


@pytest.mark.asyncio
async def test_concurrent_agent_cancel_waiters_share_failed_confirmation(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store)
    release = asyncio.Event()
    watcher = asyncio.create_task(asyncio.wait_for(asyncio.Event().wait(), hang_guard()))
    attempts = 0

    async def fail_confirmation() -> bool:
        await await_or_fail(release.wait(), what="release confirmation")
        raise OSError("durable write failed")

    def cancel() -> CancellationRequest:
        nonlocal attempts
        attempts += 1
        return CancellationRequest(asyncio.create_task(fail_confirmation()), watcher)

    owner.register("root:1", cancel, watcher)
    first = asyncio.create_task(owner.cancel_and_wait("root:1", "unspecified"))
    await asyncio.sleep(0)
    second = asyncio.create_task(owner.cancel_and_wait("root:1", "unspecified"))
    await asyncio.sleep(0)

    assert first.done() is False
    assert second.done() is False
    assert attempts == 1

    release.set()
    outcomes = await await_or_fail(asyncio.gather(first, second), what="both cancel waiters")
    assert [outcome.status for outcome in outcomes] == ["failed", "failed"]
    assert [outcome.error for outcome in outcomes] == [
        "durable write failed",
        "durable write failed",
    ]
    assert attempts == 1

    owner.unregister("root:1")
    watcher.cancel()
    await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="join watcher")
    store.close()


@pytest.mark.asyncio
async def test_agent_cancel_retry_after_waiter_cancellation_reuses_confirmation(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store)
    release = asyncio.Event()
    watcher = asyncio.create_task(asyncio.wait_for(asyncio.Event().wait(), hang_guard()))
    attempts = 0

    async def reject_confirmation() -> bool:
        await await_or_fail(release.wait(), what="release confirmation")
        return False

    def cancel() -> CancellationRequest:
        nonlocal attempts
        attempts += 1
        return CancellationRequest(asyncio.create_task(reject_confirmation()), watcher)

    owner.register("root:1", cancel, watcher)
    first = asyncio.create_task(owner.cancel_and_wait("root:1", "unspecified"))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(first, what="first cancel waiter")

    retry = asyncio.create_task(owner.cancel_and_wait("root:1", "unspecified"))
    await asyncio.sleep(0)
    assert retry.done() is False
    assert attempts == 1

    release.set()
    outcome = await await_or_fail(retry, what="retried cancel")
    assert outcome.status == "unconfirmed"
    assert attempts == 1

    owner.unregister("root:1")
    watcher.cancel()
    await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="join watcher")
    store.close()


@pytest.mark.asyncio
async def test_agent_cancel_propagates_caller_cancellation(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    owner = BackgroundAgentOwner(store)
    release = asyncio.Event()
    watcher = asyncio.create_task(asyncio.wait_for(release.wait(), hang_guard()))

    def cancel() -> asyncio.Task[None]:
        return watcher

    owner.register("root:1", cancel, watcher)
    cancellation = asyncio.create_task(owner.cancel_and_wait("root:1", "unspecified"))
    await asyncio.sleep(0)
    cancellation.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cancellation, timeout=0.1)

    release.set()
    await asyncio.wait_for(owner.wait(), timeout=10)
    store.close()


@pytest.mark.asyncio
async def test_question_close_keeps_recipient_targets_stable_during_cleanup(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    first_child = ConversationStore(tmp_path / "first-child")
    second_child = ConversationStore(tmp_path / "second-child")
    # both recipients hold the open card, so the close writes to both
    for holder in (parent, second_child):
        seed_child_question(holder,
            child_instance_id="root:2", question_id="question", question="done?"
        )
    owner = BackgroundAgentOwner(parent)
    owner.track_store(second_child)
    channel = owner.conversation_channel
    first_flow = pending_delivery_module.StepDeliveryFlow(parent)
    flows = {
        None: first_flow,
        "root:1": pending_delivery_module.StepDeliveryFlow(first_child),
        "root:2": pending_delivery_module.StepDeliveryFlow(second_child),
    }
    for target_id, flow in flows.items():
        channel.register_delivery_flow(target_id, flow)

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    first_produce = first_flow.produce

    async def gated_first_produce(
        item: pending_delivery_module.DeliveryInput,
    ) -> pending_delivery_module.ProducerResult:
        first_started.set()
        await await_or_fail(release_first.wait(), what="release first publication")
        return await first_produce(item)

    first_flow.produce = gated_first_produce  # type: ignore[method-assign]
    closing = asyncio.create_task(channel.close_questions("root:2", reason="finished"))
    await await_or_fail(first_started.wait(), what="first publication starts")
    cleanup_started = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def unregister_second_child() -> None:
        cleanup_started.set()
        await channel.unregister_delivery_flow("root:2")
        cleanup_finished.set()

    cleanup = asyncio.create_task(unregister_second_child())
    await await_or_fail(cleanup_started.wait(), what="cleanup starts")
    try:
        assert not cleanup_finished.is_set()
        release_first.set()
        assert await await_or_fail(closing, what="questions close") == 2
        await await_or_fail(cleanup, what="recipient cleanup completes")
        # the root withdrawal is board-only (closed on arrival), so read every row
        for holder in (parent, second_child):
            assert holder.agent_notifications(pending_only=False)[-1].data["kind"] == (
                "child_question_withdrawn"
            )
    finally:
        release_first.set()
        await await_or_fail(
            asyncio.gather(closing, cleanup, return_exceptions=True), what="drain cleanup tasks"
        )
        parent.close()
        first_child.close()
        second_child.close()


@pytest.mark.asyncio
async def test_wait_with_running_task_wakes_parent_then_accepts_approval(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(tmp_path / "child")
    owner = BackgroundAgentOwner(parent)
    wake = asyncio.Event()
    owner.conversation_channel.set_root_wake(wake.set)
    owner.conversation_channel.register_delivery_flow(
        None,
        pending_delivery_module.StepDeliveryFlow(
            parent, wake_sink=lambda _source: owner.conversation_channel.wake(None)
        ),
    )
    # test-contract: seam task intentionally stays live until owner cancellation
    child_task = asyncio.create_task(asyncio.Event().wait())
    owner.register(
        "root:1",
        child_task.cancel,
        child_task,
        parent_store=parent,
        active_store=child,
        parent_instance_id=None,
        description="review",
    )
    bind_notice_owner(owner, child, "root:1")
    await owner.conversation_channel.publish_idle(
        child_instance_id="root:1",
        child_session_path=str(child.session_dir),
        description="review",
        text="WAIT",
    )
    await asyncio.wait_for(wake.wait(), timeout=10)
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="review",
        background=True,
        child_instance_id="root:1",
        accepts_follow_ups=True,
        explicit_finish=True,
    )
    owner.conversation_channel.register_delivery_flow(
        "root:1", pending_delivery_module.StepDeliveryFlow(child)
    )
    assert isinstance(await send_to_run(
        parent,
        "root:1",
        "approved",
        owner=owner,
        channel=owner.conversation_channel,
    ), FollowUpQueued)
    assert (await asyncio.to_thread(child.pending_prompts))[0].data["text"] == "approved"
    owner.cancel_subtree("root:1")
    await asyncio.wait_for(owner.wait(), timeout=10)


@pytest.mark.asyncio
async def test_idle_notification_wakes_waiting_parent_without_polling(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(tmp_path / "child")
    owner = BackgroundAgentOwner(parent)
    woke: list[bool] = []
    owner.conversation_channel.set_root_wake(lambda: woke.append(True))
    seed_child_question(parent,
        child_instance_id="root:1", question_id="q1", question="approve?"
    )
    owner.conversation_channel.register_delivery_flow(
        None,
        pending_delivery_module.StepDeliveryFlow(
            parent, wake_sink=lambda _source: owner.conversation_channel.wake(None)
        ),
    )
    bind_notice_owner(owner, child, "root:1")
    await owner.conversation_channel.publish_idle(
        child_instance_id="root:1",
        child_session_path=str(child.session_dir),
        description="review",
        text="x" * 20_000,
    )
    notice = parent.agent_notifications()[-1]
    assert notice.data["kind"] == "child_idle"
    assert notice.data["status"] == "child_idle"
    assert "ask_parent_question_id" not in notice.data
    assert len(notice.data["text"]) <= 10_000
    assert woke == [True]


def test_child_idle_then_terminal_receipt_is_appended_and_delivered_once(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_child_idle(store,
        "root:1", child_session_path="/child", description="review", text="WAIT"
    )
    first, appended = seed_completion_once(store,
        "root:1",
        child_session_path="/child",
        description="review",
        status="completed",
        text="done",
    )
    again, appended_again = seed_completion_once(store,
        "root:1",
        child_session_path="/child",
        description="review",
        status="completed",
        text="duplicate",
    )
    assert appended is True and appended_again is False and first.id == again.id
    assert [item.data["kind"] for item in store.agent_notifications()] == [
        "child_idle",
        "agent_completion",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("with_grandchild", "wake_before_cancel"),
    [(False, False), (True, False), (True, True)],
    ids=["no-grandchild", "live-grandchild", "after-agent-send"],
)
async def test_cancel_confirmed_makes_idle_child_tree_terminal_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_grandchild: bool,
    wake_before_cancel: bool,
) -> None:
    backend = CancelIdleTreeBackend(with_grandchild=with_grandchild)
    loop_thread = threading.get_ident()
    cancellation_write_threads: list[int] = []
    mark_agent_canceled = ConversationStore.mark_agent_canceled

    @wraps(mark_agent_canceled)
    def observe_cancellation_write(
        child_store: ConversationStore, parent_tool_call_id: str, **kwargs
    ) -> None:
        if parent_tool_call_id == "start-child":
            cancellation_write_threads.append(threading.get_ident())
        mark_agent_canceled(child_store, parent_tool_call_id, **kwargs)

    monkeypatch.setattr(
        ConversationStore, "mark_agent_canceled", observe_cancellation_write
    )
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    transition_idle = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        transition_idle(child_store)
        lifecycle = child_store.agent_lifecycle() or {}
        handle = lifecycle.get("handle")
        if isinstance(handle, str) and handle.count(":") == 1:
            backend.child_idle.set()

    # test-contract: seam observes the exact idle transition without a sleep
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        max_agent_depth=3,
    )
    loop.explicit_finish = True
    child_store: ConversationStore | None = None
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.child_idle.wait(), 10)
        child_handle = _run_handle_from_receipt(store)
        child_path = Path(store.agent_children()[child_handle]["child_session_path"])
        grandchild_handle: str | None = None
        grandchild_path: Path | None = None
        if with_grandchild:
            await asyncio.wait_for(backend.question_seen.wait(), 10)
            child_store = ConversationStore(
                child_path.parent, session_id=child_path.name, _read_only=True
            )
            grandchild_handle = next(iter(child_store.agent_children()))
            assert grandchild_handle.startswith(f"{child_handle}:")
            grandchild_path = Path(
                child_store.agent_children()[grandchild_handle]["child_session_path"]
            )
            assert any(
                entry.type == "notification"
                and entry.data.get("kind") == "child_question"
                and entry.data.get("status") == "pending"
                for entry in branch_entries(child_store)
            )
        if child_store is not None:
            child_store.close()
            child_store = None

        if wake_before_cancel:
            backend.child_idle.clear()
            sent = await loop.tool_registry.execute(
                ToolCall(
                    "wake-before-cancel",
                    "agent_send",
                    {"child_instance_id": child_handle, "message": "wake child"},
                )
            )
            assert sent["isError"] is False, sent["content"]
            await asyncio.wait_for(backend.follow_up_seen.wait(), 10)
            await asyncio.wait_for(backend.child_idle.wait(), 10)

        canceled = await loop.tool_registry.execute(
            ToolCall("cancel-idle-child", "agent_cancel", {"handle": child_handle})
        )
        assert canceled["structuredContent"]["status"] == "cancellation_confirmed"
        status = await loop.tool_registry.execute(
            ToolCall("canceled-idle-status", "agent_status", {"handle": child_handle})
        )
        child_status = status["structuredContent"]["children"][0]
        assert child_status["state"] == "canceled"
        assert child_status["finished_at"] is not None
        assert cancellation_write_threads
        assert all(thread != loop_thread for thread in cancellation_write_threads)

        await asyncio.wait_for(loop._background_owner.wait(), 10)
        canceled_store = ConversationStore(
            child_path.parent, session_id=child_path.name, _read_only=True
        )
        try:
            canceled_lifecycle = canceled_store.agent_lifecycle() or {}
        finally:
            canceled_store.close()
        receipt = store.agent_notifications(pending_only=False)[-1].data
        assert canceled_lifecycle.get("final_result_is_receipt") is True
        assert canceled_lifecycle["final_result"] == receipt["text"]
        assert canceled_lifecycle["turns_used"] == receipt["stats"]["turns_used"] > 0
        if grandchild_path is not None:
            grandchild_store = ConversationStore(
                grandchild_path.parent,
                session_id=grandchild_path.name,
                _read_only=True,
            )
            try:
                descendant = grandchild_store.agent_lifecycle() or {}
                assert descendant["state"] == "canceled"
                assert descendant["finished_at"] is not None
            finally:
                grandchild_store.close()
    finally:
        loop._background_owner.cancel_all()
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        await loop.close()
        if child_store is not None:
            child_store.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("commit_deadline", "outcome"),
    [(None, "delivered"), (0.2, "timed_out")],
    ids=["lock-held-past-old-1s-deadline", "lock-held-past-deadline"],
)
async def test_agent_send_outcome_matches_child_store_when_lock_is_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    commit_deadline: float | None,
    outcome: str,
) -> None:
    """A child append holds its store lock across fsync, which took 1.1 s on a loaded host.

    Either the send waits the lock out and delivers, or it reports a timeout and
    writes nothing, so a retry cannot deliver the prompt twice.
    """
    backend = CancelIdleTreeBackend(with_grandchild=False)
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    real_deadline = pending_delivery_module.AGENT_SEND_COMMIT_TIMEOUT_SECONDS
    if commit_deadline is not None:
        monkeypatch.setattr(
            pending_delivery_module, "AGENT_SEND_COMMIT_TIMEOUT_SECONDS", commit_deadline
        )
    transition_idle = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        transition_idle(child_store)
        lifecycle = child_store.agent_lifecycle() or {}
        handle = lifecycle.get("handle")
        # The first idle comes before the immediate finish reminder turn, whose store
        # writes would land inside the lock hold; wait until that turn has run.
        if isinstance(handle, str) and handle.count(":") == 1 and backend.calls["child"] >= 2:
            backend.child_idle.set()

    # test-contract: seam observes the exact idle transition without a sleep
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        max_agent_depth=3,
    )
    loop.explicit_finish = True
    lock_fd: int | None = None
    release: threading.Timer | None = None
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.child_idle.wait(), 10)
        child_handle = _run_handle_from_receipt(store)
        child_path = Path(store.agent_children()[child_handle]["child_session_path"])
        lock_fd = os.open(child_path / ".lock", os.O_RDWR | os.O_CREAT)
        await asyncio.wait_for(
            asyncio.to_thread(fcntl.flock, lock_fd, fcntl.LOCK_EX), 10
        )
        # test-contract: latency the child's store lock stays held past the commit deadline
        # A thread releases it: the in-process child's store writes block the loop
        # thread while the lock is held, so a loop timer could never fire.
        release = threading.Timer(
            1.25 if outcome == "delivered" else 0.5, fcntl.flock, (lock_fd, fcntl.LOCK_UN)
        )
        release.start()
        backend.child_idle.clear()
        sent = await loop.tool_registry.execute(
            ToolCall(
                "send-while-locked",
                "agent_send",
                {"child_instance_id": child_handle, "message": "wake child"},
            )
        )
        if outcome == "delivered":
            assert sent["isError"] is False, sent["content"]
            await asyncio.wait_for(backend.follow_up_seen.wait(), 10)
        else:
            assert sent["isError"] is True
            assert "timed out before the queue could be changed" in (
                sent["content"][0]["text"]
            )
            # A second send queues behind any late append of the first, so once
            # it is committed the child's log shows whether the first was written.
            monkeypatch.setattr(
                pending_delivery_module, "AGENT_SEND_COMMIT_TIMEOUT_SECONDS", real_deadline
            )
            backend.child_idle.clear()
            settled = await loop.tool_registry.execute(
                ToolCall(
                    "settle",
                    "agent_send",
                    {"child_instance_id": child_handle, "message": "settle"},
                )
            )
            assert settled["isError"] is False, settled["content"]
            await asyncio.wait_for(backend.child_idle.wait(), 10)
            child_store = ConversationStore(
                child_path.parent, session_id=child_path.name, _read_only=True
            )
            try:
                assert [
                    entry.data["text"]
                    for entry in resident_entries(child_store)
                    if entry.type == "pending_prompt"
                ] == ["settle"]
            finally:
                child_store.close()
            assert not backend.follow_up_seen.is_set()
    finally:
        if release is not None:
            release.cancel()
            release.join(10)
        if lock_fd is not None:
            os.close(lock_fd)
        loop._background_owner.cancel_all()
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("confirm_deadline", "reported"),
    [(None, "cancellation_confirmed"), (0.2, "cancellation_unconfirmed")],
    ids=["lock-held-past-old-1s-deadline", "lock-held-past-deadline"],
)
async def test_agent_cancel_report_matches_final_state_when_lock_is_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    confirm_deadline: float | None,
    reported: str,
) -> None:
    """The cancel confirm writes the child's store, so a held lock delays it.

    Either the cancel is confirmed, or the result says it may still complete,
    because the confirmation keeps running and the child ends canceled.
    """
    from zeta.agent import background_owner

    backend = CancelIdleTreeBackend(with_grandchild=False)
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    if confirm_deadline is not None:
        # test-contract: seam a short confirm wait keeps the held-lock row fast
        monkeypatch.setattr(
            background_owner, "AGENT_CANCEL_CONFIRM_TIMEOUT_SECONDS", confirm_deadline
        )
    transition_idle = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        transition_idle(child_store)
        lifecycle = child_store.agent_lifecycle() or {}
        handle = lifecycle.get("handle")
        # The first idle comes before the immediate finish reminder turn, whose store
        # writes would land inside the lock hold; wait until that turn has run.
        if isinstance(handle, str) and handle.count(":") == 1 and backend.calls["child"] >= 2:
            backend.child_idle.set()

    # test-contract: seam observes the exact idle transition without a sleep
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        max_agent_depth=3,
    )
    loop.explicit_finish = True
    lock_fd: int | None = None
    release: threading.Timer | None = None
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.child_idle.wait(), 10)
        child_handle = _run_handle_from_receipt(store)
        child_path = Path(store.agent_children()[child_handle]["child_session_path"])
        lock_fd = os.open(child_path / ".lock", os.O_RDWR | os.O_CREAT)
        await asyncio.wait_for(
            asyncio.to_thread(fcntl.flock, lock_fd, fcntl.LOCK_EX), 10
        )
        # The deadline row releases at 2 s, past its 0.2 s confirm wait, so a lost
        # confirm timeout fails an assertion instead of hanging.
        release_after = 1.25 if reported == "cancellation_confirmed" else 2.0
        # test-contract: latency the child's store lock stays held past the confirm wait
        # A thread releases it: the in-process child's store writes block the loop
        # thread while the lock is held, so a loop timer could never fire.
        release = threading.Timer(release_after, fcntl.flock, (lock_fd, fcntl.LOCK_UN))
        release.start()
        canceled = await loop.tool_registry.execute(
            ToolCall("cancel-while-locked", "agent_cancel", {"handle": child_handle})
        )
        assert canceled["structuredContent"]["status"] == reported, canceled["content"]
        if reported == "cancellation_unconfirmed":
            assert "may still complete" in canceled["content"][0]["text"]
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        status = await loop.tool_registry.execute(
            ToolCall("canceled-status", "agent_status", {"handle": child_handle})
        )
        child_status = status["structuredContent"]["children"][0]
        assert child_status["state"] == "canceled"
    finally:
        if release is not None:
            release.cancel()
            release.join(10)
        if lock_fd is not None:
            os.close(lock_fd)
        loop._background_owner.cancel_all()
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_cancel_retries_lifecycle_write_after_child_run_owner_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = CancelIdleTreeBackend(with_grandchild=True)
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    transition_idle = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        transition_idle(child_store)
        lifecycle = child_store.agent_lifecycle() or {}
        handle = lifecycle.get("handle")
        if isinstance(handle, str) and handle.count(":") == 1:
            backend.child_idle.set()

    # test-contract: seam observe the target child's exact idle transition
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    mark_agent_canceled = ConversationStore.mark_agent_canceled
    admit_abort = AgentLoop.admit_abort
    child_handle: str | None = None
    write_attempts = 0
    cleanup_calls = 0

    @wraps(mark_agent_canceled)
    def fail_first_lifecycle_write(
        child_store: ConversationStore, parent_tool_call_id: str, **kwargs
    ) -> None:
        nonlocal write_attempts
        lifecycle = child_store.agent_lifecycle() or {}
        if lifecycle.get("handle") == child_handle:
            write_attempts += 1
            if write_attempts == 1:
                raise OSError("durable lifecycle write failed")
        mark_agent_canceled(child_store, parent_tool_call_id, **kwargs)

    def count_child_cleanup(child_loop: AgentLoop) -> None:
        nonlocal cleanup_calls
        lifecycle = child_loop.store.agent_lifecycle() or {}
        if lifecycle.get("handle") == child_handle:
            cleanup_calls += 1
        admit_abort(child_loop)

    monkeypatch.setattr(
        ConversationStore, "mark_agent_canceled", fail_first_lifecycle_write
    )
    monkeypatch.setattr(AgentLoop, "admit_abort", count_child_cleanup)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        max_agent_depth=3,
    )
    loop.explicit_finish = True
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.child_idle.wait(), 10)
        await asyncio.wait_for(backend.question_seen.wait(), 10)
        child_handle = _run_handle_from_receipt(store)
        child_path = Path(store.agent_children()[child_handle]["child_session_path"])
        child_store = ConversationStore(
            child_path.parent, session_id=child_path.name, _read_only=True
        )
        try:
            grandchild_handle = next(iter(child_store.agent_children()))
        finally:
            child_store.close()

        first = await loop.tool_registry.execute(
            ToolCall("cancel-fails", "agent_cancel", {"handle": child_handle})
        )
        assert first["structuredContent"]["status"] == "cancellation_failed"
        assert first["structuredContent"]["confirmation_error"] == (
            "durable lifecycle write failed"
        )
        assert write_attempts == 1
        assert cleanup_calls == 0

        second = await loop.tool_registry.execute(
            ToolCall("cancel-retries", "agent_cancel", {"handle": child_handle})
        )
        assert second["structuredContent"]["status"] == "cancellation_confirmed"
        assert write_attempts == 2
        status = await loop.tool_registry.execute(
            ToolCall("status-after-retry", "agent_status", {"handle": child_handle})
        )
        assert status["structuredContent"]["children"][0]["state"] == "canceled"

        try:
            await asyncio.wait_for(loop._background_owner.wait(), 10)
        except TimeoutError:
            pytest.fail(
                "canceled subtree did not drain: "
                f"{loop._background_owner.active_instance_ids}"
            )
        assert cleanup_calls == 1
        assert child_handle not in loop._background_owner.active_instance_ids
        assert grandchild_handle not in loop._background_owner.active_instance_ids
        third = await loop.tool_registry.execute(
            ToolCall("cancel-again", "agent_cancel", {"handle": child_handle})
        )
        assert third["structuredContent"]["status"] == "already_finished"
        assert cleanup_calls == 1
    finally:
        loop._background_owner.cancel_all()
        try:
            await asyncio.wait_for(loop._background_owner.wait(), 10)
        except TimeoutError:
            # test-contract: seam drain old code that cannot retry cancellation
            watchers = tuple(loop._background_owner._watchers.values())
            for watcher in watchers:
                watcher.cancel()
            await asyncio.wait_for(
                asyncio.gather(*watchers, return_exceptions=True), 10
            )
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_write_fails", [False, True], ids=["writes", "fails"])
async def test_concurrent_cancel_requests_write_once_and_retry_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_write_fails: bool,
) -> None:
    backend = NestedBlockingBackend()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    event_loop = asyncio.get_running_loop()
    previous_handler = event_loop.get_exception_handler()
    loop_errors: list[dict[str, object]] = []
    event_loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    writes: list[str] = []
    first_write_entered = asyncio.Event()
    second_write_entered = asyncio.Event()
    release_first_write = asyncio.Event()
    target_id: str | None = None
    cleanup_calls = 0
    original_write = ConversationStore.mark_agent_canceled_async
    admit_abort = AgentLoop.admit_abort

    async def hold_first_cancel_write(
        child_store: ConversationStore, parent_tool_call_id: str, **kwargs
    ) -> None:
        if parent_tool_call_id != "grandchild":
            return await original_write(child_store, parent_tool_call_id, **kwargs)
        writes.append("mark_agent_canceled")
        if len(writes) == 1:
            first_write_entered.set()
            await asyncio.wait_for(release_first_write.wait(), 10)
            if first_write_fails:
                raise OSError("durable lifecycle write failed")
        else:
            second_write_entered.set()
        return await original_write(child_store, parent_tool_call_id, **kwargs)

    def count_cleanup(child_loop: AgentLoop) -> None:
        nonlocal cleanup_calls
        if child_loop.agent_instance_id == target_id:
            cleanup_calls += 1
        admit_abort(child_loop)

    # test-contract: seam hold the grandchild's durable cancel write at its await
    monkeypatch.setattr(
        ConversationStore, "mark_agent_canceled_async", hold_first_cancel_write
    )
    monkeypatch.setattr(AgentLoop, "admit_abort", count_cleanup)
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await asyncio.wait_for(backend.grandchild_started.wait(), 10)
        owner = loop._background_owner
        target_id = next(
            instance_id
            for instance_id, parent_id in owner._parent_ids.items()
            if parent_id in owner._cancellers
        )
        request_child_cancel = owner._cancellers[target_id]
        # The parent's cleanup route, then the child's own abort route.
        (first,) = owner.cancel_subtree(target_id)
        await asyncio.wait_for(first_write_entered.wait(), 10)
        second = request_child_cancel()
        second_write = asyncio.create_task(
            asyncio.wait_for(second_write_entered.wait(), 10)
        )
        try:
            await asyncio.wait(
                (second.confirmation, second_write),
                timeout=10,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            second_write.cancel()
            await asyncio.wait_for(
                asyncio.gather(second_write, return_exceptions=True), 10
            )
        assert writes == ["mark_agent_canceled"], "second request wrote again"
        assert await asyncio.wait_for(second.confirmation, 10) is False
        await asyncio.wait_for(second.cleanup, 10)
        assert cleanup_calls == 0

        release_first_write.set()
        if first_write_fails:
            with pytest.raises(OSError, match="durable lifecycle write failed"):
                await asyncio.wait_for(first.task, 10)
            assert cleanup_calls == 0
            retry = request_child_cancel()
            assert await asyncio.wait_for(retry.confirmation, 10) is True
            await asyncio.wait_for(retry.cleanup, 10)
            assert writes == ["mark_agent_canceled"] * 2
        else:
            assert await asyncio.wait_for(first.task, 10) is True
            assert writes == ["mark_agent_canceled"]
        await asyncio.wait_for(
            asyncio.gather(*tuple(owner._cancellation_tasks), return_exceptions=True),
            10,
        )
        assert cleanup_calls == 1
        child_store = ConversationStore(
            store.session_dir / "agents", session_id="1", _read_only=True
        )
        grandchild_store = ConversationStore(
            child_store.session_dir / "agents", session_id="1", _read_only=True
        )
        try:
            assert grandchild_store.agent_canceled() == {
                "tool_call_id": "grandchild",
                "content": "tool execution canceled",
            }
        finally:
            grandchild_store.close()
            child_store.close()
        loop.abort()
        await asyncio.wait_for(task, 10)
        gc.collect()
        assert loop_errors == []
    finally:
        release_first_write.set()
        backend.release_grandchild.set()
        loop.abort()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        try:
            await loop.close()
        finally:
            store.close()
            event_loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_refused_finish_keeps_idle_parent_live_for_every_delivery_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = IdleParentRoutingBackend()
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    lead_idle = asyncio.Event()
    lead_idle_count = 0
    transition_idle = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        nonlocal lead_idle_count
        transition_idle(child_store)
        lifecycle = child_store.agent_lifecycle() or {}
        handle = lifecycle.get("handle")
        if isinstance(handle, str) and handle.count(":") == 1:
            lead_idle_count += 1
            lead_idle.set()

    # test-contract: seam observes the exact idle transition without a sleep
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    lead_parked = asyncio.Event()
    commit_storage_command = ConversationStore._commit_storage_command

    async def observe_park(child_store: ConversationStore, command):
        result = await commit_storage_command(child_store, command)
        lifecycle = child_store.agent_lifecycle() or {}
        handle = lifecycle.get("handle")
        if lifecycle.get("state") == "parked" and isinstance(handle, str) and handle.count(":") == 1:
            lead_parked.set()
        return result

    # test-contract: seam observes the lead's exact park commit without a sleep
    monkeypatch.setattr(ConversationStore, "_commit_storage_command", observe_park)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        max_agent_depth=3,
    )
    loop.explicit_finish = True
    wakes: list[str | None] = []
    wake = loop._background_owner.conversation_channel.wake

    def observe_wake(instance_id: str | None) -> None:
        wakes.append(instance_id)
        wake(instance_id)

    # test-contract: seam counts wake attempts after public terminal rejection
    monkeypatch.setattr(loop._background_owner.conversation_channel, "wake", observe_wake)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(lead_idle.wait(), 10)
        lead_handle = _run_handle_from_receipt(store)
        worker_handle = next(
            handle
            for handle in loop._background_owner.active_instance_ids
            if handle.startswith(f"{lead_handle}:")
        )
        lead_store = loop._background_owner.parent_store(worker_handle, store)
        refused_finish = lead_store.tool_result("refused-lead-finish")
        assert refused_finish is not None and refused_finish.is_error
        marker = store.agent_children()[lead_handle]
        assert marker["background"] is True
        assert marker["accepts_follow_ups"] is True
        assert lead_handle in loop._background_owner.active_instance_ids
        assert not any(
            entry.type == "pending_queue_closed" for entry in branch_entries(lead_store)
        )

        lead_idle.clear()
        lead_parked.clear()
        sent_after_refusal = await loop.tool_registry.execute(
            ToolCall(
                "send-after-refusal",
                "agent_send",
                {
                    "child_instance_id": lead_handle,
                    "message": "after refused finish",
                },
            )
        )
        assert sent_after_refusal["isError"] is False, sent_after_refusal
        await asyncio.wait_for(backend.lead_follow_up_seen.wait(), 10)
        await asyncio.wait_for(lead_idle.wait(), 10)
        assert lead_idle_count >= 2
        await await_or_fail(lead_parked.wait(), what="lead parks on its running worker")

        # A live explicit-finish consumer stays parked, so no public action closes
        # its episode. Recreate the historical mid-run closed row with the
        # non-sealing finish intent (the real child-store mid-run closer): a
        # close does not seal the run, so the next agent_send must still be
        # accepted. A closed queue is not an ended run.
        close_flow = pending_delivery_module.StepDeliveryFlow(lead_store)
        terminal = await close_flow.admit_terminal("finish")
        assert terminal.closed_empty is True
        status = await loop.tool_registry.execute(
            ToolCall("lead-status", "agent_status", {"handle": lead_handle})
        )
        # The lead still owns its running worker, so it stays parked, not ended.
        assert status["structuredContent"]["children"][0]["state"] == "parked"
        assert any(entry.type == "pending_queue_closed" for entry in branch_entries(lead_store))

        backend.lead_follow_up_seen.clear()
        lead_idle.clear()
        sent = await loop.tool_registry.execute(
            ToolCall(
                "send-follow-up",
                "agent_send",
                {"child_instance_id": lead_handle, "message": "follow up"},
            )
        )
        assert sent["isError"] is False, sent
        await asyncio.wait_for(backend.lead_follow_up_seen.wait(), 10)
        await asyncio.wait_for(lead_idle.wait(), 10)
        assert lead_idle_count >= 3

        backend.release_worker_question.set()
        await asyncio.wait_for(backend.lead_question_seen.wait(), 10)
        questions = [
            entry
            for entry in branch_entries(lead_store)
            if entry.type == "notification"
            and entry.data.get("kind") == "child_question"
        ]
        assert len(questions) == 1
        assert "orphaned_from" not in questions[0].data
        question_data = questions[0].data
        assert isinstance(await send_to_run(
            lead_store, worker_handle, f"Re {question_data['question_id']}: continue",
            owner=loop._background_owner, channel=loop._background_owner.conversation_channel,
        ), FollowUpQueued)
        await asyncio.wait_for(backend.lead_completion_seen.wait(), 10)
        assert not any(
            entry.type == "notification" and entry.data.get("kind") == "child_question"
            for entry in branch_entries(store)
        )

        canceled = await loop.tool_registry.execute(
            ToolCall("cancel-lead", "agent_cancel", {"handle": lead_handle})
        )
        assert canceled["isError"] is False
        await await_or_fail(loop._background_owner.wait(), what="nested routes settle")
        terminal = await loop.tool_registry.execute(
            ToolCall("dead-lead-status", "agent_status", {"handle": lead_handle})
        )
        assert terminal["structuredContent"]["children"][0]["state"] != "idle"
        rows_before = [
            entry.type
            for entry in branch_entries(lead_store)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ]
        calls_before = backend.calls["lead"]
        wakes_before = list(wakes)
        rejected = await loop.tool_registry.execute(
            ToolCall(
                "send-after-cancel",
                "agent_send",
                {"child_instance_id": lead_handle, "message": "do not revive"},
            )
        )
        assert rejected["isError"] is True
        assert "no live run/child" in rejected["content"][0]["text"]
        assert backend.calls["lead"] == calls_before
        assert wakes == wakes_before
        assert [
            entry.type
            for entry in branch_entries(lead_store)
            if entry.type in {"pending_prompt", "pending_queue_closed"}
        ] == rows_before
    finally:
        backend.release_worker_question.set()
        loop._background_owner.cancel_all()
        try:
            await await_or_fail(loop.close(), what="close nested routing test")
        finally:
            store.close()


class _ReusedFinishIdBackend(OfflineBackend):
    """A child refuses one finish, then sends an accepted report under the same call id."""

    def __init__(self) -> None:
        self.child_calls = 0
        self.reused_finish_sent = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        child = any(
            isinstance(block, TextContent) and block.text == "child prompt"
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
        )
        blocks: list[TextContent | ToolUseContent] = []
        if not child and not any(message.tool_result for message in messages):
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "start-child",
                        "agent",
                        {
                            "prompt": "child prompt",
                            "description": "child",
                            "agent_type": "run",
                            "background": True,
                        },
                    )
                )
            ]
        elif child:
            self.child_calls += 1
            # The first report is invalid, so its refusal is stored for the id.
            status = {1: "bogus", 2: "done"}.get(self.child_calls)
            if status is not None:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "finish-reused",
                            "finish",
                            {"status": status, "summary": "child done"},
                        )
                    )
                ]
            if self.child_calls == 2:
                self.reused_finish_sent.set()
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.asyncio
async def test_finish_under_a_call_id_with_a_stored_result_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ZETA-589: the visible result of a reused finish id and the run's winner agree."""
    backend = _ReusedFinishIdBackend()
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    child_idle = asyncio.Event()
    transition_idle = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        transition_idle(child_store)
        if backend.reused_finish_sent.is_set():
            child_idle.set()

    # test-contract: seam observes the exact idle transition without a sleep
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    loop.explicit_finish = True
    body_passed = False
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(child_idle.wait(), what="child idle after reused finish")
        handle = _run_handle_from_receipt(store)
        child_path = Path(store.agent_children()[handle]["child_session_path"])
        child_store = ConversationStore(child_path.parent, session_id=child_path.name)
        try:
            shown = child_store.tool_result("finish-reused")
        finally:
            child_store.close()
        assert shown is not None and shown.is_error
        status = await loop.tool_registry.execute(
            ToolCall("child-status", "agent_status", {"handle": handle})
        )
        assert status["structuredContent"]["children"][0]["state"] == "idle"
        # The run shows a refusal, so it is still live and a cancel must end it.
        canceled = await loop.tool_registry.execute(
            ToolCall("cancel-child", "agent_cancel", {"handle": handle})
        )
        assert canceled["isError"] is False, canceled
        assert "already_finished" not in canceled["content"][0]["text"], canceled
        await await_or_fail(
            loop._background_owner.wait(), what="canceled child settles"
        )
        body_passed = True
    finally:
        loop._background_owner.cancel_all()
        try:
            await await_or_fail(loop.close(), what="close reused finish id test")
        except pytest.fail.Exception:
            # A stuck close is the same bug; keep the body's failure as the report.
            if body_passed:
                raise
        finally:
            store.close()


class _QuietReplyChildBackend(OfflineBackend):
    """Root starts one explicit-finish child; the child answers a follow-up quietly."""

    def __init__(self, follow_up_reply: list[TextContent]) -> None:
        self.follow_up_reply = follow_up_reply
        self.root_calls = 0
        self.follow_up_answered = asyncio.Event()
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        user_texts = [
            block.text
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]
        blocks: list[TextContent | ToolUseContent]
        if "quiet child prompt" in user_texts:
            if any("quiet follow up" in text for text in user_texts):
                blocks = list(self.follow_up_reply)
                self.follow_up_answered.set()
            else:
                self.child_started.set()
                await await_or_fail(self.release_child.wait(), what="child release")
                blocks = [TextContent("WAIT")]
        else:
            self.root_calls += 1
            if self.root_calls == 1:
                call = ToolCall(
                    "start-quiet-child",
                    "agent",
                    {
                        "prompt": "quiet child prompt",
                        "description": "quiet child",
                        "agent_type": "run",
                        "background": True,
                    },
                )
                blocks = [ToolUseContent(call)]
            else:
                blocks = [TextContent("started")] if self.root_calls == 2 else []
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.parametrize("reply", ["receipt_echo", "empty"])
@pytest.mark.asyncio
async def test_explicit_finish_child_quiet_notification_reply_is_idle_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    from zeta.context_eviction.receipt_constructors import ASSISTANT_RECEIPT

    echo = ASSISTANT_RECEIPT.format(kind="assistant text", seq=5)
    backend = _QuietReplyChildBackend(
        [TextContent(echo)] if reply == "receipt_echo" else []
    )
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True
    outcome = asyncio.Event()
    idle_texts: list[object] = []
    terminals: list[ToolResult | None] = []
    channel = loop._background_owner.conversation_channel
    publish_idle = channel.publish_idle

    async def observe_idle(**kwargs):
        entry = await publish_idle(**kwargs)
        if backend.follow_up_answered.is_set():
            idle_texts.append(kwargs["text"])
            outcome.set()
        return entry

    def collect_event(event: StreamEvent) -> None:
        if not backend.follow_up_answered.is_set():
            return
        if event.type is StreamEventType.AGENT_NOTIFICATION:
            idle_texts.append(event.data.get("text"))
            outcome.set()
        elif (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_call is not None
            and event.tool_call.name == "agent"
        ):
            terminals.append(event.tool_result)
            outcome.set()

    # test-contract: seam observes the parent idle notice after it is published
    monkeypatch.setattr(channel, "publish_idle", observe_idle)
    loop.set_background_event_sink(collect_event)
    root_turn = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await await_or_fail(backend.child_started.wait(), what="child first turn")
        handle = _run_handle_from_receipt(store)
        sent = await loop.tool_registry.execute(
            ToolCall(
                "send-quiet",
                "agent_send",
                {"child_instance_id": handle, "message": "quiet follow up"},
            )
        )
        assert sent["isError"] is False, sent
        backend.release_child.set()
        await await_or_fail(root_turn, what="root turn")
        await await_or_fail(outcome.wait(), what="child outcome after quiet reply")
        assert terminals == [], "a quiet reply must not end the explicit-finish child"
        assert idle_texts == ["child is idle"]
        status = await loop.tool_registry.execute(
            ToolCall("quiet-status", "agent_status", {"handle": handle})
        )
        assert status["structuredContent"]["children"][0]["state"] == "idle"
    finally:
        backend.release_child.set()
        root_turn.cancel()
        await asyncio.wait_for(asyncio.gather(root_turn, return_exceptions=True), 10)
        loop._background_owner.cancel_all()
        await asyncio.wait_for(loop._background_owner.wait(), 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_child_idle_wakes_idle_explicit_finish_parent_tree(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "root")
    parent = ConversationStore(tmp_path / "parent")
    grandchild = ConversationStore(tmp_path / "grandchild")
    owner = BackgroundAgentOwner(root)
    # test-contract: seam task intentionally stays live until owner cancellation
    parent_task = asyncio.create_task(asyncio.Event().wait())
    # test-contract: seam task intentionally stays live until owner cancellation
    grandchild_task = asyncio.create_task(asyncio.Event().wait())
    owner.register(
        "root:1",
        parent_task.cancel,
        parent_task,
        parent_store=root,
        active_store=parent,
        parent_instance_id=None,
        description="parent",
    )
    owner.register(
        "root:1:1",
        grandchild_task.cancel,
        grandchild_task,
        parent_store=parent,
        active_store=grandchild,
        parent_instance_id="root:1",
        description="grandchild",
    )
    owner.conversation_channel.register_loop("root:1")
    owner.conversation_channel.register_delivery_flow(
        None, pending_delivery_module.StepDeliveryFlow(root)
    )
    owner.conversation_channel.register_delivery_flow(
        "root:1",
        pending_delivery_module.StepDeliveryFlow(
            parent,
            wake_sink=lambda _source: owner.conversation_channel.wake("root:1"),
        ),
    )
    bind_notice_owner(owner, grandchild, "root:1:1")
    parent_wake = asyncio.create_task(owner.conversation_channel.wait("root:1"))
    await owner.conversation_channel.publish_idle(
        child_instance_id="root:1:1",
        child_session_path=str(grandchild.session_dir),
        description="grandchild",
        text="WAIT",
    )
    await asyncio.wait_for(parent_wake, timeout=10)
    assert parent.agent_notifications()[0].data["kind"] == "child_idle"
    assert not any(
        entry.data.get("kind") == "child_idle"
        for entry in root.agent_notifications(pending_only=False)
    )
    owner.cancel_subtree("root:1")
    await asyncio.wait_for(owner.wait(), timeout=10)


@pytest.mark.asyncio
async def test_finish_accepted_after_follow_up_attempt_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FollowUpFinishBackend()
    backend.pause_before_finish = True
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)
    child_path = Path(str(store.agent_children()[handle]["child_session_path"]))
    await _send_follow_up(loop, handle, "first follow-up")
    backend.release_child.set()
    await asyncio.wait_for(backend.finish_context_seen.wait(), timeout=2)
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    assert len(await asyncio.to_thread(child_store.pending_prompts)) == 1
    backend.release_finish.set()
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )
    assert await asyncio.to_thread(child_store.pending_prompts) == []

    assert backend.finish_attempts == 1
    assert backend.child_prompts.count("first follow-up") == 1
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    assert await asyncio.to_thread(child_store.pending_prompts) == []
    assert (
        sum(
            message.role is MessageRole.USER
            and message.metadata.get("zeta.pending_prompt_id") is not None
            and any(
                isinstance(block, TextContent) and block.text == "first follow-up"
                for block in message.content
            )
            for message in branch_messages(child_store)
        )
        == 1
    )
    await loop.close()


@pytest.mark.asyncio
async def test_finish_returns_only_the_follow_up_not_already_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FollowUpFinishBackend()
    backend.finish_refused_recovery = True
    backend.pause_before_finish = True
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
        loop.explicit_finish = True
        try:
            await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            await await_or_fail(backend.child_started.wait(), what="child starts")
            handle = _run_handle_from_receipt(store)
            await _send_follow_up(loop, handle, "first follow-up")
            child_path = Path(str(store.agent_children()[handle]["child_session_path"]))
            backend.release_child.set()
            await await_or_fail(backend.finish_context_seen.wait(), what="first follow-up in finish context")
            with ConversationStore(child_path.parent, session_id=child_path.name) as child:
                assert len(await asyncio.to_thread(child.pending_prompts)) == 1
            await _send_follow_up(loop, handle, "second follow-up")
            backend.release_finish.set()
            await await_or_fail(backend.finish_generated.wait(), what="child generates finish")
            await wait_background_owner(loop)
            terminal, = store.agent_notifications(pending_only=False)
            assert terminal.data["status"] == "completed"
            assert backend.finish_attempts == 1
            assert backend.child_prompts.count("first follow-up") == 1
            assert "second follow-up" not in backend.child_prompts
            with ConversationStore(child_path.parent, session_id=child_path.name) as child:
                report = await asyncio.to_thread(child.pending_prompt_queue.explicit_finish_report)
                assert report is not None and report["summary"].startswith("Unhandled follow-ups (1): ")
        finally:
            backend.release_child.set()
            backend.release_finish.set()
            await loop.close()


class FinishDraftBackend(OfflineBackend):
    """Child can retry a refused finish with no summary."""

    report = "long report " * 40

    def __init__(self, retry_summary: str = "") -> None:
        self.retry_summary = retry_summary
        self.child_paused = asyncio.Event()
        self.release_finish = asyncio.Event()
        self.child_turns = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if last_user == "start":
            blocks = [ToolUseContent(_run_agent_call())]
        else:
            self.child_turns += 1
            if self.child_turns == 1:
                self.child_paused.set()
                await await_or_fail(
                    self.release_finish.wait(), what="finish draft release"
                )
                # Two refused calls before the notice is delivered.
                args = {"status": "done", "summary": self.report, "verdict": "pass"}
                blocks = [
                    ToolUseContent(ToolCall("finish-1", "finish", args)),
                    ToolUseContent(ToolCall("finish-2", "finish", dict(args))),
                ]
            else:
                # A third turn means the retry was refused; end with a
                # different report so the run stays bounded.
                summary = self.retry_summary if self.child_turns == 2 else "fallback"
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            f"finish-{self.child_turns + 1}",
                            "finish",
                            {"status": "done", "summary": summary},
                        )
                    )
                ]
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_finish_returns_unread_follow_up_in_one_terminal_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str,
) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from rich.text import Text

    from tests.support.owned import owned_app
    from tests.support.replay_transport import connect_replay, negotiate, replay_server

    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    child_call = _run_agent_call()
    task = child_call.arguments["prompt"]
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[child_call]), ScriptedTurn([TextContent("ok")]), ScriptedTurn([TextContent("ok")])],
        {task: [ScriptedTurn(tool_calls=[ToolCall(
            "finish-1", "finish", {"status": "done", "summary": "finished work"},
        )])]},
        parent_prompt="start", parent_waits_for_children=False,
    )
    body = "synthetic unread follow-up body"

    def queued_prompts(child_path):
        with ConversationStore(child_path.parent, session_id=child_path.name, _read_only=True) as child:
            return [entry for entry in branch_entries(child) if entry.type == "pending_prompt"]

    async def read_unread(child_path):
        async with asyncio.timeout(hang_guard()):
            while not (pending := await asyncio.to_thread(queued_prompts, child_path)):
                # test-contract: latency observe the queued TUI send before releasing finish.
                await asyncio.sleep(0.01)
        [prompt] = pending
        assert prompt.data["text"] == body
        return prompt.id

    if surface == "tui":
        with ConversationStore(tmp_path / "sessions") as store:
            loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
            loop.explicit_finish = True
            app = TUIApp(
                loop,
                provider="codex", model="offline",
                console=Console(file=StringIO(), width=160, color_system=None),
            )
            async with owned_app(app) as owner:
                owner.release_with(backend.release_children.set)
                pipe = owner.enter_context(create_pipe_input())
                owner.enter_context(create_app_session(input=pipe, output=DummyOutput()))
                run = owner.task(asyncio.create_task(app.run()))
                pipe.send_text("start\r")
                await await_or_fail(backend.child_started[task].wait(), what="TUI starts child")
                [handle] = store.agent_children()
                child_path = Path(store.agent_children()[handle]["child_session_path"])
                pipe.send_text(f"/send {handle} {body}\r")
                prompt_id = await read_unread(child_path)
                backend.release_children.set()
                # test-contract: check the live transcript paint, not a standalone card renderer.
                async with asyncio.timeout(hang_guard()):
                    while "Unhandled follow-ups (1)" not in (rendered := Text.from_ansi(
                        app._viewed_transcript().render(160)
                    ).plain):
                        # test-contract: latency observe the live TUI transcript paint.
                        await asyncio.sleep(0.01)
                assert prompt_id in rendered
                assert body not in rendered.split("Unhandled follow-ups (1)")[-1]
                pipe.send_text("\x04")
                await await_or_fail(run, what="exit TUI")
    else:
        (tmp_path / "settings.toml").write_text("[agents]\nexplicit_finish = true\n")
        server = replay_server(tmp_path, "unix", lambda provider, model, home: (backend, model or "offline"))
        await server.start()
        try:
            async with AsyncExitStack() as stack:
                client = await connect_replay(server, "unix")
                stack.push_async_callback(client.close)
                await negotiate(client, protocol_version="1.2", extra=("child_runs", "session_history_fidelity"))
                created = await client.request(2, "new_session", {"provider": "codex"})
                session_id = created["result"]["session"]["session_id"]
                scope = {"session_id": session_id}
                assert "result" in await client.request(3, "send", {"text": "start"})
                await await_or_fail(backend.child_started[task].wait(), what="serve starts child")
                listed = await client.request(4, "child_run_list", scope)
                [row] = listed["result"]["runs"]
                handle = row["run_id"]
                child_path = tmp_path / "sessions" / session_id / "agents" / handle.rsplit(":", 1)[-1]
                sent = await client.request(5, "child_run_send", {**scope, "run_id": handle, "text": body})
                assert sent["result"]["accepted"] is True
                prompt_id = await read_unread(child_path)
                backend.release_children.set()
                terminal = await client.event("sub_agent_receipt", {"data.child_instance_id": handle})
                assert terminal["data"]["status"] == "completed"
                live = terminal["data"]["summary"]
                assert "Unhandled follow-ups (1)" in live
                assert live.count(prompt_id) == 1 and body not in live
                history = await client.request(6, "session_history", scope)
                [replay] = [
                    row["notification"] for row in history["result"]["messages"]
                    if row.get("notification", {}).get("kind") == "agent_completion"
                ]
                assert replay["summary"] == live
        finally:
            backend.release_children.set()
            await server.close()

    assert backend.child_calls[task] == 1, "unread follow-up forced a second child model turn"
    with ConversationStore(child_path.parent, session_id=child_path.name, _read_only=True) as child:
        report = child.pending_prompt_queue.explicit_finish_report_snapshot()
        assert report is not None
        assert report["summary"].count(prompt_id) == 1 and body not in report["summary"]
        assert not any(entry.type == "pending_prompt_ack" for entry in child.branch_refs())


@pytest.mark.asyncio
@pytest.mark.parametrize("send_commits_first", [True, False])
async def test_finish_and_racing_send_have_one_durable_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, send_commits_first: bool,
) -> None:
    backend = FinishDraftBackend()
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    reached, resume, admitted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    commit = ConversationStore.commit_delivery_input
    accept = ConversationStore.accept_explicit_finish
    body = "synthetic racing follow-up"

    async def hold_send(candidate, item, **kwargs):
        if not isinstance(item, pending_delivery_module.PromptInput) or item.text != body:
            return await commit(candidate, item, **kwargs)
        if send_commits_first:
            result = await commit(candidate, item, **kwargs)
        reached.set()
        await await_or_fail(resume.wait(), what="release racing send")
        return result if send_commits_first else await commit(candidate, item, **kwargs)

    async def observe_finish(candidate, *args, **kwargs):
        result = await accept(candidate, *args, **kwargs)
        if result is None:
            admitted.set()
        return result

    # test-contract: order the real child-store writes, but not the send receipt.
    monkeypatch.setattr(ConversationStore, "commit_delivery_input", hold_send)
    # test-contract: let finish commit while the already-registered send is in flight.
    monkeypatch.setattr(ConversationStore, "accept_explicit_finish", observe_finish)
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
        loop.explicit_finish = True
        send_task = None
        try:
            await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            await await_or_fail(backend.child_paused.wait(), what="child ready to finish")
            handle = _run_handle_from_receipt(store)
            child_path = Path(str(store.agent_children()[handle]["child_session_path"]))
            # Keep the flow to verify no late send continuation re-arms it.
            flow = loop._background_owner.conversation_channel._delivery_targets[handle].flow
            send_task = asyncio.create_task(loop.tool_registry.execute(ToolCall(
                "racing-send", "agent_send", {"child_instance_id": handle, "message": body},
            )))
            await await_or_fail(reached.wait(), what="send at child-store seam")
            backend.release_finish.set()
            await await_or_fail(admitted.wait(), what="finish durably admitted")
            resume.set()
            send = await await_or_fail(send_task, what="racing send returns")
            await wait_background_owner(loop)

            assert backend.child_turns == 1
            assert not flow.has_pending_edge
            assert send["isError"] == (not send_commits_first)
            with ConversationStore(child_path.parent, session_id=child_path.name) as child:
                report = await asyncio.to_thread(child.pending_prompt_queue.explicit_finish_report)
                assert report is not None and body not in report["summary"]
                assert await asyncio.to_thread(child.pending_prompts) == []
            if send_commits_first:
                prompt_id = send["structuredContent"]["prompt_id"]
                assert report["summary"].count(prompt_id) == 1
            else:
                assert "Unhandled follow-ups" not in report["summary"]
        finally:
            resume.set()
            backend.release_finish.set()
            if send_task is not None and not send_task.done():
                await await_or_fail(send_task, what="drain held send")
            await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_summary", ["", "NOT READY: macos run failed"])
async def test_finish_refusal_shows_notice_and_keeps_draft_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry_summary: str
) -> None:
    backend = FinishDraftBackend(retry_summary)
    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True
    child_store: ConversationStore | None = None
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(backend.child_paused.wait(), timeout=10)
        handle = _run_handle_from_receipt(store)
        child_path = Path(str(store.agent_children()[handle]["child_session_path"]))
        # A non-follow-up prompt remains a delivery blocker.
        await loop._background_owner.conversation_channel.produce_to(
            handle, pending_delivery_module.PromptInput(
                "notice: also check the macos run", MessageOrigin.UNKNOWN, None,
            ),
        )
        backend.release_finish.set()
        await wait_background_owner(loop)

        child_store = ConversationStore(child_path.parent, session_id=child_path.name)
        results = [
            message.tool_result
            for message in branch_messages(child_store)
            if message.tool_result is not None
        ]
        for refusal in results[:2]:
            assert refusal.is_error
            # The refusal names the pending input; its text arrives once, next turn.
            assert "- 1 follow-up message(s)" in refusal.content, refusal.content
            assert "also check the macos run" not in refusal.content, refusal.content
        assert [result.is_error for result in results] == [True, True, False], [
            result.content for result in results
        ]
        assert backend.child_turns == 2
        report = await asyncio.to_thread(
            child_store.pending_prompt_queue.explicit_finish_report
        )
        assert report is not None
        if retry_summary:
            # A new summary uses only its own fields, not the refused draft's.
            assert report == {"status": "done", "summary": retry_summary}, report
        else:
            assert report["summary"] == backend.report.strip()
            assert report["verdict"] == "pass"
    finally:
        await loop.close()
        if child_store is not None:
            child_store.close()
        store.close()


@pytest.mark.asyncio
async def test_finish_refusal_preview_lists_prompts_and_notifications(
    tmp_path: Path,
) -> None:
    store = await asyncio.to_thread(ConversationStore, tmp_path)
    try:
        await asyncio.to_thread(
            seed_completion, store,
            "grandchild-1",
            child_session_path="/tmp/child",
            description="review",
            status="completed",
            text="review says MERGE-READY",
            display_only=False,
        )
        await asyncio.to_thread(
            seed_completion, store,
            "mirror-1",
            child_session_path="/tmp/child",
            description="mirror",
            status="completed",
            text="display only mirror",
            display_only=True,
        )
        await asyncio.to_thread(store.pending_prompt_queue.append, "parent says stop")
        preview = pending_delivery_module.StepDeliveryFlow(store).pending_preview()
        assert preview.splitlines() == [
            "- 1 follow-up message(s)",
            "- agent_completion grandchild-1 completed",
        ], preview
    finally:
        store.close()


@pytest.mark.asyncio
async def test_ask_parent_answer_does_not_block_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = AskParentFinishBackend()
    monkeypatch.setitem(
        AGENT_PRESETS,
        "run",
        replace(AGENT_PRESETS["run"], explicit_finish=True),
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)
    child_path = Path(str(store.agent_children()[handle]["child_session_path"]))
    backend.release_child.set()
    await asyncio.wait_for(backend.question_published.wait(), timeout=10)
    question = next(
        entry
        for entry in store.agent_notifications()
        if entry.data.get("kind") == "child_question"
    )
    other_question = seed_child_question(store,
        child_instance_id=handle,
        question_id="other-question",
        question="unrelated?",
    )
    answer = f"Re {question.data['question_id']}: approved"
    await _send_follow_up(loop, handle, answer)
    assert [
        entry.id
        for entry in store.agent_notifications()
        if entry.data.get("kind") == "child_question"
    ] == [other_question.id]
    backend.release_question_finish.set()
    await asyncio.wait_for(backend.answer_seen.wait(), timeout=10)
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    assert await asyncio.to_thread(child_store.pending_prompts) == []
    refusals = [
        message
        for message in branch_messages(child_store)
        if message.tool_result is not None
        and message.tool_result.is_error
        and "pending notification" in message.tool_result.content
    ]
    assert len(refusals) == 1
    assert not any(
        entry.data.get("kind") == "child_question"
        for entry in store.agent_notifications()
    )
    await loop.close()


async def _assert_fence_operation_does_not_block_loop(
    store: ConversationStore,
    operation,
    monkeypatch: pytest.MonkeyPatch,
) -> object:
    owner_thread = threading.get_ident()
    lock_threads: list[int] = []
    append_lock = ConversationStore._append_lock

    def observed_append_lock(
        candidate: ConversationStore, *args: object, **kwargs: object
    ):
        lock_threads.append(threading.get_ident())
        return append_lock(candidate, *args, **kwargs)

    with monkeypatch.context() as patch:
        # test-contract: seam observe lock ownership because no public seam exists.
        patch.setattr(ConversationStore, "_append_lock", observed_append_lock)
        result = await operation()

    assert lock_threads
    assert owner_thread not in lock_threads
    return result


@pytest.mark.asyncio
async def test_explicit_finish_accept_does_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="finish-off-loop")
    fence = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)

    result = await _assert_fence_operation_does_not_block_loop(
        store,
        lambda: fence.accept_finish({"status": "done", "summary": "done"}),
        monkeypatch,
    )

    assert result is None


@pytest.mark.asyncio
async def test_cancel_and_idle_nudge_do_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancel_store = ConversationStore(tmp_path, session_id="cancel-off-loop")
    assert (
        await _assert_fence_operation_does_not_block_loop(
            cancel_store,
            partial(ChildRunTransitionOwner(cancel_store, "test-call", explicit_finish=True).cancel, "unspecified"),
            monkeypatch,
        )
        is True
    )

    nudge_store = ConversationStore(tmp_path, session_id="nudge-off-loop")
    assert (
        await _assert_fence_operation_does_not_block_loop(
            nudge_store,
            ChildRunTransitionOwner(nudge_store, "test-call", explicit_finish=True).reserve_idle_nudge,
            monkeypatch,
        )
        is True
    )


@pytest.mark.asyncio
async def test_offload_uses_isolated_writer_not_resident_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="isolated-pending-reader")
    resident_id = id(store)
    seen_store_ids: list[int] = []
    original = ConversationStore._stage_delivery_request

    def inspect_store(candidate: ConversationStore, *args):
        seen_store_ids.append(id(candidate))
        assert id(candidate) != resident_id
        return original(candidate, *args)

    inspect_store.__name__ = "_stage_delivery_request"
    monkeypatch.setattr(ConversationStore, "_stage_delivery_request", inspect_store)

    prepared = await pending_delivery_module.StepDeliveryFlow(store).prepare_request(
        "terminal_fallback", []
    )
    assert prepared.prompt_id is None
    assert len(seen_store_ids) == 1


@pytest.mark.asyncio
async def test_follow_up_ack_never_takes_store_lock_on_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    guard_store = ConversationStore(tmp_path, session_id="guard")
    guarded = await asyncio.to_thread(guard_store.append_pending_prompt, "guarded")
    with pytest.raises(PendingPromptLoopThreadLockError):
        guard_store.acknowledge_pending_prompt(guarded.id)

    backend = FollowUpFinishBackend()
    backend.pause_before_finish = True
    monkeypatch.setitem(
        AGENT_PRESETS,
        "run",
        replace(AGENT_PRESETS["run"], explicit_finish=True),
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)
    await _send_follow_up(loop, handle, "first follow-up")
    backend.release_child.set()
    await asyncio.wait_for(backend.finish_context_seen.wait(), timeout=10)
    backend.release_finish.set()
    await asyncio.wait_for(backend.finish_generated.wait(), timeout=10)
    await wait_background_owner(loop)
    assert (
        store.agent_notifications(pending_only=False)[-1].data["status"] == "completed"
    )

    assert backend.finish_attempts == 1
    await loop.close()
    guard_store.close()


@pytest.mark.asyncio
async def test_resume_legacy_interrupted_send_row_delivers_once(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="child")
    pending = await asyncio.to_thread(
        store.pending_prompt_queue.append,
        "legacy follow-up",
        origin=MessageOrigin.AGENT_SEND,
    )
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("legacy follow-up")]),
            MessageOrigin.AGENT_SEND,
        )
    )
    backend = CapturePromptBackend()
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    result = await agent_runner_module.consume_child(
        loop,
        "legacy follow-up",
        origin=MessageOrigin.AGENT_SEND,
        child_path=str(store.session_dir),
        publish=lambda _: None,
        child_turns=lambda: 0,
        update_turns=lambda _: None,
        update_step=lambda _: None,
        record_tool_call=lambda: None,
        finish_lifecycle=lambda *_: {},
        publish_lifecycle=lambda *a, **k: None,
        child_result=lambda text, **kw: {
            "content": [{"text": text}],
            "isError": kw.get("state") == "failed",
            "structuredContent": kw,
        },
        error_message=str,
        delivering_prompt_id=pending.id,
    )

    user_rows = [
        message
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        and any(
            isinstance(block, TextContent) and block.text == "legacy follow-up"
            for block in message.content
        )
    ]
    assert result["isError"] is False
    assert len(user_rows) == 1
    assert backend.prompt_count == 1
    assert await asyncio.to_thread(store.pending_prompts) == []
    await loop.close()


@pytest.mark.asyncio
async def test_tui_child_send_keeps_target_history_across_view_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child_a = ConversationStore(parent.session_dir / "agents", session_id="a")
    child_b = ConversationStore(parent.session_dir / "agents", session_id="b")
    loop = AgentLoop(FakeBackend([]), parent, skill_catalog=SkillCatalog.empty())
    handle = "parent:a"
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child_a.session_dir),
        description="run a",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    _register_live_delivery(loop._background_owner, parent, handle, child_a)
    started = asyncio.Event()
    release = asyncio.Event()
    original_send = agent_card_module.send_to_run

    async def delayed_send(*args, **kwargs):
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        return await original_send(*args, **kwargs)

    monkeypatch.setattr(agent_card_module, "send_to_run", delayed_send)
    commands = _RunCommands(loop)
    commands._agent_navigation = SimpleNamespace(
        child_view_active=True,
        child_instance_id=lambda: handle,
        current_path=child_a.session_dir,
        transcript_control=SimpleNamespace(prompt_history=commands._prompt_history),
    )
    commands._active_session = None
    commands._ui_generation = 0
    commands._print_system = lambda _text: None

    assert commands._send_to_child("message for a") is False
    await asyncio.wait_for(started.wait(), 10)
    commands._agent_navigation.current_path = child_b.session_dir
    release.set()
    await asyncio.wait_for(commands._child_send_tasks[handle][0], timeout=10)
    await asyncio.sleep(0)

    assert commands._prompt_history.snapshot(child_a.session_dir) == ("message for a",)
    assert commands._prompt_history.snapshot(child_b.session_dir) == ()
    await loop.close()


@pytest.mark.asyncio
async def test_tui_grandchild_view_send_points_to_its_parent(tmp_path: Path) -> None:
    parent = ConversationStore(tmp_path / "parent")
    loop = AgentLoop(FakeBackend([]), parent, skill_catalog=SkillCatalog.empty())
    commands = _RunCommands(loop)
    commands._agent_navigation = SimpleNamespace(
        child_view_active=True, child_instance_id=lambda: "parent:a:1"
    )
    printed: list[str] = []
    commands._print_system = printed.append

    try:
        assert commands._send_to_child("message for grandchild") is False
        assert printed == ["messages go to direct children only; open its parent"]
    finally:
        await loop.close()
        parent.close()


@pytest.mark.asyncio
async def test_slash_send_records_history_for_target_child(tmp_path: Path) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child_a = ConversationStore(parent.session_dir / "agents", session_id="a")
    child_b = ConversationStore(parent.session_dir / "agents", session_id="b")
    loop = AgentLoop(FakeBackend([]), parent, skill_catalog=SkillCatalog.empty())
    handle = "parent:a"
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child_a.session_dir),
        description="run a",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    _register_live_delivery(loop._background_owner, parent, handle, child_a)
    commands = _RunCommands(loop)
    commands._agent_navigation.current_path = child_b.session_dir

    result = await commands.slash_send(f"{handle} message for a")

    assert result.startswith(f"queued for {handle}")
    assert commands._prompt_history.snapshot(child_a.session_dir) == ("message for a",)
    assert commands._prompt_history.snapshot(child_b.session_dir) == ()
    await loop.close()


@pytest.mark.asyncio
async def test_tui_child_composer_answer_closes_matching_question(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(parent.session_dir / "agents", session_id="1")
    loop = AgentLoop(
        FakeBackend([]), parent, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    handle = "parent:1"
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="run",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    question = seed_child_question(parent,
        child_instance_id=handle, question_id="q-composer", question="approve?"
    )
    _register_live_delivery(loop._background_owner, parent, handle, child)
    commands = _RunCommands(loop)
    commands._agent_navigation = SimpleNamespace(
        child_view_active=True, child_instance_id=lambda: handle
    )
    commands._active_session = None
    commands._ui_generation = 0
    commands._print_system = lambda _text: None

    assert commands._send_to_child("Re q-composer: approved") is False
    await asyncio.wait_for(commands._child_send_tasks[handle][0], timeout=2)

    assert question.id not in {entry.id for entry in parent.agent_notifications()}
    assert [
        entry.data["text"] for entry in await asyncio.to_thread(child.pending_prompts)
    ] == ["Re q-composer: approved"]
    await loop.close()


@pytest.mark.asyncio
async def test_slash_send_answer_closes_matching_question(tmp_path: Path) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(parent.session_dir / "agents", session_id="1")
    loop = AgentLoop(
        FakeBackend([]), parent, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    handle = "parent:1"
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="run",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    question = seed_child_question(parent,
        child_instance_id=handle, question_id="q-slash", question="approve?"
    )
    _register_live_delivery(loop._background_owner, parent, handle, child)
    commands = _RunCommands(loop)

    result = commands.slash_send(f"{handle} Re q-slash: approved")
    if asyncio.iscoroutine(result):
        result = await asyncio.wait_for(result, 10)

    assert result.startswith(f"queued for {handle}")
    assert question.id not in {entry.id for entry in parent.agent_notifications()}
    assert [
        entry.data["text"] for entry in await asyncio.to_thread(child.pending_prompts)
    ] == ["Re q-slash: approved"]
    await loop.close()


@pytest.mark.asyncio
async def test_retry_before_provider_event_leaves_prompt_pending(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(parent.session_dir / "agents", session_id="1")
    parent_loop = AgentLoop(
        FakeBackend([]), parent, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    handle = "parent:1"
    parent.register_agent_child(
        _run_agent_call(),
        child_session_path=str(child.session_dir),
        description="run",
        agent_type="run",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    _register_live_delivery(parent_loop._background_owner, parent, handle, child)
    await _send_follow_up(parent_loop, handle, "retry follow-up")
    pending = (await asyncio.to_thread(child.pending_prompts))[0]
    prompt_message = Message(
        MessageRole.USER,
        [TextContent("retry follow-up")],
        metadata={
            "zeta.origin": MessageOrigin.AGENT_SEND.value,
            "zeta.pending_prompt_id": pending.id,
        },
    )

    retry_backend = RetryBeforeProviderBackend()
    child_loop = AgentLoop(
        retry_backend, child, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    first_attempt = asyncio.create_task(
        _collect(
            child_loop.run_turn(
                "retry follow-up",
                origin=MessageOrigin.AGENT_SEND,
                user_message=prompt_message,
            )
        )
    )
    await asyncio.wait_for(retry_backend.retry_sent.wait(), timeout=10)
    first_attempt.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first_attempt, 10)
    assert [entry.id for entry in await asyncio.to_thread(child.pending_prompts)] == [
        pending.id
    ]

    persisted_prompt = next(
        message
        for message in branch_messages(child)
        if message.metadata.get("zeta.pending_prompt_id") == pending.id
    )
    capture_backend = CapturePromptBackend()
    child_loop.backend = capture_backend
    await _collect(
        child_loop.run_turn(
            "retry follow-up",
            origin=MessageOrigin.AGENT_SEND,
            user_message=persisted_prompt,
            persist_user_message=False,
        )
    )

    assert await asyncio.to_thread(child.pending_prompts) == []
    assert capture_backend.prompt_count == 1
    assert (
        sum(
            message.metadata.get("zeta.pending_prompt_id") == pending.id
            for message in branch_messages(child)
        )
        == 1
    )
    await child_loop.close()
    await parent_loop.close()


@pytest.mark.asyncio
async def test_unrelated_send_does_not_close_open_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = AskParentFinishBackend()
    monkeypatch.setitem(
        AGENT_PRESETS,
        "run",
        replace(AGENT_PRESETS["run"], explicit_finish=True),
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True

    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.wait_for(backend.child_started.wait(), timeout=10)
    handle = _run_handle_from_receipt(store)
    backend.release_child.set()
    await asyncio.wait_for(backend.question_published.wait(), timeout=10)
    question = next(
        entry
        for entry in store.agent_notifications()
        if entry.data.get("kind") == "child_question"
    )
    await _send_follow_up(loop, handle, "progress update")

    assert [
        entry.id
        for entry in store.agent_notifications()
        if entry.data.get("kind") == "child_question"
    ] == [question.id]
    loop._background_owner.cancel_subtree(handle)
    await wait_background_owner(loop)
    await loop.close()


@pytest.mark.asyncio
async def test_finish_bounds_unhandled_references_without_acknowledging_them(
    tmp_path: Path,
) -> None:
    store, registry, _loop = _explicit_finish_registry(tmp_path)
    try:
        prompts = [await asyncio.to_thread(
            store.pending_prompt_queue.append, f"synthetic body {i}", origin=MessageOrigin.AGENT_SEND,
        ) for i in range(5)]
        result = await registry.execute(
            ToolCall("finish-1", "finish", {"status": "done", "summary": "work " * 1600})
        )
        assert not result["isError"]
        report = result["structuredContent"]["summary"]
        assert len(report) <= 8000
        assert report.startswith("Unhandled follow-ups (5): ") and "+2 more" in report
        assert all(report.count(prompt.id) == 1 for prompt in prompts[:3])
        assert all(prompt.id not in report for prompt in prompts[3:])
        assert "synthetic body" not in report
        assert await asyncio.to_thread(store.pending_prompts) == []
        assert not any(entry.type == "pending_prompt_ack" for entry in store.branch_refs())
        with pytest.raises(PendingPromptsClosedError):
            await asyncio.to_thread(
                store.pending_prompt_queue.append, "too late", origin=MessageOrigin.AGENT_SEND,
            )
    finally:
        await registry.close()
        store.close()


@pytest.mark.asyncio
async def test_pending_task_or_child_notification_rejects_finish(
    tmp_path: Path,
) -> None:
    store, registry, loop = _explicit_finish_registry(tmp_path)
    store.append_task_notification(task_id="t1", command="true", exit_code=0)
    pending_task = await registry.execute(
        ToolCall("finish-1", "finish", {"status": "done", "summary": "done"})
    )
    assert pending_task["isError"] is True
    assert "pending notification" in pending_task["content"][0]["text"]
    store.append_many([("notification_ack", {"notification_id": store.agent_notifications()[0].id})])

    seed_completion_once(store,
        "root:1:1",
        child_session_path="/child",
        description="child",
        status="completed",
        text="child completed",
    )
    pending_child = await registry.execute(
        ToolCall("finish-2", "finish", {"status": "done", "summary": "done"})
    )
    assert pending_child["isError"] is True

    store.append_many([("notification_ack", {"notification_id": store.agent_notifications()[0].id})])
    flow = await loop._ensure_step_delivery()
    await flow.produce(
        pending_delivery_module.NotificationInput(
            "task_exit",
            {
                "origin": "notification",
                "kind": "task_exited",
                "task_id": "t2",
                "headline": "true",
                "exit_code": 0,
                "output_tail": "",
                "background_owner": "run_background",
                "background_phase": "natural_exit",
            },
            dedupe_key="t2",
        )
    )
    reserved = await registry.execute(
        ToolCall("finish-3", "finish", {"status": "done", "summary": "done"})
    )
    assert reserved["isError"] is True

    prepared = await flow.prepare_request("terminal_fallback", [])
    assert prepared.notification_ids
    await flow.acknowledge_active()
    delivered = await registry.execute(
        ToolCall("finish-4", "finish", {"status": "done", "summary": "done"})
    )
    assert delivered["isError"] is False, delivered
    await registry.close()


@pytest.mark.asyncio
async def test_lead_finishes_past_worker_routine_note_and_note_reaches_root(
    tmp_path: Path,
) -> None:
    lead, worker = "root:1", "root:1:1"
    root_store = ConversationStore(tmp_path / "root")
    worker_store = ConversationStore(tmp_path / "worker")
    owner = BackgroundAgentOwner(root_store)
    lead_store = ConversationStore(tmp_path / "lead")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bind_session_store(lead_store)
    loop = _ExplicitFinishLoop(registry, owner)
    from zeta.tools.finish import register as register_finish

    register_finish(registry, child_loop=loop)
    try:
        channel = owner.conversation_channel
        channel.register_delivery_flow(None, pending_delivery_module.StepDeliveryFlow(root_store))
        flow = await loop._ensure_step_delivery()
        watcher = asyncio.create_task(asyncio.sleep(0))
        await await_or_fail(watcher, what="fixture watcher")
        owner.register(lead, lambda: None, watcher, parent_store=root_store, parent_instance_id=None)
        owner.register(worker, lambda: None, watcher, parent_store=lead_store, parent_instance_id=lead)
        channel.register_loop(lead)
        bind_notice_owner(owner, worker_store, worker)

        await channel.publish_note(
            child_instance_id=worker,
            child_session_path=str(worker_store.session_dir),
            note="tests green on branch",
            note_kind="note",
        )
        note, = lead_store.delivery_fold.active_notifications.values()
        assert "tests green on branch" in note.data["text"]
        assert not flow.has_pending_edge

        # The lead hands its still-running worker off to root, then finishes.
        owner.adopt(worker, root_store, None)
        finished = await registry.execute(
            ToolCall("finish-1", "finish", {"status": "done", "summary": "done"})
        )
        assert finished["isError"] is False, finished
        await channel.drain_terminal(lead_store)

        # The routine note is not lost: it moves to the live ancestor's history,
        # where root admits it board-only, so it wakes nobody.
        assert note.id not in lead_store.delivery_fold.active_notifications
        rerouted = [
            entry for entry in root_store.agent_notifications(pending_only=False)
            if "tests green on branch" in str(entry.data.get("text"))
        ]
        assert len(rerouted) == 1, root_store.agent_notifications(pending_only=False)
        assert rerouted[0].data.get("display_only") is True
        assert rerouted[0].data["child_disposition"] == "board_only"
        fold = root_store.delivery_fold
        assert rerouted[0].id in fold.notification_ids
        assert rerouted[0].id not in fold.active_notifications
        assert rerouted[0].id not in fold.active_ordinary_updates
    finally:
        await registry.close()
        lead_store.close()
        worker_store.close()
        root_store.close()


@pytest.mark.asyncio
async def test_child_run_owner_serializes_finish_idle_nudge_cancel_and_recovery(
    tmp_path: Path, request: pytest.FixtureRequest,
) -> None:
    prompt_store = ConversationStore(tmp_path, session_id="prompt")
    request.addfinalizer(prompt_store.close)
    prompt_fence = ChildRunTransitionOwner(prompt_store, "test-call", explicit_finish=True)
    prompt_ready = asyncio.Event()

    async def nudge_after_prompt() -> bool:
        await await_or_fail(prompt_ready.wait(), what="terminal transition ready")
        return await prompt_fence.reserve_idle_nudge()

    nudge = asyncio.create_task(nudge_after_prompt())
    await asyncio.to_thread(prompt_store.append_pending_prompt, "real follow-up")
    prompt_ready.set()
    assert await await_or_fail(nudge, what="join terminal transition") is False

    finish_store = ConversationStore(tmp_path, session_id="finish")
    request.addfinalizer(finish_store.close)
    finish_fence = ChildRunTransitionOwner(finish_store, "test-call", explicit_finish=True)
    finish_ready = asyncio.Event()

    async def nudge_after_finish() -> bool:
        await await_or_fail(finish_ready.wait(), what="terminal transition ready")
        return await finish_fence.reserve_idle_nudge()

    nudge = asyncio.create_task(nudge_after_finish())
    assert (
        await finish_fence.accept_finish({"status": "done", "summary": "done"}) is None
    )
    finish_ready.set()
    assert await await_or_fail(nudge, what="join terminal transition") is False
    assert await finish_fence.cancel("unspecified") is False
    assert (await finish_fence.background_outcome())[1] == {"status": "done", "summary": "done"}

    cancel_store = ConversationStore(tmp_path, session_id="cancel")
    request.addfinalizer(cancel_store.close)
    cancel_fence = ChildRunTransitionOwner(cancel_store, "test-call", explicit_finish=True)
    cancel_ready = asyncio.Event()

    async def nudge_after_cancel() -> bool:
        await await_or_fail(cancel_ready.wait(), what="terminal transition ready")
        return await cancel_fence.reserve_idle_nudge()

    nudge = asyncio.create_task(nudge_after_cancel())
    assert await cancel_fence.cancel("unspecified") is True
    cancel_ready.set()
    assert await await_or_fail(nudge, what="join terminal transition") is False


@pytest.mark.asyncio
async def test_explicit_finish_cancel_wins_before_acceptance(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    fence = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)
    cancel_won = asyncio.Event()

    async def finish_after_cancel() -> str | None:
        await await_or_fail(cancel_won.wait(), what="cancel won")
        return await fence.accept_finish({"status": "done", "summary": "late"})

    finish_task = asyncio.create_task(finish_after_cancel())
    assert await fence.cancel("unspecified") is True
    cancel_won.set()
    assert await await_or_fail(finish_task, what="join terminal transition") == "child is canceled"


@pytest.mark.asyncio
async def test_explicit_finish_cancel_after_acceptance_keeps_report(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    report = {"status": "blocked", "summary": "need approval"}
    fence = ChildRunTransitionOwner(store, "test-call", explicit_finish=True)
    finish_accepted = asyncio.Event()

    async def accept_finish() -> None:
        assert await fence.accept_finish(report) is None
        finish_accepted.set()

    finish_task = asyncio.create_task(accept_finish())
    await await_or_fail(finish_accepted.wait(), what="finish accepted")
    assert await fence.cancel("unspecified") is False
    await await_or_fail(finish_task, what="join terminal transition")
    assert (
        await asyncio.to_thread(store.pending_prompt_queue.explicit_finish_report)
        == report
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "no crash",
        "crash after root write",
        "crash after parent write",
        "crash after both writes before marker cleanup",
        "crash after recovery queued before commit",
        "duplicate recovery",
        "root is parent",
        "concurrent live publisher",
    ],
)
async def test_completion_recovery_is_durable_for_every_recipient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    parent = (
        root
        if scenario == "root is parent"
        else ConversationStore(root.session_dir / "agents", session_id="1")
    )
    child = ConversationStore(parent.session_dir / "agents", session_id="1")
    child_id = "root:1" if parent is root else "root:1:1"
    if parent is not root:
        root.register_agent_child(
            _run_agent_call("parent-call"),
            child_session_path=str(parent.session_dir),
            description="parent",
            background=False,
            child_instance_id="root:1",
        )
    parent.register_agent_child(
        _run_agent_call("child-call"),
        child_session_path=str(child.session_dir),
        description="child",
        background=True,
        child_instance_id=child_id,
    )

    def append_completion(store: ConversationStore, *, display_only: bool) -> None:
        seed_completion(store,
            child_id,
            child_session_path=str(child.session_dir),
            description="child",
            status="completed",
            text="done",
            display_only=display_only,
        )

    if scenario in {
        "crash after root write",
        "crash after both writes before marker cleanup",
    }:
        append_completion(root, display_only=parent is not root)
    if scenario in {
        "crash after parent write",
        "crash after both writes before marker cleanup",
    }:
        append_completion(parent, display_only=False)

    original_append = ConversationStore.append_agent_notification_if_absent
    recovery_at_root = threading.Event()
    live_write_done = threading.Event()
    if scenario == "concurrent live publisher":
        recovery_thread: int | None = None

        def racing_append(
            store: ConversationStore, *args: object, **kwargs: object
        ) -> tuple[ConversationEntry, bool]:
            nonlocal recovery_thread
            if store.session_id == "root" and recovery_thread is None:
                recovery_thread = threading.get_ident()
                recovery_at_root.set()
                assert live_write_done.wait(10)
            return original_append(store, *args, **kwargs)

        monkeypatch.setattr(
            ConversationStore,
            "append_agent_notification_if_absent",
            racing_append,
        )

    if parent is not root:
        parent.close()
    child.close()

    def recovery_loop(store: ConversationStore) -> SimpleNamespace:
        return SimpleNamespace(
            store=store,
            _background_owner=BackgroundAgentOwner(store),
        )

    async def recover(store: ConversationStore) -> None:
        task = asyncio.create_task(
            asyncio.to_thread(recover_agent_children, recovery_loop(store), WRITER_EPOCH)
        )
        if scenario == "concurrent live publisher":
            try:
                assert await asyncio.wait_for(
                    asyncio.to_thread(recovery_at_root.wait, 10), timeout=10
                )
                original_append(
                    root,
                    root._agent_notification_data(
                        child_id, child_session_path=str(child.session_dir), description="child",
                        status="completed", text="done", display_only=True,
                    ),
                )
            finally:
                live_write_done.set()
        return await asyncio.wait_for(task, timeout=10)

    try:
        await recover(root)
        if scenario in {
            "crash after recovery queued before commit",
            "duplicate recovery",
        }:
            root.close()
            root = ConversationStore(tmp_path, session_id="root")
            await recover(root)

        recovered_parent = (
            root
            if parent is root
            else ConversationStore(root.session_dir / "agents", session_id="1")
        )
        try:
            root_completions = [
                entry
                for entry in root.agent_notifications(pending_only=False)
                if entry.data.get("child_instance_id") == child_id
            ]
            parent_completions = [
                entry
                for entry in recovered_parent.agent_notifications(
                    pending_only=False
                )
                if entry.data.get("child_instance_id") == child_id
            ]
            assert len(root_completions) == 1
            assert len(parent_completions) == 1
            assert root_completions[0].data.get("display_only") is (
                True if parent is not root else None
            )
            assert recovered_parent.agent_children() == {}
            assert root.agent_children() == {}
        finally:
            if recovered_parent is not root:
                recovered_parent.close()
    finally:
        live_write_done.set()
        root.close()
        parent.close()
        child.close()


@pytest.mark.asyncio
async def test_finish_recovery_after_durable_acceptance_publishes_report_once(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(parent.session_dir / "agents", session_id="1")
    call = _run_agent_call()
    parent.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="review",
        background=True,
        child_instance_id="root:1",
        accepts_follow_ups=True,
        explicit_finish=True,
    )
    child.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="review",
    )
    await asyncio.to_thread(
        child.pending_prompt_queue.accept_explicit_finish,
        {"status": "done", "summary": "recovered", "head_sha": "abcdef0"},
    )
    child.close()
    owner = BackgroundAgentOwner(parent)
    loop = SimpleNamespace(store=parent, _background_owner=owner)
    await asyncio.to_thread(recover_agent_children, loop, WRITER_EPOCH)
    notices = [
        item
        for item in parent.agent_notifications(pending_only=False)
        if item.data.get("kind") == "agent_completion"
    ]
    assert len(notices) == 1
    assert notices[0].data["summary"] == "recovered"
    await asyncio.to_thread(recover_agent_children, loop, WRITER_EPOCH)
    assert (
        len(
            [
                item
                for item in parent.agent_notifications(pending_only=False)
                if item.data.get("kind") == "agent_completion"
            ]
        )
        == 1
    )


@pytest.mark.asyncio
async def test_large_request_admission_counts_off_loop_without_stalling_heartbeat(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    assembler = ContextAssembler(store, token_budget=1_000_000)
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)
    messages = [Message(MessageRole.USER, [TextContent("request")])]
    owner_thread = threading.get_ident()
    estimator_threads: list[int] = []
    estimator_started = asyncio.Event()
    release_estimator = threading.Event()
    original_estimate = assembler.estimate_request
    event_loop = asyncio.get_running_loop()

    def gated_estimate(messages, tool_schemas):
        estimator_threads.append(threading.get_ident())
        event_loop.call_soon_threadsafe(estimator_started.set)
        assert release_estimator.wait(2)
        return original_estimate(messages, tool_schemas)

    assembler._request_admission._estimate = gated_estimate
    preparation = asyncio.create_task(
        flow.prepare_request("after_tools", messages)
    )
    try:
        # This event cannot run if admission calls the gated estimator on-loop.
        await asyncio.wait_for(estimator_started.wait(), 10)
    finally:
        release_estimator.set()
    await await_or_fail(preparation, what="request preparation")

    assert estimator_threads
    assert all(thread != owner_thread for thread in estimator_threads)


@pytest.mark.asyncio
async def test_provider_request_budget_includes_tool_schemas(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    backend = FakeBackend([ScriptedTurn([TextContent("should not run")])])
    huge_schema = {
        "name": "large_tool",
        "description": "d" * 40_000,
        "input_schema": {"type": "object", "properties": {}},
    }
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        token_budget=8_192,
        tool_schemas=[huge_schema],
        skill_catalog=SkillCatalog.empty(),
    )

    events = await _collect(loop.run_turn("small request", origin=MessageOrigin.USER))

    assert backend.calls == []
    assert any(event.type is StreamEventType.ERROR for event in events)
    await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("token_budget", [8_192, 400_000, 1_000_000])
async def test_notification_batch_uses_whole_request_budget(
    tmp_path: Path, token_budget: int
) -> None:
    store = ConversationStore(tmp_path, session_id=f"budget-{token_budget}")
    for index in range(8):
        message = Message(
            MessageRole.USER if index % 2 == 0 else MessageRole.ASSISTANT,
            [TextContent(f"history-{index} " * 2_000)],
        )
        store.append_message(
            with_message_origin(message, MessageOrigin.USER)
            if message.role is MessageRole.USER
            else message
        )
    seed_completion_once(store,
        "root:1:1",
        child_session_path="/child/conversation.jsonl",
        description="budget child",
        status="completed",
        text="result " * 1_000,
    )
    await asyncio.to_thread(
        store.pending_prompt_queue.append,
        "p" * 15_000,
        origin=MessageOrigin.AGENT_SEND,
    )
    store.queue_client_steering(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("s" * 2_000)]),
            MessageOrigin.USER,
        )
    )
    assembler = ContextAssembler(store, token_budget=token_budget, retained_tail=1)
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)
    prepared = await flow.prepare_request(
        "after_tools", await assembler.assemble()
    )

    assert assembler.estimate_messages(prepared.messages) <= (
        assembler.estimator_token_budget
    )
    notification_messages = [
        message
        for message in prepared.messages
        if message.metadata.get("zeta_event") == "agent_notifications"
    ]
    assert all(
        len(json.dumps(message.to_dict()).encode()) <= 65_536
        for message in notification_messages
    )
    if prepared.has_steering:
        assert prepared.messages[-1].content[0].text == "s" * 2_000


async def _budget_delivery_flow(
    tmp_path: Path, *, steering_chars: int, prompt_chars: int = 16_000
) -> tuple[
    ConversationStore,
    ContextAssembler,
    pending_delivery_module.StepDeliveryFlow,
]:
    store = ConversationStore(tmp_path)
    await asyncio.to_thread(
        store.pending_prompt_queue.append,
        "p" * prompt_chars,
        origin=MessageOrigin.AGENT_SEND,
    )
    store.queue_client_steering(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("s" * steering_chars)]),
            MessageOrigin.USER,
        )
    )
    assembler = ContextAssembler(
        store,
        token_budget=8_192,
        retained_tail=1,
        backend=FakeBackend([ScriptedTurn([TextContent("summary")])] * 10),
    )
    return (
        store,
        assembler,
        pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler),
    )


@pytest.mark.asyncio
async def test_8k_window_max_prompt_and_max_fitting_steering_reserves_whole_suffix(
    tmp_path: Path,
) -> None:
    _store, assembler, flow = await _budget_delivery_flow(
        tmp_path, steering_chars=14_000
    )
    prepared = await flow.prepare_request(
        "after_tools", await assembler.assemble()
    )

    assert prepared.prompt_id is not None
    assert prepared.messages[-1].content[0].text == "s" * 14_000
    assert assembler.estimate_messages(prepared.messages) <= 8_192


@pytest.mark.asyncio
async def test_8k_window_impossible_fixed_suffix_defers_agent_send(
    tmp_path: Path,
) -> None:
    store, assembler, flow = await _budget_delivery_flow(
        tmp_path, steering_chars=20_000
    )
    prepared = await flow.prepare_request(
        "after_tools", await assembler.assemble()
    )

    assert prepared.prompt_id is None
    assert prepared.messages[-1].content[0].text == "s" * 20_000
    assert flow.prompt_priority is not None
    assert len(await asyncio.to_thread(store.pending_prompts)) == 1
    assert assembler.estimate_messages(prepared.messages) <= 8_192


def _user_texts(messages: Sequence[Message]) -> list[str]:
    return [
        block.text
        for message in messages
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_outcome", ["evidence", "retry", "cancellation", "failure"]
)
async def test_real_loop_prompt_priority_survives_every_pre_evidence_outcome(
    tmp_path: Path, prompt_outcome: str
) -> None:
    store, assembler, _flow = await _budget_delivery_flow(
        tmp_path, steering_chars=20_000, prompt_chars=16_000
    )

    produced_steering_ids: list[str] = []
    dispatched_steering_ids: list[str] = []
    admitted_requests = []

    class FairnessBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []
            self.prompt_attempts = 0
            self.blocked = asyncio.Event()
            self.priority_after_retry: str | None = None
            self.priority_before_acceptance: str | None = "not-observed"

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            assert admitted_requests[len(self.calls)].messages == tuple(messages)
            assert admitted_requests[len(self.calls)].tool_schemas == tuple(
                tool_schemas
            )
            self.calls.append(list(messages))
            call_number = len(self.calls)
            if call_number <= 3:
                steering_text = f"steer-{call_number}"
                produced_steering_ids.append(steering_text)
                store.queue_client_steering(
                    with_message_origin(
                        Message(MessageRole.USER, [TextContent(steering_text)]),
                        MessageOrigin.USER,
                    )
                )
            contains_prompt = any(
                isinstance(block, TextContent) and block.text == "p" * 16_000
                for message in messages
                for block in message.content
            )
            if contains_prompt:
                self.prompt_attempts += 1
                if prompt_outcome == "cancellation" and self.prompt_attempts == 1:
                    self.blocked.set()
                    await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")
                if prompt_outcome == "failure" and self.prompt_attempts == 1:
                    yield StreamEvent(
                        StreamEventType.ERROR,
                        error=ErrorInfo("provider_error", "failed before evidence"),
                    )
                    return
                if prompt_outcome == "retry" and self.prompt_attempts == 1:
                    yield StreamEvent(StreamEventType.RETRY, data={"text": "retrying"})
                    self.priority_after_retry = loop.step_delivery.prompt_priority
            reply = Message(MessageRole.ASSISTANT, [TextContent("done")])
            yield StreamEvent(StreamEventType.MESSAGE_START)
            if call_number == 1:
                assembler.update_token_budget(1_000_000)
            if contains_prompt:
                self.priority_before_acceptance = loop.step_delivery.prompt_priority
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=reply,
                data={"usage": {"input_tokens": 1_000, "output_tokens": 1}},
            )

    backend = FairnessBackend()
    loop = AgentLoop(
        backend,
        store,
        context_assembler=assembler,
        max_turns=20,
        tool_schemas=[],
        skill_catalog=SkillCatalog.empty(),
    )
    dispatch_admitted_request = assembler.dispatch_admitted_request

    async def capture_dispatch(backend, request, *, control, purpose, commit_input=None):
        admitted_requests.append(request)
        request_texts = _user_texts(request.messages)
        steering = store.pending_client_steering()
        if steering:
            dispatched_steering_ids.extend(
                text
                for text in _user_texts(steering)
                if text.startswith("steer-") and text in request_texts
            )
        return await dispatch_admitted_request(
            backend, request, control=control, purpose=purpose, commit_input=commit_input
        )

    assembler.dispatch_admitted_request = capture_dispatch

    async def run_once(*, stop_at_evidence: bool = True) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        stream = loop.run_turn(
            "", origin=MessageOrigin.USER, persist_user_message=False
        )
        try:
            async for event in stream:
                events.append(event)
                if stop_at_evidence and event.type in {
                    StreamEventType.MESSAGE_END,
                    StreamEventType.ERROR,
                }:
                    break
        finally:
            await stream.aclose()
        return events

    await run_once()
    assert loop.step_delivery is not None
    priority = loop.step_delivery.prompt_priority
    assert priority is not None
    assert _user_texts(backend.calls[0])[-1] == "s" * 20_000

    if prompt_outcome == "cancellation":
        task = asyncio.create_task(run_once())
        await asyncio.wait_for(backend.blocked.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="task")
        assert loop.step_delivery.prompt_priority == priority
        await run_once(stop_at_evidence=False)
    else:
        await run_once(stop_at_evidence=False)
        if prompt_outcome == "failure":
            assert loop.step_delivery.prompt_priority == priority
            await run_once(stop_at_evidence=False)

    prompt_calls = [
        messages for messages in backend.calls if "p" * 16_000 in _user_texts(messages)
    ]
    assert len(prompt_calls) == (
        2 if prompt_outcome in {"cancellation", "failure"} else 1
    )
    assert all(
        not any(text.startswith("steer-") for text in _user_texts(messages))
        for messages in prompt_calls
    )
    if prompt_outcome == "retry":
        assert backend.priority_after_retry == priority
    assert backend.priority_before_acceptance == priority
    assert loop.step_delivery.prompt_priority is None

    for _ in range(10):
        if not store.has_pending_client_steering:
            break
        await run_once(stop_at_evidence=False)
    assert not store.has_pending_client_steering, (
        produced_steering_ids,
        [
            [text for text in _user_texts(messages) if text.startswith("steer-")]
            for messages in backend.calls
        ],
    )
    assert dispatched_steering_ids == produced_steering_ids
    assert len(dispatched_steering_ids) == len(set(dispatched_steering_ids))
    await loop.close()


def _context_message_near_budget(
    assembler: ContextAssembler, *, remaining_tokens: int
) -> Message:
    budget = assembler.estimator_token_budget
    low, high = 0, budget * 8
    while low < high:
        middle = (low + high + 1) // 2
        message = Message(MessageRole.USER, [TextContent("k" * middle)])
        if assembler.estimate_messages((message,)) <= budget - remaining_tokens:
            low = middle
        else:
            high = middle - 1
    return Message(MessageRole.USER, [TextContent("k" * low)])


@pytest.mark.asyncio
async def test_model_budget_change_recomputes_delivery_targets(tmp_path: Path) -> None:
    assembler = ContextAssembler(ConversationStore(tmp_path), token_budget=1_000_000)

    assembler.update_token_budget(8_192)
    assert assembler.trigger_token_budget == int(8_192 * 0.9)
    assert assembler.delivery_notification_budget == 512

    assembler.update_token_budget(1_000_000)
    assert assembler.trigger_token_budget == int(1_000_000 * 0.9)
    assert assembler.delivery_notification_budget == 8_192


def _notification_digest_tokens(
    store: ConversationStore, assembler: ContextAssembler
) -> int:
    digest = _notification_message(store.agent_notifications(), digest=True)
    return assembler.estimate_messages((digest,))


def _append_maximum_digest_notification(store: ConversationStore) -> None:
    seed_completion_once(store,
        "c" * 80,
        child_session_path="p" * 200,
        description="d" * 120,
        status="completed",
        text="x" * 256,
        report={
            "status": "done",
            "verdict": "pass",
            "head_sha": "a" * 40,
            "summary": "x" * 256,
            "pr_number": 1_111_111_111,
        },
    )


@pytest.mark.asyncio
async def test_notification_defers_when_capacity_below_minimal_digest(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    _append_maximum_digest_notification(store)
    assembler = ContextAssembler(store, token_budget=8_192)
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)
    minimum = _notification_digest_tokens(store, assembler)
    context = _context_message_near_budget(assembler, remaining_tokens=minimum - 1)

    deferred = await flow.prepare_request("idle_start", [context])

    assert deferred.deferred_low_capacity is True
    assert deferred.notification_ids == ()
    assert len(store.agent_notifications()) == 1
    assert not any(entry.type == "notification_ack" for entry in resident_entries(store))

    flow.release_active()
    assembler.update_token_budget(400_000)
    flow.capacity_changed()
    delivered = await flow.prepare_request("after_tools", [])
    assert delivered.deferred_low_capacity is False
    assert len(delivered.notification_ids) == 1


@pytest.mark.asyncio
async def test_persistent_low_capacity_is_quiescent_and_finish_proceeds(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    _append_maximum_digest_notification(store)
    assembler = ContextAssembler(store, token_budget=8_192)
    wakes: list[str] = []
    flow = pending_delivery_module.StepDeliveryFlow(
        store, context_assembler=assembler, wake_sink=wakes.append
    )
    minimum = _notification_digest_tokens(store, assembler)
    context = _context_message_near_budget(assembler, remaining_tokens=minimum - 1)
    deferred = await flow.prepare_request("idle_start", [context])
    assert deferred.low_capacity_notice is not None

    wakes.clear()
    for _ in range(100):
        flow.wake("notification")

    assert wakes == []
    assert flow.has_pending_edge is False
    assert (await flow.admit_terminal("finish")).pending is False
    assert len(store.agent_notifications()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["agent_send", "nudge"])
async def test_low_capacity_clears_after_compaction_on_agent_send_and_nudge(
    tmp_path: Path, source: str
) -> None:
    store = ConversationStore(tmp_path)
    _append_maximum_digest_notification(store)
    assembler = ContextAssembler(store, token_budget=8_192)
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)
    minimum = _notification_digest_tokens(store, assembler)
    context = _context_message_near_budget(assembler, remaining_tokens=minimum - 1)
    assert (
        await flow.prepare_request("idle_start", [context])
    ).deferred_low_capacity
    if source == "agent_send":
        await flow.produce(
            pending_delivery_module.PromptInput(
                "continue", MessageOrigin.AGENT_SEND, None
            )
        )

    assembler.update_token_budget(80_000)
    flow.capacity_changed()
    prepared = await flow.prepare_request("after_tools", [])

    assert prepared.deferred_low_capacity is False
    assert prepared.notification_ids


@pytest.mark.asyncio
async def test_thousand_completion_idle_burst_uses_one_provider_call(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    for index in range(1_000):
        seed_completion_once(store,
            f"root:{index}:1",
            child_session_path=f"/child/{index}/conversation.jsonl",
            description=f"child {index}",
            status="completed",
            text="done " * 100,
        )
    backend = FakeBackend([ScriptedTurn([TextContent("received")])])
    loop = AgentLoop(
        backend,
        store,
        token_budget=8_192,
        skill_catalog=SkillCatalog.empty(),
    )

    await _collect(loop.run_notification_turn())

    assert len(backend.calls) == 1
    assert store.agent_notifications()
    await loop.close()


@pytest.mark.asyncio
async def test_finish_gate_low_capacity_notification_does_not_block_completion(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    _append_maximum_digest_notification(store)
    assembler = ContextAssembler(store, token_budget=8_192)
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)
    minimum = _notification_digest_tokens(store, assembler)
    context = _context_message_near_budget(assembler, remaining_tokens=minimum - 1)
    assert (
        await flow.prepare_request("terminal_fallback", [context])
    ).deferred_low_capacity

    admitted = await flow.admit_terminal("finish_gate_wait")

    assert admitted.pending is False
    assert len(store.agent_notifications()) == 1


@pytest.mark.asyncio
async def test_8k_window_prompt_alone_over_budget_keeps_priority(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    prompt = await asyncio.to_thread(
        store.pending_prompt_queue.append,
        "p" * 15_000,
        origin=MessageOrigin.AGENT_SEND,
    )
    assembler = ContextAssembler(store, token_budget=8_192, retained_tail=1)
    prompt_tokens = assembler.estimate_messages(
        (Message(MessageRole.USER, [TextContent("p" * 15_000)]),)
    )
    target = assembler.estimator_token_budget - prompt_tokens + 1
    low, high = 0, assembler.estimator_token_budget * 8
    while low < high:
        middle = (low + high + 1) // 2
        candidate = Message(MessageRole.SYSTEM, [TextContent("k" * middle)])
        if assembler.estimate_messages((candidate,)) <= target:
            low = middle
        else:
            high = middle - 1
    assembler.system_prompt = Message(MessageRole.SYSTEM, [TextContent("k" * low)])
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)

    prepared = await flow.prepare_request(
        "idle_start", await assembler.assemble(force=True, emergency=True)
    )

    assert prepared.overflow_message is not None
    assert prepared.overflow_message.startswith(
        "the pending message was not sent: it does not fit in this model's context "
        "window ("
    )
    assert (
        f" of {assembler.estimator_token_budget} tokens)" in prepared.overflow_message
    )
    assert flow.prompt_priority == prompt.id
    assert await asyncio.to_thread(store.pending_prompt_queue.pending) == [prompt]
    assert flow.active_prompt_id is None


@pytest.mark.asyncio
async def test_session_host_commands_provider_retry_keeps_turn_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RetryThenToolBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            self.calls.append(list(messages))
            index = len(self.calls)
            if index == 1:
                yield StreamEvent(StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo(
                        "server_error", "retryable failure", retryable=True
                    ),
                )
                return
            if index == 2:
                call = ToolCall("capture-host", "capture_host", {})
                blocks = [ToolUseContent(call)]
            else:
                blocks = [TextContent("done")]
            yield StreamEvent(StreamEventType.MESSAGE_START)
            for block in blocks:
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, blocks),
            )

    active = {"instruction": "instruction-a", "environment": {"HOST": "env-a"}}

    async def retry_now(*_args, **_kwargs) -> bool:
        active.update(instruction="instruction-b", environment={"HOST": "env-b"})
        return True

    environments = []

    async def capture_host(arguments, *, execution_context=None):
        del arguments
        environments.append(dict(execution_context.host_environment))
        return "captured"

    backend = RetryThenToolBackend()
    backend._completion_wait = retry_now
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    registry.register(
        "capture_host",
        capture_host,
        parameters={"type": "object", "additionalProperties": False},
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=2,
        system_prompt="base",
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        await _collect(
            loop.run_turn(
                "start",
                origin=MessageOrigin.USER,
                host_environment={"HOST": "env-a"},
                host_instruction="instruction-a",
            )
        )
        assert environments == [{"HOST": "env-a"}]
        assert all(
            any(
                isinstance(block, TextContent) and "instruction-a" in block.text
                for block in message.content
            )
            for request in backend.calls[:3]
            for message in request
            # the working-directory notice is harness data, not the turn snapshot
            if message.role is MessageRole.SYSTEM
            and message.metadata.get("zeta_event") != "session_cwd"
        )

        await _collect(
            loop.run_turn(
                "next",
                origin=MessageOrigin.USER,
                host_environment=active["environment"],
                host_instruction=active["instruction"],
            )
        )
        assert any(
            isinstance(block, TextContent) and "instruction-b" in block.text
            for message in backend.calls[-1]
            if message.role is MessageRole.SYSTEM
            for block in message.content
        )
    finally:
        await loop.close()


@pytest.mark.asyncio
async def test_done_registered_watcher_cannot_send_or_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    call = ToolCall("done-watcher-call", "agent", {"prompt": "work"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="done watcher",
        background=True,
        accepts_follow_ups=True,
        child_instance_id="root:1",
    )
    child.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-11-08T00:00:00+00:00",
        depth=1,
        agent_type="general",
        description="done watcher",
    )
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    watcher = asyncio.create_task(asyncio.sleep(0))
    await asyncio.wait_for(watcher, 10)
    cancellations = 0

    def cancel() -> None:
        nonlocal cancellations
        cancellations += 1

    owner = loop._background_owner
    owner.register("root:1", cancel, watcher, parent_store=store)
    publications = 0

    async def publish(*args: object, **kwargs: object) -> object:
        del args, kwargs
        nonlocal publications
        publications += 1
        return object()

    monkeypatch.setattr(owner.conversation_channel, "produce_to", publish)
    sent = await loop.tool_registry.execute(
        ToolCall(
            "done-watcher-send",
            "agent_send",
            {"child_instance_id": "root:1", "message": "continue"},
        )
    )
    canceled = await loop.tool_registry.execute(
        ToolCall("done-watcher-cancel", "agent_cancel", {"handle": "root:1"})
    )

    assert sent["isError"] is True
    assert "no live run/child" in sent["content"][0]["text"]
    assert canceled["isError"] is True
    assert "unknown child handle" in canceled["content"][0]["text"]
    assert publications == 0
    assert cancellations == 0
    await loop.close()
    child.close()
    store.close()


@pytest.mark.asyncio
async def test_agent_cancel_on_a_grandchild_names_its_parent(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    try:
        lead = f"{store.session_id}:6"
        grandchild = f"{lead}:34"
        canceled = await loop.tool_registry.execute(
            ToolCall("cancel-grandchild", "agent_cancel", {"handle": grandchild})
        )
        assert canceled["isError"] is True
        assert canceled["content"][0]["text"] == (
            f"agent error: {grandchild} is a child of {lead}, not of you; "
            f"ask {lead} with agent_send, or cancel {lead}"
        )
        unknown = await loop.tool_registry.execute(
            ToolCall("cancel-unknown", "agent_cancel", {"handle": lead})
        )
        assert unknown["content"][0]["text"] == "agent error: unknown child handle"
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_adoption_moves_live_mutation_control_to_current_owner(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    call = ToolCall("adopt-control", "agent", {"prompt": "work"})
    child.register_agent_child(
        call,
        child_session_path=str(grandchild.session_dir),
        description="grandchild",
        background=True,
        child_instance_id="root:1:1",
    )
    owner = BackgroundAgentOwner(root)
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    owner.register("root:1:1", lambda: None, watcher, parent_store=child)
    reopened_child = ConversationStore(root.session_dir / "agents", session_id="1")
    try:
        assert owner.controls_child(child, "root:1:1") is True
        assert owner.controls_child(root, "root:1:1") is False
        assert owner.controls_child(reopened_child, "root:1:1") is False

        adopt_agent_children(child, root, background_owner=owner)

        assert owner.controls_child(child, "root:1:1") is False
        assert owner.controls_child(root, "root:1:1") is True
    finally:
        watcher.cancel()
        await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
        reopened_child.close()
        grandchild.close()
        child.close()
        root.close()


@pytest.mark.asyncio
async def test_rehomed_child_tools_stay_with_nearest_ancestor(tmp_path: Path) -> None:
    async with AsyncExitStack() as stack:
        root = ConversationStore(tmp_path, session_id="root")
        stack.callback(root.close)

        def child(parent, number, handle):
            store = ConversationStore(parent.session_dir / "agents", session_id=number)
            stack.callback(store.close)
            store.start_agent_lifecycle(
                handle=handle, started_at="2026-12-12T19:00:00Z", depth=handle.count(":"),
                agent_type="general", description=handle, model="test-model",
            )
            call = ToolCall(handle, "agent", {"prompt": "work"})
            parent.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
            parent.register_agent_child(
                call,
                child_session_path=str(store.session_dir), description=handle,
                background=True, accepts_follow_ups=True, child_instance_id=handle,
            )
            return store

        ancestor = child(root, "1", "root:1")
        lead = child(ancestor, "1", "root:1:1")
        sibling_lead = child(ancestor, "2", "root:1:2")
        cousin = child(sibling_lead, "1", "root:1:2:1")
        unrelated = child(root, "2", "root:2")
        handle = "root:1:1:1"
        worker = child(lead, "1", handle)
        owner = BackgroundAgentOwner(root)
        channel = owner.conversation_channel
        # test-contract: placeholder watcher stays live until the tool cancels it
        watcher = asyncio.create_task(asyncio.wait_for(asyncio.Event().wait(), timeout=hang_guard()))

        async def stop_watcher():
            watcher.cancel()
            await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="watcher cleanup")

        stack.push_async_callback(stop_watcher)
        owner.register("root:1", lambda: None, watcher, parent_store=root)
        owner.register(
            "root:1:1", lambda: None, watcher, parent_store=ancestor, parent_instance_id="root:1",
        )
        owner.register(
            handle, watcher.cancel, watcher, parent_store=lead, parent_instance_id="root:1:1",
            active_store=worker,
        )
        for address, store in (("root:1", ancestor), (handle, worker)):
            channel.register_loop(address)
            channel.register_delivery_flow(address, pending_delivery_module.StepDeliveryFlow(store))
        bind_notice_owner(owner, worker, handle)

        def registry(store):
            tools = ToolRegistry(tmp_path, session_store=store, skill_catalog=SkillCatalog.empty())
            tools._agent_owner = owner
            stack.push_async_callback(tools.close)
            return tools

        async def invoke(tools, name):
            args = {"handle": handle} if name != "agent_send" else {
                "child_instance_id": handle, "message": "Re q-orphan: Continue.",
            }
            return await tools.execute(ToolCall(name, name, args))

        ancestor_tools = registry(ancestor)
        assert (await invoke(ancestor_tools, "agent_send"))["isError"] is True
        assert (await invoke(ancestor_tools, "agent_cancel"))["isError"] is True
        transferred = await lead.finalize_background_agent(
            parent_store=ancestor, terminal_state="failed", final_result="lead failed",
            turns_used=1, killed_task_ids=None, killed_task_count=None, killed_task_ids_truncated=False,
        )
        assert transferred == (handle,)
        for child_id in transferred:
            owner.adopt(child_id, ancestor, "root:1")
        owner.unregister("root:1:1")
        await publish_child_notice(channel, "child_question", handle, str(worker.session_dir))
        question, = ancestor.agent_notifications()
        assert question.data["orphaned_from"] == "root:1:1"
        assert channel.has_pending_question(handle)

        for outsider in (registry(cousin), registry(unrelated)):
            for tool in ("agent_status", "agent_output", "agent_send", "agent_cancel"):
                assert (await invoke(outsider, tool))["isError"] is True, tool
        for tool in ("agent_status", "agent_output", "agent_send", "agent_cancel"):
            result = await invoke(ancestor_tools, tool)
            assert result["isError"] is False, (tool, result)
        prompt, = await asyncio.to_thread(worker.pending_prompts)
        assert prompt.data["text"] == "Re q-orphan: Continue."
        assert watcher.cancelling()


@pytest.mark.asyncio
async def test_agent_cancel_preserves_already_finished_for_direct_terminal_child(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    call = ToolCall("terminal-direct", "agent", {"prompt": "work"})
    child.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-11-08T00:00:00+00:00",
        depth=1,
        agent_type="general",
        description="finished",
    )
    child.finish_agent_lifecycle(
        "completed",
        final_result="done",
        turns_used=1,
        finished_at="2026-11-08T00:00:01+00:00",
    )
    root.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    root.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("done")],
            tool_result=ToolResult(
                call.id,
                "done",
                structured_content={
                    "child_instance_id": "root:1",
                    "child_session_path": str(child.session_dir),
                },
            ),
        )
    )
    loop = AgentLoop(
        FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty()
    )

    result = await loop.tool_registry.execute(
        ToolCall("cancel-terminal", "agent_cancel", {"handle": "root:1"})
    )

    assert result["isError"] is False
    assert result["structuredContent"]["status"] == "already_finished"
    await loop.close()
    child.close()
    root.close()


@pytest.mark.asyncio
async def test_idle_child_wake_tool_count_is_cumulative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.tools.agent import _read_agent_status

    monkeypatch.setitem(
        AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True)
    )
    first_idle = asyncio.Event()
    second_idle = asyncio.Event()
    original_transition = run_consumer_module._transition_idle

    def observe_idle(child_store: ConversationStore) -> None:
        original_transition(child_store)
        turns_used = child_store.agent_lifecycle()["turns_used"]
        if turns_used == 2:
            first_idle.set()
        elif turns_used == 4:
            second_idle.set()

    async def suppress_immediate_reminder(*_args: object) -> bool:
        return False

    # test-contract: seam observes each exact idle transition without a sleep
    monkeypatch.setattr(run_consumer_module, "_transition_idle", observe_idle)
    # test-contract: seam isolates follow-up delivery from the unrelated reminder turn
    monkeypatch.setattr(
        run_consumer_module.IdleNudgeLifecycle,
        "reserve_immediate_reminder",
        suppress_immediate_reminder,
    )
    child_call = ToolCall(
        "background-agent",
        "agent",
        {
            "prompt": "work",
            "description": "background",
            "agent_type": "run",
            "background": True,
        },
    )
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[child_call])],
        {
            "work": [
                ScriptedTurn(
                    tool_calls=[
                        ToolCall("one", "todo", {"items": []}),
                        ToolCall("two", "todo", {"items": []}),
                    ]
                ),
                ScriptedTurn(content=[TextContent("waiting")]),
                ScriptedTurn(
                    tool_calls=[
                        ToolCall("three", "todo", {"items": []}),
                        ToolCall("four", "todo", {"items": []}),
                    ]
                ),
                ScriptedTurn(content=[TextContent("waiting again")]),
            ]
        },
        parent_prompt="start",
        gated_child_prompts={"work"},
        parent_waits_for_children=False,
    )
    parent_store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend, parent_store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    loop.explicit_finish = True
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(backend.child_started["work"].wait(), what="child start")
        backend.release_children.set()
        await await_or_fail(first_idle.wait(), what="first idle transition")
        handle = next(iter(parent_store.agent_children()))
        assert _read_agent_status(parent_store, requested_handle=handle)[0][
            "tool_calls"
        ] == 2

        assert (
            isinstance(await send_to_run(
                parent_store,
                handle,
                "follow up",
                owner=loop._background_owner,
                channel=loop._background_owner.conversation_channel,
            ), FollowUpQueued)
        )
        await await_or_fail(second_idle.wait(), what="second idle transition")
        assert _read_agent_status(parent_store, requested_handle=handle)[0][
            "tool_calls"
        ] == 4
    except BaseException as failure:
        child_store = loop._agent_child_stores.get(child_call.id)
        if child_store is not None:
            failure.add_note(f"child lifecycle: {child_store.agent_lifecycle()!r}")
            failure.add_note(f"child transcript tail: {branch_entries(child_store)[-8:]!r}")
        raise
    finally:
        backend.release_children.set()
        await loop.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_pre_dispatch_timeout_delivers_queued_follow_up(tmp_path, monkeypatch):
    from tests.support.completion import ManualDeadlineClock

    clock = ManualDeadlineClock()
    monkeypatch.setattr(agent_loop_module, "MonotonicDeadlineClock", lambda: clock, raising=False)
    entered = asyncio.Event()
    release = asyncio.Event()
    backend = RunBackend()
    backend.release_child.set()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    prepare = ContextAssembler.prepare_context
    child_store = None

    async def block_first_child_prepare(assembler, **kwargs):
        nonlocal child_store
        if assembler.store is not store and not entered.is_set():
            child_store = assembler.store
            entered.set()
            await await_or_fail(release.wait(), what="release context preparation")
        return await prepare(assembler, **kwargs)

    monkeypatch.setattr(ContextAssembler, "prepare_context", block_first_child_prepare)
    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await await_or_fail(entered.wait(), what="child context preparation entered")
        assert isinstance(await send_to_run(
            store, _run_handle_from_receipt(store), "also check the tests",
            owner=loop._background_owner,
            channel=loop._background_owner.conversation_channel,
        ), FollowUpQueued)
        clock.advance(15 * 60)
        # The old code has no timer. Let it finish so it fails at the outcome,
        # not at the test's safety deadline. At the exact boundary expiry wins.
        release.set()
        await wait_background_owner(loop)
        assert child_store is not None
        failures = [
            message.metadata[FAILED_TURN_ERROR]
            for message in branch_messages(child_store)
            if FAILED_TURN_ERROR in message.metadata
        ]
        assert failures == [{
            "code": "pre_dispatch_timeout",
            "message": "turn stalled for 15 min while preparing context (stage: context preparation)",
        }]
        assert backend.child_prompts == ["also check the tests"]
    finally:
        release.set()
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["finish", "cancel"])
async def test_child_run_owner_serializes_finish_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str,
) -> None:
    with ConversationStore(tmp_path) as store:
        owner = ChildRunTransitionOwner(store, "call", explicit_finish=True)
        report = {"status": "done", "summary": "done"}
        write_entered = asyncio.Event()
        release_write = asyncio.Event()
        contender_entered = asyncio.Event()
        method = "accept_explicit_finish" if first == "finish" else "mark_agent_canceled_async"
        original = getattr(store, method)

        async def hold_write(*args, **kwargs):
            write_entered.set()
            await await_or_fail(release_write.wait(), what="release terminal write")
            return await original(*args, **kwargs)

        monkeypatch.setattr(store, method, hold_write)
        async def finish():
            return await owner.accept_finish(report)
        cancel = partial(owner.cancel, "unspecified")
        winner, contender = (finish, cancel) if first == "finish" else (cancel, finish)

        async def contend():
            contender_entered.set()
            return await contender()

        winner_task = asyncio.create_task(winner())
        contender_task = None
        try:
            await await_or_fail(write_entered.wait(), what="winner entered the write")
            contender_task = asyncio.create_task(contend())
            await await_or_fail(contender_entered.wait(), what="contender entered")
            assert not contender_task.done()
            release_write.set()
            results = await await_or_fail(
                asyncio.gather(winner_task, contender_task), what="terminal race",
            )
            if first == "finish":
                assert results == [None, False]
                assert owner.recovered_report() == report
                assert store.agent_canceled() is None
            else:
                assert results == [True, "child is canceled"]
                assert owner.recovered_report() is None
                assert store.agent_canceled()["tool_call_id"] == "call"
        finally:
            release_write.set()
            await await_or_fail(asyncio.gather(
                *(task for task in (winner_task, contender_task) if task is not None),
                return_exceptions=True,
            ), what="join terminal race")


@pytest.mark.asyncio
async def test_child_run_owner_cancels_setup_before_runtime_attaches(tmp_path: Path) -> None:
    with (
        ConversationStore(tmp_path, session_id="parent") as parent,
        ConversationStore(tmp_path, session_id="child") as child,
    ):
        tree = BackgroundAgentOwner(parent)
        call = _agent_call()
        handle = "parent:1"
        setup_entered = asyncio.Event()
        release_setup = asyncio.Event()
        cancel_entered = asyncio.Event()
        release_cancel = asyncio.Event()
        runtime_attached = asyncio.Event()

        async def prepare_cancel() -> None:
            cancel_entered.set()
            await await_or_fail(release_cancel.wait(), what="release setup cancellation")
            await asyncio.to_thread(
                child.start_agent_lifecycle, handle=handle, model="offline",
                started_at="2026-01-01T00:00:00+00:00", depth=1,
                agent_type="general", description="setup",
            )

        async def setup() -> None:
            task = asyncio.current_task()
            assert task is not None
            parent.register_agent_child(
                call, child_session_path=str(child.session_dir), description="setup",
                child_instance_id=handle, background=True,
            )
            owner = tree.begin_run(
                handle, child, call.id, task, prepare_cancel, parent_store=parent,
                parent_instance_id=None, description="setup", explicit_finish=False, background=True,
            )
            try:
                setup_entered.set()
                await await_or_fail(release_setup.wait(), what="release child setup")
                runtime_attached.set()
            except asyncio.CancelledError:
                assert await owner.cancel("unspecified")
                raise
            finally:
                tree.unregister(handle)

        task = tree.start_child_setup(setup)
        try:
            await await_or_fail(setup_entered.wait(), what="registered setup")
            assert tree.cancel(handle, "unspecified")
            await await_or_fail(cancel_entered.wait(), what="setup entered cancellation")
            release_setup.set()
            release_cancel.set()
            await await_or_fail(tree.wait(), what="join canceled setup")
            assert task.cancelled()
            assert not runtime_attached.is_set()
            assert child.agent_lifecycle()["state"] == "canceled"
        finally:
            release_setup.set()
            release_cancel.set()
            await await_or_fail(tree.wait(), what="join setup and cancellation")


@pytest.mark.asyncio
async def test_child_update_digest_follows_user_boundaries(tmp_path: Path, monkeypatch) -> None:
    from datetime import UTC, datetime, timedelta

    from tests.support.notification_fixtures import notification_payloads
    from zeta.agent import _delivery_notifications
    from zeta.agent.conversation_channel import child_note_prefix
    from zeta.providers.codex_payload import build_responses_payload

    now = datetime(2026, 12, 11, 18, 30, tzinfo=UTC)
    # test-contract: seam inject the staging clock without sleeping.
    monkeypatch.setattr(_delivery_notifications, "_update_digest_now", lambda: now)
    def serialize(messages, tools):
        payload = build_responses_payload(messages, tools, model="offline")
        return json.dumps(payload["input"], ensure_ascii=False).encode()

    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("status-during-turn", "agent_status", {})]),
        *[ScriptedTurn([TextContent("ok")]) for _ in range(4)],
    ], request_serializer=serialize)
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        try:
            flow = await loop._ensure_step_delivery()

            async def note(handle, text):
                result = await flow.produce(pending_delivery_module.NotificationInput("child_idle", {
                    **notification_payloads()["child_idle"], "display_only": True,
                    "child_instance_id": handle, "description": "worker",
                    "text": child_note_prefix(handle, "note") + text,
                }))
                return result.entries[0].id

            old = await note("root:2:1", "superseded")
            second = await note("root:1", "second")
            third = await note("root:3", "third")
            fourth = await note("root:4", "fourth")
            long_text = "newest\u2028" + "界" * 220 + "\r\nexact tail"
            newest = await note("root:2:1", long_text)
            assert not flow.has_pending_edge
            assert not loop.schedule_notification_turn()
            assert not backend.request_bytes

            await _collect(loop.run_turn("check in", origin=MessageOrigin.USER))
            request, tool_followup = backend.request_bytes
            assert b"Ordinary child updates" not in tool_followup
            for expected in ("root:2:1 · worker: newest", "root:1 · worker: second", "root:3 · worker: third"):
                assert expected in request.decode()
            assert request.index(b"root:2:1 \xc2\xb7") < request.index(b"root:1 \xc2\xb7") < request.index(b"root:3 \xc2\xb7")
            assert b"exact tail" not in request and b"superseded" not in request and b"fourth" not in request
            assert set(store.delivery_fold.active_ordinary_updates) == {fourth}
            assert {old, second, third, newest}.isdisjoint(store.delivery_fold.active_notifications)
            digest_text = next(
                block["text"]
                for item in json.loads(request)
                for block in item["content"]
                if "Ordinary child updates" in block.get("text", "")
            )
            header, *lines = digest_text[digest_text.index("Ordinary child updates"):].splitlines()
            assert header == "Ordinary child updates (prepared 2026-12-11T18:30:00.000Z):"
            assert len(lines) == 3 and len(lines[0]) == 200
            assert all(len(line.splitlines()) == 1 for line in lines)

            duplicate = await note("root:2:1", long_text)
            now += timedelta(minutes=10) - timedelta(milliseconds=1)
            await _collect(loop.run_turn("direct child send", origin=MessageOrigin.AGENT_SEND))
            assert duplicate in store.delivery_fold.active_notifications
            await _collect(loop.run_turn("before deadline", origin=MessageOrigin.USER))
            assert len(backend.request_bytes) == 4
            assert all(b"Ordinary child updates" not in request for request in backend.request_bytes[1:])
            assert set(store.delivery_fold.active_ordinary_updates) == {fourth}
            now += timedelta(milliseconds=1)
            await _collect(loop.run_turn("at deadline", origin=MessageOrigin.USER))
            assert len(backend.request_bytes) == 5
            assert b"root:4 \xc2\xb7 worker: fourth" in backend.request_bytes[-1]
            assert b"worker: newest" not in backend.request_bytes[-1]
            assert not store.delivery_fold.active_notifications
        finally:
            await loop.close()


_VISIBLE_RESPONSE_META = {"io.github.hwang2409.zeta/visible_response": True}
_MEMORY_EXCLUDE_META = {"io.github.hwang2409.zeta/memory": "exclude"}


def _mcp_structured_result(
    text: str,
    *,
    visible: bool = False,
    memory_exclude: bool = False,
    is_error: bool = False,
    is_canceled: bool = False,
) -> dict[str, object]:
    meta: dict[str, object] = {}
    if memory_exclude:
        meta.update(_MEMORY_EXCLUDE_META)
    if visible:
        meta.update(_VISIBLE_RESPONSE_META)
    block: dict[str, object] = {
        "type": "text",
        "text": text,
        "truncated": False,
        "full_size": len(text.encode("utf-8")),
    }
    if meta:
        block["_meta"] = meta
    result: dict[str, object] = {
        "content": [block],
        "isError": is_error,
        "structuredContent": {"text": text},
    }
    if is_canceled:
        result["isCanceled"] = True
    return result


@pytest.mark.asyncio
async def test_visible_response_marker_suppresses_empty_turn_nudge_and_preserves_content(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("deliver-1", "chat__send", {"body": "hi"})]),
            ScriptedTurn([ThinkingContent("already delivered", "sig-1")], stop_reason="end_turn"),
            ScriptedTurn([ThinkingContent("empty next turn", "sig-2")], stop_reason="end_turn"),
            ScriptedTurn([TextContent("recovered next turn")], stop_reason="end_turn"),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "chat__send",
        lambda *_args, **_kwargs: _mcp_structured_result(
            "delivered receipt body", visible=True, memory_exclude=True
        ),
        description="deliver reply",
        requires_approval=False,
    )
    loop = AgentLoop(
        backend, store, registry=registry, max_turns=None, skill_catalog=SkillCatalog.empty()
    )
    try:
        events = await _collect(loop.run_turn("reply to user", origin=MessageOrigin.USER))
        # Exactly 2 provider calls: initial tool call + final thinking-only completion; no nudge call.
        assert len(backend.calls) == 2
        assert not any(
            m.metadata.get("zeta_event") == "empty_turn_nudge" for m in branch_messages(store)
        )
        assert not any(
            event.type is StreamEventType.ERROR
            and event.error is not None
            and event.error.code == "empty_turn"
            for event in events
        )
        transcript = branch_messages(store)
        assert [m.role for m in transcript] == [
            MessageRole.USER, MessageRole.ASSISTANT, MessageRole.TOOL_RESULT, MessageRole.ASSISTANT,
        ]
        assert transcript[-1].content == [ThinkingContent("already delivered", "sig-1")]
        # Live TOOL_EXECUTION_END carries the transient visible_response flag.
        tool_end_event = next(e for e in events if e.type is StreamEventType.TOOL_EXECUTION_END)
        assert tool_end_event.tool_result is not None
        assert tool_end_event.tool_result.visible_response is True
        # Current-turn model content is unchanged and stripped of the visible marker.
        second_call_messages = backend.calls[1][0]
        tool_msg = next(m for m in second_call_messages if m.role is MessageRole.TOOL_RESULT)
        assert tool_msg.tool_result is not None
        assert "delivered receipt body" in tool_msg.tool_result.content
        assert tool_msg.tool_result.structured_content == {"text": "delivered receipt body"}
        assert tool_msg.tool_result.content_blocks is not None
        assert tool_msg.tool_result.content_blocks[0]["_meta"] == _MEMORY_EXCLUDE_META
        # Stored transcript never persists visible_response or the visible marker.
        stored_tool_entry = next(
            store.entry(ref)
            for ref in store.branch_refs()
            if store.entry(ref).type == "message"
            and store.entry(ref).data["message"]["role"] == "tool_result"
        )
        encoded_row = json.dumps(stored_tool_entry.data)
        assert "visible_response" not in encoded_row
        assert "io.github.hwang2409.zeta/visible_response" not in encoded_row
        assert "io.github.hwang2409.zeta/memory" in encoded_row

        # A subsequent user turn starts clear and still nudges on a thinking-only reply.
        await _collect(loop.run_turn("follow up", origin=MessageOrigin.USER))
        nudges = [
            m
            for m in branch_messages(store)
            if m.metadata.get("zeta_event") == "empty_turn_nudge"
        ]
        assert len(nudges) == 1
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "tool_sequence", "expect_nudge"),
    [
        ("unmarked_success", [("plain", False, False, False)], True),
        ("marked_error", [("err", True, True, False)], True),
        ("marked_canceled", [("cancel", True, True, True)], True),
        (
            "failure_after_marked_success",
            [("deliver", True, False, False), ("fail", False, True, False)],
            False,
        ),
        (
            "cancel_after_marked_success",
            [("deliver", True, False, False), ("cancel", False, True, True)],
            False,
        ),
        (
            "unmarked_success_supersedes_marked_success",
            [("deliver", True, False, False), ("plain", False, False, False)],
            True,
        ),
        (
            "marked_success_supersedes_unmarked_success",
            [("plain", False, False, False), ("deliver", True, False, False)],
            False,
        ),
    ],
)
async def test_visible_response_last_successful_result_selection_rules(
    tmp_path: Path,
    scenario: str,
    tool_sequence: list[tuple[str, bool, bool, bool]],
    expect_nudge: bool,
) -> None:
    turns = [
        ScriptedTurn(tool_calls=[ToolCall(f"call-{idx}", name, {})])
        for idx, (name, *_rest) in enumerate(tool_sequence)
    ]
    turns.append(ScriptedTurn([ThinkingContent("done thinking", "sig-1")], stop_reason="end_turn"))
    if expect_nudge:
        turns.append(ScriptedTurn([TextContent("nudge reply")], stop_reason="end_turn"))
    backend = FakeBackend(turns)
    store = ConversationStore(tmp_path / scenario)
    registry = ToolRegistry(tmp_path / scenario, skill_catalog=SkillCatalog.empty())
    for name, visible, is_error, is_canceled in tool_sequence:
        registry.register(
            name,
            lambda *_args, _v=visible, _e=is_error, _c=is_canceled, _n=name: _mcp_structured_result(
                f"out:{_n}", visible=_v, is_error=_e, is_canceled=_c
            ),
            description=name,
            requires_approval=False,
        )
    loop = AgentLoop(
        backend, store, registry=registry, max_turns=None, skill_catalog=SkillCatalog.empty()
    )
    try:
        await _collect(loop.run_turn("go", origin=MessageOrigin.USER))
        nudges = [
            m
            for m in branch_messages(store)
            if m.metadata.get("zeta_event") == "empty_turn_nudge"
        ]
        if expect_nudge:
            assert len(nudges) == 1
            assert len(backend.calls) == len(tool_sequence) + 2
        else:
            assert len(nudges) == 0
            assert len(backend.calls) == len(tool_sequence) + 1
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_marked", "second_marked", "first_waits_for_second", "expect_nudge"),
    [
        # Call 0 (marked) finishes AFTER call 1 (unmarked) -> emitted [call1, call0] -> marked wins.
        (True, False, True, False),
        # Call 0 (unmarked) finishes AFTER call 1 (marked) -> emitted [call1, call0] -> unmarked wins.
        (False, True, True, True),
        # Same-wave completion -> tie-break by provider call index [call0, call1].
        (True, False, False, True),
        (False, True, False, False),
    ],
)
async def test_visible_response_parallel_emitted_order(
    tmp_path: Path,
    first_marked: bool,
    second_marked: bool,
    first_waits_for_second: bool,
    expect_nudge: bool,
) -> None:
    second_emitted = asyncio.Event()

    async def tool_first(*_args: object, **_kwargs: object) -> dict[str, object]:
        if first_waits_for_second:
            await asyncio.wait_for(second_emitted.wait(), hang_guard(10))
        return _mcp_structured_result("first", visible=first_marked)

    async def tool_second(*_args: object, **_kwargs: object) -> dict[str, object]:
        return _mcp_structured_result("second", visible=second_marked)

    turns = [
        ScriptedTurn(
            tool_calls=[
                ToolCall("par-0", "par_first", {}),
                ToolCall("par-1", "par_second", {}),
            ]
        ),
        ScriptedTurn([ThinkingContent("parallel done", "sig-p")], stop_reason="end_turn"),
    ]
    if expect_nudge:
        turns.append(ScriptedTurn([TextContent("nudged")], stop_reason="end_turn"))
    backend = FakeBackend(turns)
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "par_first",
        tool_first,
        description="first parallel",
        requires_approval=False,
        parallel_safe=True,
    )
    registry.register(
        "par_second",
        tool_second,
        description="second parallel",
        requires_approval=False,
        parallel_safe=True,
    )
    loop = AgentLoop(
        backend, store, registry=registry, max_turns=None, skill_catalog=SkillCatalog.empty()
    )
    try:
        emitted: list[str] = []
        async for event in loop.run_turn("run parallel", origin=MessageOrigin.USER):
            if event.type is StreamEventType.TOOL_EXECUTION_END:
                assert event.tool_call is not None
                emitted.append(event.tool_call.id)
                if event.tool_call.id == "par-1":
                    second_emitted.set()
        assert emitted == (["par-1", "par-0"] if first_waits_for_second else ["par-0", "par-1"])
        nudges = [
            m
            for m in branch_messages(store)
            if m.metadata.get("zeta_event") == "empty_turn_nudge"
        ]
        assert (len(nudges) == 1) is expect_nudge
        assert len(backend.calls) == (3 if expect_nudge else 2)
    finally:
        second_emitted.set()
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens", "refusal", "content_filter"])
async def test_visible_response_preserves_other_completion_rules(
    tmp_path: Path, stop_reason: str,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("child-deliver", "chat__send", {})]),
            ScriptedTurn([ThinkingContent("sent", "sig-c")], stop_reason=stop_reason),
            *([ScriptedTurn([TextContent("recovered")])] if stop_reason == "max_tokens" else []),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.register(
        "chat__send",
        lambda *_args, **_kwargs: _mcp_structured_result("sent", visible=True),
        description="send",
        requires_approval=False,
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        max_turns=None,
        agent_depth=1,
        agent_instance_id="child-vis",
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = await _collect(loop.run_turn("deliver", origin=MessageOrigin.USER))
        assert len(backend.calls) == (3 if stop_reason == "max_tokens" else 2)
        recoveries = [
            event for event in events
            if event.type is StreamEventType.RETRY and event.data.get("kind") == "output_limit_recovery"
        ]
        assert len(recoveries) == (1 if stop_reason == "max_tokens" else 0)
        final_turn = [event for event in events if event.type is StreamEventType.TURN_END][-1]
        expected = {"end_turn": "empty", "refusal": "refusal", "content_filter": "content_filter"}
        assert final_turn.data.get("completion") == expected.get(stop_reason)
        assert not any(
            event.type is StreamEventType.ERROR
            and event.error is not None
            and event.error.code == "empty_turn"
            for event in events
        )
        assert not any(
            m.metadata.get("zeta_event") == "empty_turn_nudge" for m in branch_messages(store)
        )
    finally:
        await loop.close()
        store.close()
