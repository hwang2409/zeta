from __future__ import annotations

import asyncio
import json
import threading
from collections import deque

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta.core import session_tree_budget as ledger
from zeta.core.context_parts.admission import SessionRequestAdmission
from zeta.core.session_tree_budget import (
    BudgetRefusal,
    BudgetUsageError,
    SessionTreeBudget,
)
from zeta.core.session_tree_budget.ledger import (
    BudgetError,
    BudgetLimits,
    BudgetSource,
    BudgetWindowPolicy,
)
from zeta.memory.provider import complete_reconciliation
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.protocol.usage import normalize_usage
from zeta.providers.completion import (
    AttemptSignal,
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
    TransportActivity,
    complete,
)
from zeta.storage_format import advance
from zeta.telemetry import Telemetry

pytestmark = [pytest.mark.asyncio, pytest.mark.platform]

_USAGE = normalize_usage({
    "input_tokens": 7, "input_tokens_details": {"cached_tokens": 2},
    "output_tokens": 3, "output_tokens_details": {"reasoning_tokens": 2},
})


@pytest.fixture
def owner(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=16)
    (tmp_path / "sessions" / "root").mkdir(parents=True)
    return SessionTreeBudget(tmp_path, "root", "a" * 32)


def _end(usage=_USAGE):
    return StreamEvent(
        StreamEventType.MESSAGE_END,
        message=Message(MessageRole.ASSISTANT, [TextContent("ok")]),
        data={} if usage is None else {"usage": usage},
    )


class _Attempt:
    def __init__(self, events, *, waiting=None):
        self.events = deque(events)
        self.waiting = waiting
        self.closed = False

    async def __anext__(self):
        if self.events:
            return AttemptSignal(TransportActivity.MODEL_PROGRESS, self.events.popleft())
        if self.waiting is not None:
            self.waiting.set()
            await await_or_fail(asyncio.Event().wait(), what="cancel or close blocked attempt")
        raise StopAsyncIteration

    async def aclose(self):
        assert not self.closed
        self.closed = True


class _Backend:
    provider = "codex"
    model = "offline"

    def __init__(self, *attempts):
        self.remaining = deque(attempts)
        self.dispatched = 0
        self.opened = []

    def complete(self, messages, tools, *, control):
        self.dispatched += 1
        return complete(self, messages, tools, control=control)

    def create_attempt(self, messages, tools, token):
        attempt = self.remaining.popleft()
        self.opened.append(attempt)
        return attempt


def _admission(owner, backend, session_id="root"):
    admission = SessionRequestAdmission(
        estimate=lambda *_: 1, budget=lambda: 100, begin_attempt=lambda *_: None,
        backend=backend, inference_span=lambda _: Telemetry.disabled().inference_span(
            "offline", provider="codex", stream=True, conversation_id=session_id,
        ),
    )
    admission.tree_budget = owner
    admission.source_session_id = session_id
    return admission


def _control():
    return CompletionControl(None, ResetPolicy.NO_RESET, CompletionRetryBudget(), None)


async def _dispatch(admission, backend, purpose="foreground"):
    request = await admission.admit([], [])
    return await admission.dispatch(
        backend, request.messages, request.tool_schemas, control=_control(),
        purpose=purpose, estimated_tokens=request.estimated_tokens,
    )


async def _consume(run):
    try:
        return [event async for event in run]
    finally:
        await run.aclose()


@pytest.mark.parametrize("limit", ["tokens", "turns"])
async def test_logical_refusal_before_backend_for_compaction_foreground_and_memory(owner, limit):
    await owner.create(BudgetLimits(9, 10 if limit == "tokens" else 100, 1 if limit == "turns" else 9))
    backend = _Backend(_Attempt([_end()]))
    admission = _admission(owner, backend)
    await _consume(admission.complete([], [], control=_control()))
    with pytest.raises(BudgetRefusal, match="session tree usage budget exhausted"):
        await _dispatch(admission, backend)
    with pytest.raises(BudgetRefusal):
        await _consume(admission.complete([], [], control=_control()))
    with pytest.raises(BudgetRefusal):
        await complete_reconciliation(backend, "memory", CompletionRetryBudget(), admission=admission)
    assert backend.dispatched == len(backend.opened) == 1
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.used.provider_turns, state.in_flight) == (1, 10, 1, 0)


async def test_retry_settles_before_new_attempt_and_model_redispatch_charges_new_turn(owner):
    await owner.create(BudgetLimits(2, 100, 10))
    first = _Attempt([StreamEvent(StreamEventType.ERROR, error=ErrorInfo("timeout", "retry"),
                                  data={"usage": _USAGE, "retry_after": 0})])
    second = _Attempt([_end()])
    backend = _Backend(first, second)
    admission = _admission(owner, backend)
    run = await _dispatch(admission, backend)
    try:
        assert (await anext(run)).type is StreamEventType.RETRY
        state = await owner.snapshot()
        assert (state.used.requests, state.used.tokens, state.in_flight) == (1, 10, 0)
        assert first.closed
        assert (await anext(run)).type is StreamEventType.MESSAGE_END
    finally:
        await run.aclose()
    switched = _Backend()
    with pytest.raises(BudgetRefusal):
        await _consume(await _dispatch(admission, switched))
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.used.provider_turns, state.in_flight) == (2, 20, 2, 0)
    assert second.closed and not switched.opened


@pytest.mark.parametrize("usage", [None, {"input_tokens": 5}, {"input_tokens": True, "output_tokens": 2}])
async def test_invalid_terminal_usage_retires_marker(owner, usage):
    await owner.create(BudgetLimits(2, 100, 2))
    backend = _Backend(_Attempt([_end(usage)]))
    with pytest.raises(BudgetUsageError):
        await _consume(await _dispatch(_admission(owner, backend), backend))
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.in_flight) == (1, 0, 0)


@pytest.mark.parametrize("complete_usage", [False, True])
async def test_cancel_while_opening_or_streaming(owner, complete_usage):
    await owner.create(BudgetLimits(3, 100, 3))
    entered = asyncio.Event()
    events = [StreamEvent(StreamEventType.MESSAGE_START, data={"usage": _USAGE})] if complete_usage else []
    attempt = _Attempt(events, waiting=entered)
    backend = _Backend(attempt)
    task = asyncio.create_task(_consume(await _dispatch(_admission(owner, backend), backend)))
    try:
        await await_or_fail(entered.wait(), what="provider opening or waiting in stream")
        assert (await owner.snapshot()).in_flight == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="cancel completion")
    finally:
        task.cancel()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain completion")
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.in_flight) == (1, 10 if complete_usage else 0, 0)
    assert attempt.closed


@pytest.mark.parametrize("phase", ["admit", "settle"])
async def test_cancel_during_off_loop_ledger_publication(owner, monkeypatch, phase):
    await owner.create(BudgetLimits(3, 100, 3))
    backend = _Backend(_Attempt([_end()]))
    run = await _dispatch(_admission(owner, backend), backend)
    loop = asyncio.get_running_loop()
    on_loop = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    real_publish = ledger.atomic_publish_file
    paused = False

    def publish(*args):
        nonlocal paused
        assert threading.get_ident() != on_loop
        if not paused and (phase == "admit" or backend.opened):
            paused = True
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(hang_guard(20))
        real_publish(*args)

    monkeypatch.setattr(ledger, "atomic_publish_file", publish)
    task = asyncio.create_task(_consume(run))
    try:
        await await_or_fail(entered.wait(), what="ledger publication on worker")
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="shielded publication and release")
    finally:
        release.set()
        task.cancel()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain completion")
    assert bool(backend.opened) is (phase == "settle")
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.in_flight) == (1, 10 if phase == "settle" else 0, 0)


async def test_marker_is_per_session_and_in_flight_calls_cross_token_limit(owner):
    await owner.create(BudgetLimits(9, 10, 9))
    start = StreamEvent(StreamEventType.MESSAGE_START)
    backend = _Backend(_Attempt([start, _end()]), _Attempt([start, _end()]))
    root = _admission(owner, backend)
    child = _admission(owner, backend, "root:1")
    one = await _dispatch(root, backend, "notification")
    two = await _dispatch(child, backend, "background")
    duplicate = await _dispatch(root, backend)
    later = await _dispatch(root, backend)
    try:
        assert await anext(one) is start
        assert await anext(two) is start
        assert (await owner.snapshot()).in_flight == 2
        with pytest.raises(BudgetRefusal) as refused:
            await anext(duplicate)
        assert refused.value.reason == "in_flight"
        assert (await anext(one)).type is StreamEventType.MESSAGE_END
        with pytest.raises(BudgetRefusal) as refused:
            await anext(later)
        assert refused.value.reason == "exhausted"
        assert (await anext(two)).type is StreamEventType.MESSAGE_END
    finally:
        for run in (one, two, duplicate, later):
            await run.aclose()
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.in_flight) == (2, 20, 0)


async def test_completed_tool_and_prompt_remain_durable_when_next_request_is_refused(owner, tmp_path):
    from tests.support.branch_reads import branch_messages
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import MessageOrigin, ToolCall, ToolUseContent
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tools.registry import ToolRegistry

    await owner.create(BudgetLimits(1, 100, 3))
    call = ToolCall("durable-call", "test_echo", {})
    end = StreamEvent(
        StreamEventType.MESSAGE_END,
        message=Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), data={"usage": _USAGE},
    )
    backend = _Backend(_Attempt([end]))
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        registry.register("test_echo", lambda *_: "committed result", requires_approval=False)
        loop = AgentLoop(backend, store, registry=registry, session_tree_budget=owner,
                         skip_mcp_mount=True, skill_catalog=SkillCatalog.empty())
        try:
            events = [event async for event in loop.run_turn("durable prompt", origin=MessageOrigin.USER)]
            errors = [event.error for event in events if event.error is not None]
            assert [error.code for error in errors] == ["session_tree_budget_exhausted"]
            assert len(backend.opened) == 1
        finally:
            await loop.close()
    with ConversationStore(tmp_path / "sessions", session_id="root", _read_only=True) as reopened:
        messages = branch_messages(reopened)
        assert any(message.content == [TextContent("durable prompt")] for message in messages)
        result, = [message.tool_result for message in messages if message.tool_result is not None]
        assert result.tool_call_id == call.id and result.content == "committed result"


async def test_notification_turn_uses_root_source_and_owner(owner, tmp_path, monkeypatch):
    from zeta.core.store import ConversationStore
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog

    await owner.create(BudgetLimits(2, 10, 2))
    backend = _Backend(_Attempt([_end()]))
    sources = []
    admit_turn = owner.admit_turn

    async def record_source(source):
        sources.append(source)
        return await admit_turn(source)

    monkeypatch.setattr(owner, "admit_turn", record_source)
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        store.append_task_notification(task_id="finished", command="offline", exit_code=0)
        loop = AgentLoop(backend, store, session_tree_budget=owner,
                         skip_mcp_mount=True, skill_catalog=SkillCatalog.empty())
        try:
            events = await _consume(loop.run_notification_turn())
            assert not any(event.error for event in events)
        finally:
            await loop.close()
    assert [(source.session_id, source.kind) for source in sources] == [("root", "notification")]
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.used.provider_turns) == (1, 10, 1)


async def test_memory_dispatch_charges_the_same_ledger(owner):
    await owner.create(BudgetLimits(2, 10, 2))
    backend = _Backend(_Attempt([_end()]))
    admission = _admission(owner, backend)
    response = await complete_reconciliation(backend, "memory", CompletionRetryBudget(), admission=admission)
    assert response.text == "ok"
    with pytest.raises(BudgetRefusal):
        await _dispatch(admission, backend)
    state = await owner.snapshot()
    assert (state.used.requests, state.used.tokens, state.used.provider_turns, state.in_flight) == (1, 10, 1, 0)


async def _hold(owner, kind, session_id="root"):
    return await (await owner.admit_turn(BudgetSource(session_id, kind))).admit_attempt()


@pytest.mark.parametrize("background", ["memory", "compaction"])
@pytest.mark.parametrize("first", ["background", "foreground"])
async def test_background_and_foreground_attempts_never_block_each_other(owner, background, first):
    await owner.create(BudgetLimits(9, 100, 9))
    order = (background, "foreground") if first == "background" else ("foreground", background)
    leases = [await _hold(owner, order[0])]
    leases.append(await _hold(owner, order[1]))
    assert (await owner.snapshot()).in_flight == 2
    for lease in leases:
        await lease.settle(None)
    assert (await owner.snapshot()).in_flight == 0


@pytest.mark.parametrize(("held", "second"), [
    ("memory", "memory"), ("compaction", "compaction"),
    ("foreground", "foreground"), ("foreground", "notification"), ("notification", "background"),
])
async def test_same_slot_attempt_is_still_refused_in_flight(owner, held, second):
    await owner.create(BudgetLimits(9, 100, 9))
    lease = await _hold(owner, held)
    try:
        with pytest.raises(BudgetRefusal) as refused:
            await _hold(owner, second)
        assert refused.value.reason == "in_flight"
        assert (await owner.snapshot()).in_flight == 1
    finally:
        await lease.settle(None)


class _FixedClock:
    def utc_now(self):
        from datetime import UTC, datetime
        return datetime(2026, 12, 18, 12, tzinfo=UTC)


@pytest.mark.parametrize("window", [False, True], ids=["cumulative", "utc-day"])
@pytest.mark.parametrize(("kind", "loads"), [("memory", True), ("compaction", True), ("notification", False)])
async def test_stored_markers_load_once_per_session_slot(tmp_path, window, kind, loads):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    (tmp_path / "sessions" / "root").mkdir(parents=True)
    writer = SessionTreeBudget(tmp_path, "root", "a" * 32, clock=_FixedClock())
    await writer.create(BudgetLimits(9, 100, 9), window_policy=BudgetWindowPolicy((70, 90)) if window else None)
    await _hold(writer, "foreground")
    sidecar = tmp_path / "sessions" / "root" / "session_tree_budget.json"
    data = json.loads(sidecar.read_text())
    data["in_flight_attempts"].append({**data["in_flight_attempts"][0], "id": "b" * 32, "source_kind": kind})
    used = data["windows"][data["current_window_id"]]["used"] if window else data["used"]
    used["requests"] += 1
    used["provider_turns"] += 1
    sidecar.write_text(json.dumps(data, separators=(",", ":"), sort_keys=window) + "\n")
    reader = SessionTreeBudget(tmp_path, "root", "c" * 32, clock=_FixedClock())
    if loads:
        assert (await reader.snapshot()).in_flight == 2
    else:
        with pytest.raises(BudgetError, match="invalid session tree budget data"):
            await reader.snapshot()
