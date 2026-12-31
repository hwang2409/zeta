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
    BudgetError,
    BudgetLimits,
    BudgetRefusal,
    BudgetSource,
    BudgetUsageError,
    BudgetWindowPolicy,
    SessionTreeBudget,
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
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
    complete,
    is_completion_sentinel,
)
from zeta.providers.stream_attempt import IteratorProviderAttempt, report_attempt_usage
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


class _Attempt(IteratorProviderAttempt):
    def __init__(self, events, *, waiting=None):
        super().__init__(self._decode(events, waiting))
        self.closed = False

    async def _decode(self, events, waiting):
        for event in events:
            report_attempt_usage(event.data.get("usage") or {}, terminal=is_completion_sentinel(event))
            yield event
        if waiting is not None:
            waiting.set()
            await await_or_fail(asyncio.Event().wait(), what="cancel or close blocked attempt")

    async def aclose(self):
        assert not self.closed
        self.closed = True
        await super().aclose()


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


async def test_openai_turn_under_daily_window_budget_charges_input_and_output_tokens(tmp_path):
    import httpx

    from zeta.core.session_tree_budget import BudgetWindowSnapshot
    from zeta.core.store import ConversationStore
    from zeta.models.catalog import OpenAIModelMetadata
    from zeta.protocol.types import MessageOrigin
    from zeta.providers.openai_compat import OpenAICompatBackend
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog

    advance(tmp_path, expected_epoch=0, target_epoch=17)
    (tmp_path / "sessions" / "root").mkdir(parents=True)
    budget = SessionTreeBudget(tmp_path, "root", "a" * 32, clock=_FixedClock())
    await budget.create(BudgetLimits(5, 100, 5), window_policy=BudgetWindowPolicy((70, 90)))
    seen_payloads: list[dict] = []
    body = (
        b'data: {"choices":[{"index":0,"delta":{"content":"budgeted answer"},"finish_reason":"stop"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":5}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request):
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OpenAICompatBackend(
            model="openai:fixture/vendor/model",
            base_url="https://fixture.invalid/v1",
            capabilities=OpenAIModelMetadata(),
            client=client,
        )
        try:
            with ConversationStore(tmp_path / "sessions", session_id="root") as store:
                loop = AgentLoop(
                    backend, store, session_tree_budget=budget,
                    skip_mcp_mount=True, skill_catalog=SkillCatalog.empty(),
                )
                try:
                    events = await _consume(loop.run_turn("hello", origin=MessageOrigin.USER))
                finally:
                    await loop.close()
        finally:
            await backend.aclose()

    assert not any(event.error for event in events)
    assert seen_payloads[0]["stream"] is True
    assert seen_payloads[0]["stream_options"] == {"include_usage": True}
    state = await budget.snapshot()
    assert isinstance(state, BudgetWindowSnapshot)
    assert state.window_id == "2026-12-18"
    assert (state.used.requests, state.used.tokens, state.used.provider_turns, state.in_flight) == (1, 14, 1, 0)


async def test_openai_missing_usage_named_error_under_budget_and_renders_tui_and_serve(tmp_path, monkeypatch):
    import httpx
    from rich.console import Console

    from tests.support.serve_contract import ServeClient
    from tests.support.server_client import tcp_token
    from zeta.core.session_tree_budget import BudgetUsageMissingError
    from zeta.core.store import ConversationStore
    from zeta.models.catalog import OpenAIModelMetadata
    from zeta.protocol.types import MessageOrigin
    from zeta.providers.openai_compat import OpenAICompatBackend
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.server import ZetaServer
    from zeta.skills import SkillCatalog
    from zeta.tui.render import render_event

    no_usage_stream = (
        b'data: {"choices":[{"index":0,"delta":{"content":"no usage reply"},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    expected_message = "endpoint returned no token usage; session budgets need it"

    # Without an active budget, missing usage succeeds unchanged.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=no_usage_stream))
    ) as client:
        backend = OpenAICompatBackend(
            model="openai:fixture/vendor/model",
            base_url="https://fixture.invalid/v1",
            capabilities=OpenAIModelMetadata(stream_usage=False),
            client=client,
        )
        try:
            events = await _consume(backend.complete([Message(MessageRole.USER, [TextContent("hi")])], [], control=_control()))
        finally:
            await backend.aclose()
    assert events[-1].type is StreamEventType.MESSAGE_END and events[-1].data["usage"] == {}

    # Under an active session-tree budget, missing usage raises BudgetUsageMissingError and renders in TUI.
    tui_home = tmp_path / "tui-home"
    advance(tui_home, expected_epoch=0, target_epoch=17)
    (tui_home / "sessions" / "root").mkdir(parents=True)
    budget = SessionTreeBudget(tui_home, "root", "a" * 32, clock=_FixedClock())
    await budget.create(BudgetLimits(5, 100, 5), window_policy=BudgetWindowPolicy((70, 90)))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=no_usage_stream))
    ) as client:
        backend = OpenAICompatBackend(
            model="openai:fixture/vendor/model",
            base_url="https://fixture.invalid/v1",
            capabilities=OpenAIModelMetadata(stream_usage=False),
            client=client,
        )
        try:
            with pytest.raises(BudgetUsageMissingError, match=expected_message):
                await _consume(await _dispatch(_admission(budget, backend), backend))
            with ConversationStore(tui_home / "sessions", session_id="root") as store:
                loop = AgentLoop(
                    backend, store, session_tree_budget=budget,
                    skip_mcp_mount=True, skill_catalog=SkillCatalog.empty(),
                )
                try:
                    loop_events = await _consume(loop.run_turn("hello", origin=MessageOrigin.USER))
                finally:
                    await loop.close()
        finally:
            await backend.aclose()
    error_event, = [event for event in loop_events if event.type is StreamEventType.ERROR]
    assert error_event.error is not None
    assert error_event.error.code == "session_tree_budget_usage_missing"
    assert error_event.error.message == expected_message
    console = Console()
    with console.capture() as capture:
        rendered = render_event(error_event)
        assert rendered is not None
        console.print(rendered)
    assert expected_message in capture.get()
    assert "session_tree_budget_usage_missing" in capture.get()
    state = await budget.snapshot()
    assert state is not None and (state.used.requests, state.used.tokens, state.in_flight) == (2, 0, 0)

    # Serve surface receives the same error code and message.
    serve_home = tmp_path / "serve-home"
    serve_home.mkdir(mode=0o700)
    advance(serve_home, expected_epoch=0, target_epoch=17)
    (serve_home / "settings.toml").write_text('''
[openai.endpoints.fixture]
base_url = "https://fixture.invalid/v1"
auth = "none"

[openai.endpoints.fixture.models."vendor/model"]
stream_usage = false
''')
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(serve_home))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)

    def serve_handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "vendor/model"}]})
        return httpx.Response(200, content=no_usage_stream)

    transport = httpx.MockTransport(serve_handler)
    real_sync, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    server = ZetaServer(home=serve_home, cwd=tmp_path, port=0, provider="openai")
    await server.start()
    try:
        client = ServeClient(*await asyncio.open_connection("127.0.0.1", server.port))
        try:
            await client.request("hello", "hello", {
                "protocol_version": "1.2",
                "features": ["session_tree_budget_v1"],
                "token": tcp_token(serve_home, server.port),
            })
            created = await client.request("new", "new_session", {
                "model": "openai:fixture/vendor/model",
                "provider": "openai",
                "session_tree_budget": {"request_limit": 5, "token_limit": 100, "provider_turn_limit": 5},
            })
            assert "result" in created, created
            sent = await client.request("send", "send", {"text": "hello"})
            assert "result" in sent, sent
            error = await await_or_fail(client.event("error"), what="budget missing usage error event")
            assert error["error"] == {
                "code": "session_tree_budget_usage_missing",
                "message": expected_message,
            }
            await await_or_fail(client.event("agent_end"), what="serve turn end")
        finally:
            await client.close()
    finally:
        await server.close()


@pytest.mark.parametrize("mode", ["cumulative", "utc-day", "resident-finite"])
async def test_exhausted_finite_budget_foreground_refusal_renders_actionable_tui_live_and_replay(
    tmp_path, monkeypatch, mode,
):
    from io import StringIO

    from rich.console import Console
    from rich.text import Text

    from tests.support.submissions import await_submission_pipeline
    from zeta.core.session_tree_budget import (
        RESIDENT_ASSIGNMENT_LIMIT,
        RESIDENT_LIMITS,
        RESIDENT_TOKEN_LIMIT,
        RESIDENT_WINDOW_POLICY,
    )
    from zeta.core.store import ConversationStore
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.storage_format import writer_epoch
    from zeta.tui.app import TUIApp

    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=writer_epoch())
    clock = _FixedClock()
    monkeypatch.setattr(ledger._SystemUtcClock, "utc_now", lambda _: clock.utc_now())
    sid = "1" * 32

    with ConversationStore(home / "sessions", session_id=sid) as store:
        setup = SessionTreeBudget(home, sid, "a" * 32, clock=clock)
        if mode == "cumulative":
            await setup.create(BudgetLimits(5, 10, 5))
        elif mode == "utc-day":
            await setup.create(BudgetLimits(5, 10, 5), window_policy=BudgetWindowPolicy((70, 90)))
        else:
            await setup.create(
                RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
            )

        backend = _Backend()
        loop = AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty(), budget_home=home,
        )
        app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=True))
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        try:
            await loop.activate()
            turn = await setup.admit_turn(BudgetSource(sid, "foreground"))
            attempt = await turn.admit_attempt()
            tokens = RESIDENT_TOKEN_LIMIT if mode == "resident-finite" else 10
            await attempt.settle({"input_tokens": tokens, "output_tokens": 0})
            await turn.retire()

            app._submit_input("blocked foreground turn")
            await await_submission_pipeline(app)
            if app._active_task is not None:
                await await_or_fail(app._active_task, what="refused foreground turn")

            assert backend.dispatched == 0 and not backend.opened
            transcript_text = Text.from_ansi("\n".join(app._transcript.lines(120))).plain
            assert "budget exhausted · session_tree_budget_exhausted" in transcript_text
            assert "provider failure" not in transcript_text
            assert "retry: ctrl+y" not in transcript_text
            assert not app.retry_available()
            assert "/status" in transcript_text
            if mode == "cumulative":
                assert "tokens 10/10" in transcript_text
            else:
                expected = f"tokens {tokens:,}/{tokens:,}"
                assert expected in transcript_text
                assert "2026-12-19T00:00:00Z" in transcript_text
        finally:
            await app.close()

    # Reopen and replay the transcript: same budget-specific refusal renders once and is not retryable.
    with ConversationStore(home / "sessions", session_id=sid) as reopened_store:
        replay_output = StringIO()
        replay_loop = AgentLoop(
            _Backend(), reopened_store, skill_catalog=SkillCatalog.empty(), budget_home=home,
        )
        replay_app = TUIApp(
            replay_loop, provider="codex", model="offline",
            console=Console(file=replay_output, force_terminal=False),
        )
        try:
            await replay_app._rebuild_transcript_async()

            replayed = Text.from_ansi(replay_output.getvalue()).plain
            assert replayed.count("budget exhausted · session_tree_budget_exhausted") == 1
            assert "provider failure" not in replayed
            assert "retry: ctrl+y" not in replayed
            assert not replay_app.retry_available()
            assert "/status" in replayed
        finally:
            await replay_app.close()
