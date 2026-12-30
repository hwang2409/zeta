
"""Tests for mid-turn steering + composer escape hatches."""

from __future__ import annotations

import asyncio
import copy
import errno
import json
import os
import stat
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

import zeta.agent.pending_delivery as pending_delivery_module
import zeta.providers.completion as completion_module
from tests.support.branch_reads import branch_messages, resident_entries
from tests.support.fake_backend import FakeBackend
from tests.support.notification_fixtures import (
    seed_completion,
    seed_completion_once,
)
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.test_accounts_exhaustion import _codex_token
from tests.test_subscription_limit_hold import (
    PROBE_SECONDS,
    RESETS_AT,
    HeldClock,
    _Held,
    _rate_limited,
    _usage_limit_reached,
    first_of,
    seed_notification,
    settle,
)
from zeta.accounts.exhaustion import SubscriptionLimit
from zeta.accounts.session import SessionAccountContext
from zeta.accounts.usage import record_usage_snapshot
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.context import BudgetExceeded, ContextAssembler
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    CompletionBackend,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolSchema,
    ToolUseContent,
    with_message_origin,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop._completion import _error_info
from zeta.skills import SkillCatalog
from zeta.tui.app import FullScreenPromptSession, TUIApp
from zeta.tui.composer import build_key_bindings, parse_submission
from zeta.tui.key_bindings import DEFAULTS, resolve_keybindings
from zeta.tui.layout import queued_lines, queued_panel

# --- fakes ------------------------------------------------------------------


class SteerToolBackend(CompletionBackend):
    """Turn 1: assistant + one tool_use (blocks in-flight). Turn 2: tail text.

    Test hooks:
    * ``turn1_streaming`` — set once the first turn's provider stream opens.
    * ``release_turn1`` — awaited before yielding turn 1's MESSAGE_END. The
      caller sets this after enqueuing steering so the drain runs at the
      boundary between the tool_result and turn 2's provider call.
    * ``release_call1`` — with ``block_call1``, awaited before the second
      call's MESSAGE_END, after that call already read the boundary's steers.
    """

    def __init__(self, tool_call: ToolCall, *, block_call1: bool = False) -> None:
        self.tool_call = tool_call
        self.calls: list[list[Message]] = []
        self.call_started = [asyncio.Event() for _ in range(4)]
        self.turn1_streaming = asyncio.Event()
        self.release_turn1 = asyncio.Event()
        self.release_call1 = asyncio.Event()
        if not block_call1:
            self.release_call1.set()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        index = len(self.calls)
        self.calls.append(list(messages))
        self.call_started[index].set()
        if index == 0:
            self.turn1_streaming.set()
            await _await(self.release_turn1)
            blocks = [TextContent("working"), ToolUseContent(self.tool_call)]
        else:
            if index == 1:
                await _await(self.release_call1)
            blocks = [TextContent(f"reply {index}")]
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[0])
        if len(blocks) > 1:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[1])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
            data={"usage": {"input_tokens": 1, "output_tokens": 1}},
        )


async def _drive(coro: asyncio.Task[Any]) -> None:
    try:
        await asyncio.wait_for(coro, 10)
    except asyncio.CancelledError:
        pass


# --- parse_submission -------------------------------------------------------


def test_parse_submission_bang_routes_to_passthrough() -> None:
    assert parse_submission("!ls -la") == (None, "ls -la")


def test_parse_submission_double_bang_is_repeat_last() -> None:
    assert parse_submission("!!") == (None, "")
    assert parse_submission("!!  rerun") == (None, "rerun")


def test_parse_submission_blank_returns_none() -> None:
    assert parse_submission("") == (None, None)
    assert parse_submission("   \n  ") == (None, None)


def test_open_editor_default_is_ctrl_x_ctrl_e() -> None:
    assert DEFAULTS["open-editor"] == ("c-x", "c-e")


def test_open_editor_binding_can_be_remapped() -> None:
    resolved = resolve_keybindings({"open-editor": "c-e"})
    assert resolved["open-editor"] == ("c-e",)


# --- loop-level steering ----------------------------------------------------


def test_agent_loop_rejects_non_user_steering(tmp_path: Path) -> None:
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()
    )
    with pytest.raises(ValueError, match="user role"):
        loop.steer(Message(MessageRole.ASSISTANT, [TextContent("bad")]))


def test_agent_loop_abort_clears_steering(tmp_path: Path) -> None:
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()
    )
    loop.steer(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("later")]), MessageOrigin.USER
        )
    )
    assert loop.has_pending_steering is True
    loop.abort()
    assert loop.has_pending_steering is False


@pytest.mark.asyncio
async def test_steer_delivers_between_tool_pair_and_next_provider_call(
    tmp_path: Path,
) -> None:
    """Contract: steering never splits a tool_call/tool_result pair.

    Enqueue a steer while turn 1 streams; verify the store's ordering is
    ``user, assistant(tool_use), tool_result, user_steer, assistant`` — the
    steer message lands strictly between the completed tool pair and the
    next assistant response.
    """

    tool_call = ToolCall("call-1", "noop", {})

    async def noop_tool(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: object,
    ) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    backend = SteerToolBackend(tool_call)
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        backend,
        store,
        tools={"noop": noop_tool},
        max_turns=3,
        skill_catalog=SkillCatalog.empty(),
    )

    async def run() -> None:
        async for _event in loop.run_turn("prompt", origin=MessageOrigin.USER):
            pass

    task = asyncio.create_task(run())
    await _await(backend.turn1_streaming)
    loop.steer(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("steer-1")]), MessageOrigin.USER
        )
    )
    backend.release_turn1.set()
    await asyncio.wait_for(task, 10)

    roles = [message.role for message in branch_messages(store)]
    texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]

    # The steering user message lands strictly after the tool_use assistant
    # AND after its tool_result — never between them.
    assert roles == [
        MessageRole.USER,  # initial prompt
        MessageRole.ASSISTANT,  # tool_use turn
        MessageRole.TOOL_RESULT,  # tool_result
        MessageRole.USER,  # steering-injected
        MessageRole.ASSISTANT,  # response to steering
    ]
    assert texts == ["prompt", "steer-1"]
    # The second provider call MUST have seen the steer message in context.
    assert backend.calls[1][-1].role is MessageRole.USER
    assert backend.calls[1][-1].content[0].text == "steer-1"


@pytest.mark.asyncio
async def test_multiple_steers_deliver_in_order_at_one_boundary(
    tmp_path: Path,
) -> None:
    tool_call = ToolCall("call-2", "noop", {})

    async def noop_tool(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: object,
    ) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    backend = SteerToolBackend(tool_call)
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        backend,
        store,
        tools={"noop": noop_tool},
        max_turns=3,
        skill_catalog=SkillCatalog.empty(),
    )

    async def run() -> None:
        async for _event in loop.run_turn("prompt", origin=MessageOrigin.USER):
            pass

    task = asyncio.create_task(run())
    await asyncio.wait_for(backend.turn1_streaming.wait(), 10)
    loop.steer(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("a")]), MessageOrigin.USER
        )
    )
    loop.steer(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("b")]), MessageOrigin.USER
        )
    )
    backend.release_turn1.set()
    await asyncio.wait_for(task, 10)

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["prompt", "a", "b"]


# --- pipeline + TUI integration --------------------------------------------


async def _await(event: asyncio.Event) -> None:
    async with asyncio.timeout(hang_guard()):
        await event.wait()


async def wait_until(check: Callable[[], bool]) -> None:
    async with asyncio.timeout(hang_guard()):
        while not check():
            await asyncio.sleep(0)


# test-contract: seam TUIApp has no public task-draining close method
@pytest.fixture
async def release_app_resources() -> AsyncIterator[Callable[..., None]]:
    owned: list[tuple[TUIApp, tuple[asyncio.Event, ...]]] = []

    def own(app: TUIApp, *release_events: asyncio.Event) -> None:
        owned.append((app, release_events))

    yield own

    for app, release_events in reversed(owned):
        for event in release_events:
            event.set()
        try:
            await app._submissions.close()
        finally:
            await app.loop.close()


async def _await_pipeline_consumer(app: TUIApp) -> None:
    # test-contract: seam pipeline transitions have no public completion future
    consumer = app._submissions._consumer
    if consumer is not None:
        async with asyncio.timeout(10):
            await consumer


def _watch_turn_starts(app: TUIApp) -> asyncio.Queue[asyncio.Task[Any]]:
    started: asyncio.Queue[asyncio.Task[Any]] = asyncio.Queue()
    # test-contract: seam provider task replacement has no public publication event
    original = app._start_turn

    def start_turn(*args, **kwargs):
        task = original(*args, **kwargs)
        started.put_nowait(task)
        return task

    # test-contract: seam provider task replacement has no public publication event
    app._start_turn = start_turn
    return started


class _CapturedTimer:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        assert not self.cancelled
        self.callback()


class _NotificationBackend(CompletionBackend):
    def __init__(
        self,
        *,
        failures: set[int] = frozenset(),
        errors: dict[int, ErrorInfo] | None = None,
        exceptions: dict[int, BaseException] | None = None,
        blocked: set[int] = frozenset(),
        starts: set[int] = frozenset(),
    ) -> None:
        self.failures = failures
        self.errors = errors or {}
        self.exceptions = exceptions or {}
        self.blocked = blocked
        self.starts = starts
        self.calls: list[list[Message]] = []
        self.call_started = [asyncio.Event() for _ in range(5)]
        self.release = [asyncio.Event() for _ in range(5)]

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        index = len(self.calls)
        self.calls.append(list(messages))
        self.call_started[index].set()
        if index in self.blocked:
            await asyncio.wait_for(self.release[index].wait(), 10)
        if error := self.exceptions.get(index):
            raise error
        if index in self.starts:
            yield StreamEvent(StreamEventType.MESSAGE_START)
        if index in self.failures or index in self.errors:
            # an unclassified stream_error escapes the completion owner (it is
            # not provider-retryable), so the notification retry seam sees it.
            yield StreamEvent(
                StreamEventType.ERROR,
                error=self.errors.get(
                    index, ErrorInfo("stream_error", "provider stopped")
                ),
            )
            return
        content = TextContent("done")
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=content)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [content]),
        )


class _RefusalNotificationBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(list(messages))
        content = TextContent("cannot help")
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=content)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [content]),
            data={"stop_reason": "refusal"},
        )


class _BlockingNotificationBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        index = len(self.calls)
        self.calls.append(list(messages))
        if index == 0:
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("stream_error", "provider stopped"),
            )
            return
        self.started.set()
        yield StreamEvent(StreamEventType.MESSAGE_START)
        await await_or_fail(self.release.wait(), what="self.release.wait()")


def _notification_app(tmp_path: Path, backend: CompletionBackend) -> TUIApp:
    store = ConversationStore(tmp_path / "sessions")
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    return TUIApp(
        AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )


def _capture_notification_timers(monkeypatch):
    timers: list[tuple[float, _CapturedTimer]] = []
    captured: asyncio.Queue[_CapturedTimer] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    original_call_later = loop.call_later

    def call_later(delay, callback, *args, context=None):
        # test-contract: seam notification retry has no public timer publication event
        if getattr(
            callback, "__name__", ""
        ) == "_fire" and callback.__module__.endswith("notification_retry"):
            timer = _CapturedTimer(lambda: callback(*args))
            timers.append((delay, timer))
            captured.put_nowait(timer)
            return timer
        return original_call_later(delay, callback, *args, context=context)

    monkeypatch.setattr(loop, "call_later", call_later)
    return timers, captured


def _watch_system_message(app: TUIApp, text: str) -> asyncio.Event:
    published = asyncio.Event()
    # test-contract: seam system notices have no public publication event
    original = app._print_system

    def print_system(message: str) -> None:
        original(message)
        if text in message:
            published.set()

    # test-contract: seam system notices have no public publication event
    app._print_system = print_system
    return published


@pytest.mark.asyncio
async def test_failed_notification_wake_schedules_one_timer_without_busy_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _notification_app(tmp_path, _NotificationBackend())
    timers, captured = _capture_notification_timers(monkeypatch)
    attempts = 0

    def fail() -> None:
        nonlocal attempts
        attempts += 1
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(app.loop, "notification_system_message", fail)
    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()

    assert attempts == 1
    assert [delay for delay, _timer in timers] == [1.0]
    timers[0][1].fire()
    async with asyncio.timeout(10):
        await captured.get()
    assert attempts == 2
    assert [delay for delay, _timer in timers] == [1.0, 2.0]
    assert app.console.file.getvalue().count("retrying automatically") == 1
    await app._submissions.close()
    await app.loop.close()


HELD_REPORT = "notification waits for the account: codex:first reached its subscription limit"


async def _held_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: Callable[[Any], Any] = _usage_limit_reached
) -> tuple[_Held, HeldClock, TUIApp]:
    held = await asyncio.to_thread(_Held, tmp_path)
    held.limit_response = limit
    clock = HeldClock(held, monkeypatch)
    seed_notification(held)
    app = TUIApp(
        held.loop,
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False, width=200),
    )
    return held, clock, app


async def _held_report_first(app: TUIApp, clock: HeldClock) -> None:
    """Wake the app; the notification must report the held account before any hold is entered."""
    reported = _watch_system_message(app, "notification waits for the account")
    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    # test-contract: seam first_of bounds this wait with a 10 s guard
    report = asyncio.ensure_future(reported.wait())
    try:
        first = await first_of(report, clock.entered)
    finally:
        report.cancel()
    assert first == "end", "a held account must end the notification turn, not hold it"


async def _until(done: Callable[[], bool], what: str) -> None:
    async def wait() -> None:
        while not done():
            # test-contract: latency the TUI has no public turn-complete event
            await asyncio.sleep(PROBE_SECONDS)

    await await_or_fail(wait(), timeout=10, what=what)


async def _rendered(app: TUIApp, text: str) -> None:
    await _until(lambda: text in app.console.file.getvalue(), f"render {text!r}")


async def _close_held_app(app: TUIApp, held: _Held) -> None:
    try:
        async with owned_app(app):
            pass
    finally:
        await await_or_fail(held.close(), timeout=10, what="close held loop")


def _delivered(store: ConversationStore) -> int:
    return sum(message.metadata.get("zeta_event") == "agent_notifications" for message in branch_messages(store))


@pytest.mark.asyncio
async def test_held_account_notification_wake_reports_once_without_retry_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, _clock, app = await _held_app(tmp_path, monkeypatch)
    timers, _captured = _capture_notification_timers(monkeypatch)
    try:
        await _held_report_first(app, _clock)
        assert HELD_REPORT in app.console.file.getvalue()
        assert len(held.requests) == 1
        assert timers == [], "a held notification must not start the history retry timer"
        # test-contract: seam notification wake has no public completion future
        app._submissions.wake()
        await settle()
        assert len(held.requests) == 1
        assert app.console.file.getvalue().count("notification waits for the account") == 1
    finally:
        await _close_held_app(app, held)


@pytest.mark.asyncio
async def test_held_account_notification_releases_once_after_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, clock, app = await _held_app(tmp_path, monkeypatch)
    try:
        await _held_report_first(app, clock)
        await settle()
        assert len(held.requests) == 1
        clock.reset()
        await held.request_number(2)
        await _rendered(app, "hello")
        store = held.opened.store
        # the turn acknowledges its delivery after the rendered reply
        await _until(lambda: store.agent_notifications() == [], "notification delivered")
        assert _delivered(store) == 1
        await settle()
        assert len(held.requests) == 2
    finally:
        await _close_held_app(app, held)


@pytest.mark.asyncio
async def test_user_prompt_runs_while_notification_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, clock, app = await _held_app(tmp_path, monkeypatch)
    try:
        await _held_report_first(app, clock)
        app._submit_input("user text while held")
        await held.request_number(2)
        assert b"user text while held" in held.requests[1].content
        await await_or_fail(clock.entered.wait(), timeout=10, what="user turn hold")
        await _rendered(app, "codex:first subscription limit until")
    finally:
        await _close_held_app(app, held)


@pytest.mark.asyncio
async def test_account_switch_releases_gated_notification_in_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, clock, app = await _held_app(tmp_path, monkeypatch)
    try:
        await _held_report_first(app, clock)
        await held.switch_to_second()
        await held.request_number(2)
        await _rendered(app, "hello")
        assert held.tokens()[1] == f"Bearer {_codex_token('second')}"
        store = held.opened.store
        # the turn acknowledges its delivery after the rendered reply
        await _until(lambda: store.agent_notifications() == [], "notification delivered")
        assert _delivered(store) == 1
        await settle()
        assert len(held.requests) == 2
    finally:
        await _close_held_app(app, held)


@pytest.mark.asyncio
async def test_rate_limited_notification_wake_reports_held_without_retry_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, clock, app = await _held_app(tmp_path, monkeypatch, _rate_limited)
    timers, _captured = _capture_notification_timers(monkeypatch)
    try:
        await _held_report_first(app, clock)
        output = app.console.file.getvalue()
        assert "notification waits for the account: codex:first is rate-limited; retry after" in output
        assert len(held.requests) == 1
        assert timers == [], "a rate-limited notification must not start the history retry timer"
        # test-contract: seam notification wake has no public completion future
        app._submissions.wake()
        await settle()
        assert len(held.requests) == 1
        assert app.console.file.getvalue().count("notification waits for the account") == 1
    finally:
        await _close_held_app(app, held)


@pytest.mark.asyncio
async def test_user_prompt_runs_while_rate_limited_notification_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, clock, app = await _held_app(tmp_path, monkeypatch, _rate_limited)
    try:
        await _held_report_first(app, clock)
        app._submit_input("user text while held")
        await held.request_number(2)
        assert b"user text while held" in held.requests[1].content
        await await_or_fail(clock.entered.wait(), timeout=10, what="user turn hold")
        await _rendered(app, "rate-limited until")
    finally:
        await _close_held_app(app, held)


@pytest.mark.asyncio
async def test_tui_restart_on_held_account_releases_after_reset_without_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    clock = HeldClock(held, monkeypatch)
    now = datetime.now(UTC)
    snapshot = SubscriptionLimit(held.first, datetime.fromtimestamp(RESETS_AT, UTC), 10_080).usage_state(now).snapshot
    assert snapshot is not None
    await asyncio.to_thread(record_usage_snapshot, held.context.store, held.first, snapshot, now)
    # a restart loads the persisted pin and its provider rejection; no child or task is recovered
    metadata = copy.copy(held.context.metadata)
    metadata.selected_accounts = {"codex": str(held.first)}
    held.context = SessionAccountContext.load(held.context.home, held.context.manager, metadata)
    held.loop.account_context = held.context
    seed_notification(held)
    app = TUIApp(held.loop, provider="codex", model="offline",
                 console=Console(file=StringIO(), force_terminal=False, width=200))
    try:
        await await_or_fail(app.loop.activate(), timeout=10, what="activate restored session")
        await settle()
        assert held.requests == [], "a restart on a held account must not send the notification"
        clock.reset()
        await held.request_number(1)
        await _rendered(app, "hello")
        store = held.opened.store
        await _until(lambda: store.agent_notifications() == [], "notification delivered")
        assert _delivered(store) == 1
        await settle()
        assert len(held.requests) == 1
    finally:
        await _close_held_app(app, held)


async def _raise_notification_failure(error: BaseException, **_kwargs):
    if False:
        yield StreamEvent(StreamEventType.AGENT_START)
    raise error


def _caused_by(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


class _StreamError(RuntimeError):
    code = "stream_error"


def test_error_info_classifies_permission_error_in_cause_chain() -> None:
    error = _caused_by(RuntimeError("backend failed"), PermissionError("denied"))

    assert _error_info(error).code == "permission_error"


@pytest.mark.parametrize(
    "error",
    [
        _caused_by(TimeoutError("timed out"), PermissionError("denied")),
        _caused_by(
            OSError(errno.EMFILE, "too many open files"), PermissionError("denied")
        ),
        _caused_by(_StreamError("stream failed"), PermissionError("denied")),
    ],
    ids=["timeout", "os-error", "structured-code"],
)
def test_error_info_prefers_explicit_permission_cause(error: BaseException) -> None:
    assert _error_info(error).code == "permission_error"


def test_error_info_ignores_implicit_permission_context_for_active_timeout() -> None:
    try:
        raise PermissionError("unrelated")
    except PermissionError:
        try:
            raise TimeoutError("timed out")
        except TimeoutError as error:
            assert error.__cause__ is None
            assert _error_info(error).code == "timeout"


def test_error_info_explicit_cause_cycle_terminates() -> None:
    first = RuntimeError("first")
    second = RuntimeError("second")
    first.__cause__ = second
    second.__cause__ = first

    assert _error_info(first).code == "harness_error"
    assert _error_info(first, provider_error=True).code == "backend_error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        ErrorInfo("http_error", "bad request", status_code=400),
        ErrorInfo("http_error", "unauthorized", status_code=401),
        ErrorInfo("http_error", "forbidden", status_code=403),
        ErrorInfo("http_error", "not found", status_code=404),
        ErrorInfo("stream_error", "bad stream request", status_code=400),
        ErrorInfo("overloaded_error", "bad overload request", status_code=400),
        ErrorInfo("authentication_error", "authentication failed"),
        ErrorInfo("permission_error", "permission denied"),
        PermissionError("permission denied"),
        OSError(errno.EACCES, "permission denied"),
        _caused_by(
            RuntimeError("backend failed"), PermissionError("permission denied")
        ),
        _caused_by(TimeoutError("timed out"), PermissionError("permission denied")),
        _caused_by(
            OSError(errno.EMFILE, "too many open files"),
            PermissionError("permission denied"),
        ),
        _caused_by(_StreamError("stream failed"), PermissionError("permission denied")),
        ErrorInfo("max_turns", "maximum turns reached"),
        ErrorInfo("unknown_error", "unknown failure"),
        "refusal",
        BudgetExceeded("context exceeds budget"),
    ],
    ids=[
        "400",
        "401",
        "403",
        "404",
        "stream-400",
        "overloaded-400",
        "authentication",
        "permission-info",
        "permission-raw",
        "eacces",
        "permission-cause",
        "permission-timeout-cause",
        "permission-os-error-cause",
        "permission-structured-code-cause",
        "max-turns",
        "unknown",
        "refusal",
        "budget-exceeded",
    ],
)
async def test_permanent_notification_failure_is_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: ErrorInfo | str | BaseException,
) -> None:
    backend: CompletionBackend
    normalize = isinstance(failure, BaseException) and failure.__cause__ is not None
    if failure == "refusal":
        backend = _RefusalNotificationBackend()
    elif isinstance(failure, ErrorInfo):
        backend = _NotificationBackend(errors={0: failure})
    elif normalize:
        backend = _NotificationBackend(exceptions={0: failure})
    else:
        backend = _NotificationBackend()
    app = _notification_app(tmp_path, backend)
    if isinstance(failure, BaseException) and not normalize:
        monkeypatch.setattr(
            app.loop,
            "run_notification_turn",
            lambda **kwargs: _raise_notification_failure(failure, **kwargs),
        )
    timers, _captured = _capture_notification_timers(monkeypatch)
    stopped = _watch_system_message(app, "automatic retry stopped")

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    await _await(stopped)

    assert timers == []
    assert app.console.file.getvalue().count("automatic retry stopped") == 1
    assert not app._submissions._notification_retry.pending
    await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        OSError(errno.EMFILE, "too many open files"),
        ErrorInfo("http_error", "request timeout", status_code=408),
        ErrorInfo("http_error", "conflict", status_code=409),
        ErrorInfo("http_error", "too early", status_code=425),
        ErrorInfo("http_error", "rate limited", status_code=429),
        ErrorInfo("http_error", "unavailable", status_code=503),
        ErrorInfo("http_error", "server error", status_code=599),
        ErrorInfo("stream_error", "provider stream interrupted"),
        ErrorInfo("stream_error", "provider stream interrupted", status_code=503),
        ErrorInfo("overloaded_error", "provider overloaded"),
        ErrorInfo("rate_limit_error", "provider rate limited"),
        ConnectionError("connection reset"),
        TimeoutError("provider timed out"),
    ],
    ids=[
        "emfile",
        "408",
        "409",
        "425",
        "429",
        "503",
        "599",
        "stream-interruption",
        "stream-503",
        "overloaded",
        "rate-limit",
        "connection-error",
        "timeout",
    ],
)
async def test_transient_notification_failure_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: ErrorInfo | BaseException,
) -> None:
    if isinstance(failure, ErrorInfo):
        backend = _NotificationBackend(
            failures=set(range(10)), errors=dict.fromkeys(range(10), failure)
        )
    else:
        backend = _NotificationBackend(exceptions=dict.fromkeys(range(10), failure))
    app = _notification_app(tmp_path, backend)
    monkeypatch.setattr(completion_module, "retry_wait_seconds", lambda *_args: 0.0)
    timers, captured = _capture_notification_timers(monkeypatch)

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()

    assert timers[0][0] == 1.0
    assert app.console.file.getvalue().count("retrying automatically") == 1
    assert app._submissions._notification_retry.pending
    await app.close()


@pytest.mark.asyncio
async def test_new_wake_after_permanent_failure_dispatches_normally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    release_app_resources: Callable[..., None],
) -> None:
    backend = _NotificationBackend(
        errors={0: ErrorInfo("http_error", "unauthorized", status_code=401)},
        blocked={1},
    )
    app = _notification_app(tmp_path, backend)
    release_app_resources(app, backend.release[1])
    timers, _captured = _capture_notification_timers(monkeypatch)
    stopped = _watch_system_message(app, "automatic retry stopped")

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    await _await(stopped)
    seed_completion(app.loop.store,
        "child-2",
        child_session_path="/tmp/child-2",
        description="child",
        status="completed",
        text="done again",
    )
    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    await _await(backend.call_started[1])
    # test-contract: seam notification order proves the second wake saw both entries
    assert [
        entry.data["child_instance_id"]
        for entry in app.loop.store.agent_notifications()
    ] == [
        "child-1",
        "child-2",
    ]
    provider_task = app._submissions.provider_task
    assert provider_task is not None
    backend.release[1].set()
    async with asyncio.timeout(10):
        await provider_task

    assert len(backend.calls) == 2
    assert timers == []
    assert app.console.file.getvalue().count("automatic retry stopped") == 1
    assert [
        entry.data["child_instance_id"]
        for entry in app.loop.store.agent_notifications()
    ] == ["child-2"]
    assert any(
        message.role is MessageRole.ASSISTANT
        and not message.metadata.get("turn_failed")
        for message in branch_messages(app.loop.store)
    )


@pytest.mark.asyncio
async def test_failed_notification_turn_after_persistence_retries_from_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _NotificationBackend(failures={0, 1, 3})
    app = _notification_app(tmp_path, backend)
    timers, captured = _capture_notification_timers(monkeypatch)

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()
    entries = resident_entries(app.loop.store)
    assert [entry.type for entry in entries].count("notification_ack") == 0
    assert sum(
        entry.type == "warning" and entry.data.get("kind") == "wake_start"
        for entry in resident_entries(app.loop.store)
    ) == 1
    assert (
        sum(message.role is MessageRole.SYSTEM for message in branch_messages(app.loop.store))
        == 1
    )
    assert not any(
        message.role is MessageRole.ASSISTANT
        and not message.metadata.get("turn_failed")
        for message in branch_messages(app.loop.store)
    )

    timers[0][1].fire()
    async with asyncio.timeout(10):
        await captured.get()
    # test-contract: seam provider call count proves one dispatch per retry timer
    assert len(backend.calls) == 2
    assert timers[1][0] == 2.0
    assert app.console.file.getvalue().count("provider stopped") == 1
    assert sum(
        entry.type == "warning" and entry.data.get("kind") == "wake_start"
        for entry in resident_entries(app.loop.store)
    ) == 2
    assert (
        sum(message.role is MessageRole.SYSTEM for message in branch_messages(app.loop.store))
        == 1
    )

    timers[1][1].fire()
    await _await(backend.call_started[2])
    provider_task = app._submissions.provider_task
    assert provider_task is not None
    async with asyncio.timeout(10):
        await provider_task
    # test-contract: seam provider call count proves the successful retry dispatched once
    assert len(backend.calls) == 3
    assert sum(
        entry.type == "warning" and entry.data.get("kind") == "wake_start"
        for entry in resident_entries(app.loop.store)
    ) == 3
    assert (
        sum(message.role is MessageRole.SYSTEM for message in branch_messages(app.loop.store))
        == 1
    )
    assert (
        sum(
            message.role is MessageRole.ASSISTANT
            and not message.metadata.get("turn_failed")
            for message in branch_messages(app.loop.store)
        )
        == 1
    )
    assert [entry.type for entry in resident_entries(app.loop.store)].count(
        "notification_ack"
    ) == 1

    seed_completion(app.loop.store,
        "child-2",
        child_session_path="/tmp/child-2",
        description="child",
        status="completed",
        text="done again",
    )
    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()
    assert timers[2][0] == 1.0
    await app._submissions.close()
    await app.loop.close()


@pytest.mark.asyncio
async def test_user_message_during_pending_retry_cancels_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _NotificationBackend(failures={0})
    app = _notification_app(tmp_path, backend)
    timers, captured = _capture_notification_timers(monkeypatch)

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("recover")
    await _await(backend.call_started[1])

    assert timers[0][1].cancelled
    assert any(
        message.role is MessageRole.SYSTEM
        and message.metadata.get("zeta_event") == "agent_notifications"
        for message in backend.calls[1]
    )
    await app._submissions.close()
    await app.loop.close()


@pytest.mark.asyncio
async def test_aborted_notification_turn_is_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    release_app_resources: Callable[..., None],
) -> None:
    backend = _BlockingNotificationBackend()
    app = _notification_app(tmp_path, backend)
    release_app_resources(app, backend.release)
    timers, captured = _capture_notification_timers(monkeypatch)

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()
    timers[0][1].fire()
    await _await(backend.started)
    provider_task = app._submissions.provider_task
    assert provider_task is not None
    app._submissions.abort()
    async with asyncio.timeout(10):
        await asyncio.gather(provider_task, return_exceptions=True)
    await _await_pipeline_consumer(app)

    assert app._submissions.provider_task is None
    assert len(timers) == 1
    assert len(backend.calls) == 2


@pytest.mark.asyncio
async def test_retry_timer_cancelled_on_pipeline_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _notification_app(tmp_path, _NotificationBackend(failures={0}))
    timers, captured = _capture_notification_timers(monkeypatch)

    # test-contract: seam notification wake has no public completion future
    app._submissions.wake()
    async with asyncio.timeout(10):
        await captured.get()
    await app._submissions.close()

    assert timers[0][1].cancelled
    await app.loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("send", ["\r", "\x1b[27;2;13~"], ids=["enter", "shift-enter"])
@pytest.mark.parametrize(
    "running_key", ["\r", "\x1b[27;2;13~"], ids=["queues", "steers"]
)
async def test_enter_queues_and_shift_enter_steers_while_a_turn_runs(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
    send: str,
    running_key: str,
) -> None:
    tool_call = ToolCall("call-3", "noop", {})

    async def noop_tool(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: object,
    ) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    backend = SteerToolBackend(tool_call)
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools={"noop": noop_tool},
            max_turns=3,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    release_app_resources(app, backend.release_turn1)
    steers = running_key != "\r"

    def user_texts() -> list[str]:
        return [
            block.text
            for message in branch_messages(store)
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]

    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
                # The same wiring as TUIApp._make_session.
                on_submit=lambda value, steer: app._submit_input(value, steer=steer),
            ),
            multiline=True,
        )
        run_task = asyncio.create_task(app.run(session))
        try:
            assert app._composer_placeholder() == "type a message..."
            # Idle: Enter and Shift+Enter both start a turn.
            pipe.send_text(f"prompt{send}")
            await _await(backend.turn1_streaming)
            assert app._composer_placeholder() == "enter queues · shift+enter steers"
            # A leading backslash is plain text, not a follow-up marker.
            pipe.send_text(f"\\more{running_key}")
            if steers:
                await wait_until(lambda: app.loop.has_pending_steering)
                assert app.queued_messages == ()
            else:
                await wait_until(lambda: app.queued_messages == ("\\more",))
                rows = queued_lines(queued_panel(None, app.queued_messages), 80)
                panel = "".join(text for _style, text in rows)
                assert "queued · main · 1" in panel
                assert "› \\more" in panel
                assert app.loop.has_pending_steering is False
            backend.release_turn1.set()
            # A steer joins turn 1 at its tool boundary: the second provider call
            # sees it. A queued message starts its own turn (a third call).
            await _await(backend.call_started[1 if steers else 2])
            await wait_until(lambda: user_texts() == ["prompt", "\\more"])
            second_call = [
                block.text
                for message in backend.calls[1]
                for block in message.content
                if isinstance(block, TextContent)
            ]
            assert ("\\more" in second_call) is steers
            await wait_until(lambda: app._submissions.provider_task is None)
            assert len(backend.calls) == (2 if steers else 3)
        finally:
            pipe.send_text("\x04")
            await await_or_fail(run_task, what="app exit")


SHIFT_ENTER = "\x1b[27;2;13~"


def _noop_tool_app(
    tmp_path: Path, backend: CompletionBackend
) -> tuple[TUIApp, ConversationStore, StringIO]:
    async def noop_tool(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: object,
    ) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools={"noop": noop_tool},
            max_turns=3,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=200),
    )
    return app, store, output


def _key_session(app: TUIApp, pipe: Any) -> PromptSession[str]:
    return PromptSession(
        input=pipe,
        output=DummyOutput(),
        key_bindings=build_key_bindings(
            on_history_previous=lambda _buffer: None,
            on_history_next=lambda _buffer: None,
            on_interrupt=app.abort_active,
            on_exit=app.request_exit,
            # The same wiring as TUIApp._make_session.
            on_submit=lambda value, steer: app._submit_input(value, steer=steer),
        ),
        multiline=True,
    )


def _user_texts(store: ConversationStore) -> list[str]:
    return [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]


def _call_texts(call: list[Message]) -> list[str]:
    return [
        block.text
        for message in call
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]


def _main_panel_text(app: TUIApp) -> str:
    panel = queued_panel(app._agent_navigation, app.queued_messages)
    return "".join(text for _style, text in queued_lines(panel, 120))


@pytest.mark.asyncio
async def test_promoted_steer_unread_at_turn_end_starts_the_next_turn(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = SteerToolBackend(ToolCall("call-p1", "noop", {}), block_call1=True)
    app, store, output = _noop_tool_app(tmp_path, backend)
    release_app_resources(app, backend.release_turn1, backend.release_call1)

    with create_pipe_input() as pipe:
        run_task = asyncio.create_task(app.run(_key_session(app, pipe)))
        try:
            pipe.send_text("prompt\r")
            await _await(backend.turn1_streaming)
            pipe.send_text("older queued\r")
            await wait_until(lambda: app.queued_messages == ("older queued",))
            pipe.send_text(f"direct steer{SHIFT_ENTER}")
            await wait_until(lambda: app.loop.has_pending_steering)
            # The tool boundary reads the direct steer; the next call then blocks.
            backend.release_turn1.set()
            await _await(backend.call_started[1])
            assert "direct steer" in _call_texts(backend.calls[1])
            assert app.loop.has_pending_steering is False
            # The older message is promoted after that boundary, so it is unread
            # when the turn ends and must start the next turn.
            pipe.send_text("/steer\r")
            await wait_until(
                lambda: app.queued_messages == ()
                or "unknown command /steer" in output.getvalue()
            )
            assert app.queued_messages == ()
            assert app.loop.has_pending_steering
            backend.release_call1.set()
            await _await(backend.call_started[2])
            await wait_until(lambda: app._submissions.provider_task is None)
            assert _user_texts(store) == ["prompt", "direct steer", "older queued"]
            assert len(backend.calls) == 3
            assert _call_texts(backend.calls[2])[-1] == "older queued"
            assert output.getvalue().count("direct steer") == 1
            assert output.getvalue().count("older queued") == 1
        finally:
            pipe.send_text("\x04")
            await await_or_fail(run_task, what="app exit")


@pytest.mark.asyncio
async def test_steer_and_empty_shift_enter_promote_the_oldest_queued_message(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = SteerToolBackend(ToolCall("call-p2", "noop", {}))
    app, store, output = _noop_tool_app(tmp_path, backend)
    release_app_resources(app, backend.release_turn1)

    with create_pipe_input() as pipe:
        run_task = asyncio.create_task(app.run(_key_session(app, pipe)))
        try:
            pipe.send_text("prompt\r")
            await _await(backend.turn1_streaming)
            pipe.send_text("first\rsecond\r")
            await wait_until(lambda: app.queued_messages == ("first", "second"))
            assert "queued · main · 2 · /steer or shift+enter to steer" in (
                _main_panel_text(app)
            )

            pipe.send_text("/steer\r")
            await wait_until(lambda: app.queued_messages == ("second",))
            assert "› first" not in _main_panel_text(app)
            assert "› second" in _main_panel_text(app)
            # An empty composer: Shift+Enter promotes the next one.
            pipe.send_text(SHIFT_ENTER)
            await wait_until(lambda: app.queued_messages == ())
            assert _main_panel_text(app) == ""
            # With nothing queued, Shift+Enter does nothing and /steer says so.
            pipe.send_text(SHIFT_ENTER)
            pipe.send_text("/steer\r")
            await wait_until(
                lambda: "nothing queued; type a message and press shift+enter"
                in output.getvalue()
            )
            assert app.queued_messages == ()

            backend.release_turn1.set()
            await _await(backend.call_started[1])
            await wait_until(lambda: app._submissions.provider_task is None)
            # Both join turn 1 at its tool boundary, oldest first, once each.
            assert _call_texts(backend.calls[1])[-2:] == ["first", "second"]
            assert len(backend.calls) == 2
            assert _user_texts(store) == ["prompt", "first", "second"]
            assert output.getvalue().count("first") == 1
            assert output.getvalue().count("second") == 1

            pipe.send_text("/steer\r")
            await wait_until(
                lambda: "nothing to steer: no turn is running" in output.getvalue()
            )
            pipe.send_text(SHIFT_ENTER)

            child_store = ConversationStore(store.session_dir / "agents", session_id="1")
            child_store.agent_lifecycle_path.write_text(
                json.dumps(
                    {
                        "description": "Worker",
                        "agent_type": "worker",
                        "state": "running",
                        "handle": "root:worker",
                    }
                )
            )
            try:
                navigation = app._agent_navigation
                navigation.refresh(force=True)
                await wait_until(
                    lambda: any(
                        entry.path == child_store.session_dir
                        for entry in navigation.entries
                    )
                )
                navigation.selected_index = next(
                    index
                    for index, entry in enumerate(navigation.entries)
                    if entry.path == child_store.session_dir
                )
                navigation.open_selected()
                await wait_until(lambda: navigation.child_view_active)
                pipe.send_text("/steer\r")
                await wait_until(
                    lambda: "/steer applies to the main session; press esc to return"
                    in Text.from_ansi(app._viewed_transcript().render(120)).plain
                )
                navigation.back_to_parent()
                await navigation.wait_for_publication()
            finally:
                child_store.close()
            assert len(backend.calls) == 2
        finally:
            pipe.send_text("\x04")
            await await_or_fail(run_task, what="app exit")


@pytest.mark.asyncio
@pytest.mark.parametrize("promote_first", [True, False], ids=["promote-first", "done-first"])
async def test_promote_racing_provider_done_delivers_once(
    tmp_path: Path,
    promote_first: bool,
) -> None:
    backend = TextOnlyBackend()
    app, store, output = _noop_tool_app(tmp_path, backend)
    promotions: list[asyncio.Future[Any]] = []

    def promote(_task: asyncio.Task[Any]) -> None:
        promotions.append(app._submissions.promote())

    # test-contract: seam provider task replacement has no public publication event
    start_turn = app._start_turn

    def start_first_turn(*args: Any, **kwargs: Any) -> asyncio.Task[Any]:
        task = start_turn(*args, **kwargs)
        if promote_first and not promotions and len(backend.calls) == 0:
            # Runs before the pipeline's own done callback queues _ProviderDone.
            task.add_done_callback(promote)
        return task

    # test-contract: seam provider task replacement has no public publication event
    app._start_turn = start_first_turn

    async with owned_app(app) as owner:
        owner.release_with(backend.release_turn1.set)
        owner.release_with(backend.release_turn2.set)
        # test-contract: seam composer submission has no public acknowledgement method
        await app._handle_prompt_value("prompt")
        await _await(backend.turn1_streaming)
        # test-contract: seam composer submission has no public acknowledgement method
        await app._handle_prompt_value("queued one")
        assert app.queued_messages == ("queued one",)
        first_turn = app._submissions.provider_task
        assert first_turn is not None
        if not promote_first:
            # Runs after the pipeline's own done callback queued _ProviderDone.
            first_turn.add_done_callback(promote)
        backend.release_turn1.set()
        await _await(backend.call_started[1])
        assert len(promotions) == 1
        result = await await_or_fail(promotions[0], what="promotion result")
        assert result == ("steered" if promote_first else "no_turn")
        second_turn = app._submissions.provider_task
        assert second_turn is not None
        await await_or_fail(second_turn, what="second turn")

        assert len(backend.calls) == 2
        assert _call_texts(backend.calls[1])[-1] == "queued one"
        assert _user_texts(store) == ["prompt", "queued one"]
        assert output.getvalue().count("queued one") == 1


@pytest.mark.asyncio
async def test_abort_drops_pending_steering(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    tool_call = ToolCall("call-5", "noop", {})

    async def noop_tool(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: object,
    ) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    backend = SteerToolBackend(tool_call)
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools={"noop": noop_tool},
            max_turns=3,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    release_app_resources(app, backend.release_turn1)

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("ghost", steer=True)
    assert app.loop.has_pending_steering
    app.abort_active()
    await _await_pipeline_consumer(app)
    assert app.loop.has_pending_steering is False


class TextOnlyBackend(CompletionBackend):
    """Streams one text-only assistant turn per call — no tool_use, so the
    loop exits without a follow-up drain point. Turn 1 blocks on
    ``release_turn1`` so callers can enqueue a steer AFTER the drain point
    but BEFORE MESSAGE_END fires.
    """

    def __init__(self, *, block_turn2: bool = False) -> None:
        self.calls: list[list[Message]] = []
        self.call_started = [asyncio.Event() for _ in range(4)]
        self.turn1_streaming = asyncio.Event()
        self.release_turn1 = asyncio.Event()
        self.turn2_streaming = asyncio.Event()
        self.release_turn2 = asyncio.Event()
        if not block_turn2:
            self.release_turn2.set()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        index = len(self.calls)
        self.calls.append(list(messages))
        self.call_started[index].set()
        text = TextContent(f"reply-{index}")
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=text)
        if index == 0:
            self.turn1_streaming.set()
            await asyncio.wait_for(self.release_turn1.wait(), 10)
        elif index == 1:
            self.turn2_streaming.set()
            await asyncio.wait_for(self.release_turn2.wait(), 10)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [text]),
            data={"usage": {"input_tokens": 1, "output_tokens": 1}},
        )


@pytest.mark.asyncio
async def test_toolless_turn_delivers_late_steer_as_next_turn(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = TextOnlyBackend()
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    release_app_resources(app, backend.release_turn1, backend.release_turn2)

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("late", steer=True)
    assert app.loop.has_pending_steering
    backend.release_turn1.set()
    await _await(backend.call_started[1])
    late_task = app._submissions.provider_task
    assert late_task is not None
    async with asyncio.timeout(10):
        await late_task

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["prompt", "late"]
    assert "steer arrived after the turn ended" not in output.getvalue()
    assert output.getvalue().count("late") == 1


@pytest.mark.asyncio
async def test_queued_message_dispatches_after_stale_notification_wake(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = TextOnlyBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    release_app_resources(app, backend.release_turn1, backend.release_turn2)

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("queued", steer=True)
    assert app.loop.has_pending_steering
    app._submissions.wake()
    backend.release_turn1.set()
    await _await(backend.call_started[1])
    queued_task = app._submissions.provider_task
    assert queued_task is not None
    async with asyncio.timeout(10):
        await queued_task

    assert len(backend.calls) == 2
    assert any(
        message.role is MessageRole.USER
        and any(
            isinstance(block, TextContent) and block.text == "queued"
            for block in message.content
        )
        for message in backend.calls[1]
    )


@pytest.mark.asyncio
async def test_steer_submitted_as_provider_finishes_is_delivered_once(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = TextOnlyBackend()
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    release_app_resources(app, backend.release_turn1, backend.release_turn2)

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    backend.release_turn1.set()
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("racing", steer=True)
    await _await(backend.call_started[1])
    racing_task = app._submissions.provider_task
    assert racing_task is not None
    async with asyncio.timeout(10):
        await racing_task

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["prompt", "racing"]
    assert output.getvalue().count("racing") == 1


@pytest.mark.asyncio
async def test_toolless_turn_delivers_two_late_steers_in_order(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = TextOnlyBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    release_app_resources(app, backend.release_turn1, backend.release_turn2)

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("late one", steer=True)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("late two", steer=True)
    assert app.loop.has_pending_steering
    backend.release_turn1.set()
    await _await(backend.call_started[2])
    late_task = app._submissions.provider_task
    assert late_task is not None
    async with asyncio.timeout(10):
        await late_task

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["prompt", "late one", "late two"]


@pytest.mark.asyncio
async def test_undo_during_late_steer_auto_turn_restores_steer(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    backend = TextOnlyBackend(block_turn2=True)
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            max_turns=3,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    release_app_resources(app, backend.release_turn1, backend.release_turn2)
    session = app._make_session()
    app._active_session = session

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("late", steer=True)
    assert app.loop.has_pending_steering
    backend.release_turn1.set()
    await _await(backend.turn2_streaming)

    app.undo_sent_turn()
    await _await_pipeline_consumer(app)

    assert session.app.current_buffer.text == "late"


# --- cache-prefix stability -------------------------------------------------


@pytest.mark.asyncio
async def test_steering_preserves_cache_prefix_of_running_turn(
    tmp_path: Path,
) -> None:
    """ZETA-39 governance: steer messages APPEND to the tail; the previous
    turn's request bytes remain a prefix of the next turn's request, so
    ``cache_read_input_tokens`` reflects that full prefix reuse."""

    tool_call = ToolCall("call-6", "noop", {})

    async def noop_tool(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: object,
    ) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    backend = SteerToolBackend(tool_call)
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        backend,
        store,
        tools={"noop": noop_tool},
        max_turns=3,
        skill_catalog=SkillCatalog.empty(),
    )

    async def run() -> None:
        async for _event in loop.run_turn("prompt", origin=MessageOrigin.USER):
            pass

    task = asyncio.create_task(run())
    await _await(backend.turn1_streaming)
    loop.steer(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("steer")]), MessageOrigin.USER
        )
    )
    backend.release_turn1.set()
    await asyncio.wait_for(task, 10)

    # Every message in the first provider call is also in the second, in
    # the same order at the head: the cached prefix (system prompt + tool
    # schemas + prior turns) is byte-stable, and steering messages append to
    # the tail. This is the ZETA-39 governance for prompt caching.
    first_messages = [message.to_dict() for message in backend.calls[0]]
    second_messages = [message.to_dict() for message in backend.calls[1]]
    assert second_messages[: len(first_messages)] == first_messages
    # The tail added between calls is the assistant tool-use turn, the
    # tool_result, and the steer user message — nothing else.
    tail = second_messages[len(first_messages) :]
    tail_roles = [entry["role"] for entry in tail]
    assert tail_roles == ["assistant", "tool_result", "user"]
    steer_user = tail[-1]
    assert steer_user["content"][0]["text"] == "steer"


# --- external editor --------------------------------------------------------


@pytest.mark.asyncio
async def test_open_editor_binding_wires_to_buffer_open_in_editor() -> None:
    captured: list[str] = []
    fired = asyncio.Event()

    def fake_open(self: Buffer) -> Any:
        captured.append(self.text)
        fired.set()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        future.set_result(None)
        return future

    original = Buffer.open_in_editor
    Buffer.open_in_editor = fake_open  # type: ignore[method-assign]
    try:
        with create_pipe_input() as pipe:
            session = FullScreenPromptSession(
                input=pipe,
                output=DummyOutput(),
                key_bindings=build_key_bindings(
                    on_history_previous=lambda _buffer: None,
                    on_history_next=lambda _buffer: None,
                    on_interrupt=lambda: None,
                    on_exit=lambda: None,
                    on_submit=lambda _value, _steer: None,
                ),
                multiline=True,
            )
            ready = asyncio.Event()
            task = asyncio.create_task(session.prompt_async(" > ", pre_run=ready.set))
            await _await(ready)
            pipe.send_text("draft\x18\x05")  # ...draft, Ctrl+X, Ctrl+E
            await _await(fired)
            session.app.exit()
            await asyncio.wait_for(task, 10)
    finally:
        Buffer.open_in_editor = original  # type: ignore[method-assign]

    assert captured == ["draft"]


def test_open_in_editor_round_trip_replaces_buffer_text(tmp_path: Path) -> None:
    """End-to-end: a scripted $EDITOR overwrites the temp file; the buffer
    picks up the new content on return."""

    editor_script = tmp_path / "editor.sh"
    editor_script.write_text("#!/bin/sh\nprintf 'edited via script' > \"$1\"\n")
    editor_script.chmod(editor_script.stat().st_mode | stat.S_IXUSR)

    buffer = Buffer()
    buffer.text = "before"
    old_editor = os.environ.get("EDITOR")
    old_visual = os.environ.get("VISUAL")
    os.environ["EDITOR"] = str(editor_script)
    os.environ.pop("VISUAL", None)
    try:
        filename, cleanup = buffer._editor_simple_tempfile()
        try:
            ok = buffer._open_file_in_editor(filename)
            assert ok is True
            replaced = Path(filename).read_text()
            assert replaced == "edited via script"
        finally:
            cleanup()
    finally:
        if old_editor is None:
            os.environ.pop("EDITOR", None)
        else:
            os.environ["EDITOR"] = old_editor
        if old_visual is not None:
            os.environ["VISUAL"] = old_visual


# --- `!cmd` passthrough -----------------------------------------------------


@pytest.mark.asyncio
async def test_passthrough_runs_shell_without_provider_call(tmp_path: Path) -> None:
    backend = FakeBackend([])
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("!printf hi")

    assert backend.calls == []
    receipts = list(app._macro_receipts)
    assert receipts, "passthrough must record a receipt"
    assert receipts[0].startswith("ran !printf hi")
    assert receipts[0].endswith("exit 0")
    await app.loop.close()


@pytest.mark.asyncio
async def test_passthrough_ctrl_c_aborts_process_group(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), max_turns=1, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    started = asyncio.Event()
    original_handle = app._handle_tool_event

    def handle(event: Any) -> Any:
        result = original_handle(event)
        if event.type is StreamEventType.TOOL_EXECUTION_START:
            started.set()
        return result

    app._handle_tool_event = handle  # type: ignore[method-assign]
    try:
        app._submit_input("!sleep 30")
        task = app._active_task
        assert task is not None
        await asyncio.wait_for(started.wait(), timeout=10)
        app.abort_active()
        await asyncio.wait_for(asyncio.shield(task), timeout=10)
        assert app._loop_state == "idle"
        assert list(app._macro_receipts) == ["ran !sleep 30, canceled"]
    finally:
        await app.loop.close()


@pytest.mark.asyncio
async def test_passthrough_end_repaints_terminal_card(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), max_turns=1, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    with create_pipe_input() as pipe:
        app._active_session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            multiline=True,
        )
        rendered_on_invalidate: list[str] = []
        original_invalidate = app._invalidate_prompt

        def invalidate() -> None:
            original_invalidate()
            rendered_on_invalidate.append(app._transcript.render(120))

        app._invalidate_prompt = invalidate  # type: ignore[method-assign]
        try:
            app._submit_input("!printf done")
            task = app._active_task
            assert task is not None
            await asyncio.wait_for(asyncio.shield(task), timeout=10)
            assert any("exit 0" in rendered for rendered in rendered_on_invalidate)
            assert rendered_on_invalidate[-1].find("exit 0") >= 0
            assert "running" not in rendered_on_invalidate[-1]
        finally:
            await app.loop.close()


@pytest.mark.asyncio
async def test_passthrough_repeat_uses_last_command(tmp_path: Path) -> None:
    backend = FakeBackend([])
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("!true")
    app._macro_receipts.clear()

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("!!")

    assert list(app._macro_receipts) == ["ran !true, exit 0"]
    await app.loop.close()


@pytest.mark.asyncio
async def test_passthrough_repeat_without_history_notes_error(tmp_path: Path) -> None:
    backend = FakeBackend([])
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("!!")
    assert "no previous !" in output.getvalue()
    assert backend.calls == []
    await app.loop.close()


@pytest.mark.asyncio
async def test_passthrough_respects_approval_policy(tmp_path: Path) -> None:
    backend = FakeBackend([])
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default=ApprovalDecision.DENY, store=store)
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            approval_policy=policy,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )

    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("!echo blocked")
    receipts = list(app._macro_receipts)
    assert receipts, "denied passthrough still emits a receipt"
    assert "denied" in receipts[0]
    assert backend.calls == []
    await app.loop.close()


@pytest.mark.asyncio
async def test_8k_steering_alone_over_budget_keeps_main_requeue(
    tmp_path: Path,
    release_app_resources: Callable[..., None],
) -> None:
    tool_call = ToolCall("oversize-tool", "noop", {})

    async def noop_tool(arguments, abort_signal, publisher) -> str:
        del arguments, abort_signal, publisher
        return "ok"

    backend = SteerToolBackend(tool_call)
    store = ConversationStore(tmp_path / "sessions")
    assembler = ContextAssembler(store, token_budget=8_192, retained_tail=1)
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools={"noop": noop_tool},
            max_turns=3,
            context_assembler=assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False, width=300),
    )
    release_app_resources(app, backend.release_turn1)
    oversized = "oversized-steering-" * 10_000
    turns = _watch_turn_starts(app)
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value("prompt")
    await _await(backend.turn1_streaming)
    async with asyncio.timeout(10):
        provider_task = await turns.get()
    assert app.loop.step_delivery is not None
    # test-contract: seam composer submission has no public acknowledgement method
    await app._handle_prompt_value(oversized, steer=True)
    assert app.loop.has_pending_steering
    captured = store.pending_client_steering()
    assert captured
    steering_tokens = assembler.estimate_messages(captured)
    await app.loop.step_delivery.produce(
        pending_delivery_module.PromptInput(
            "agent-send-waits", MessageOrigin.AGENT_SEND, None
        )
    )
    backend.release_turn1.set()
    async with asyncio.timeout(10):
        await provider_task
        requeue_task = await turns.get()
        await requeue_task
    await _await_pipeline_consumer(app)

    expected = (
        "your message was not sent: it is larger than this model's context window "
        f"({steering_tokens} "
        f"of {assembler.estimator_token_budget} tokens). shorten it and resend it, "
        "or switch to a larger model."
    )
    assert all(
        not any(
            isinstance(block, TextContent) and block.text == oversized
            for message in call
            for block in message.content
        )
        for call in backend.calls
    )
    assert app.loop.step_delivery.prompt_priority is not None
    assert app.loop.step_delivery.active_prompt_id is None
    assert expected in app.console.file.getvalue()
    assert any(
        message.role is MessageRole.USER
        and any(
            isinstance(block, TextContent) and block.text == oversized
            for block in message.content
        )
        for message in branch_messages(store)
    )
    if app._active_task is not None:
        await _drive(app._active_task)


@pytest.mark.asyncio
async def test_notification_agent_send_and_steering_share_one_ordered_snapshot(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion_once(store,
        "root:1:1",
        child_session_path="/child/one/conversation.jsonl",
        description="first",
        status="completed",
        text="first done",
    )
    prompt = await asyncio.to_thread(
        store.pending_prompt_queue.append,
        "agent send",
        origin=MessageOrigin.AGENT_SEND,
    )
    steering = with_message_origin(
        Message(MessageRole.USER, [TextContent("steer")]), MessageOrigin.USER
    )
    store.queue_client_steering(steering)
    assembler = ContextAssembler(store, token_budget=8_192)
    flow = pending_delivery_module.StepDeliveryFlow(store, context_assembler=assembler)

    prepared = await flow.prepare_request(
        "after_tools", await assembler.assemble()
    )
    retry = await flow.prepare_request(
        "retry", prepared.messages
    )
    assert retry.notification_ids == prepared.notification_ids
    assert retry.prompt_id == prepared.prompt_id
    assert [message.role for message in retry.messages[-3:]] == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.USER,
    ]
    assert retry.messages[-1].content[0].text == "steer"
    assert (
        assembler.estimate_messages(retry.messages) <= assembler.estimator_token_budget
    )

    seed_completion_once(store,
        "root:2:1",
        child_session_path="/child/two/conversation.jsonl",
        description="second",
        status="completed",
        text="second done",
    )
    publications = await flow.acknowledge_active()

    assert prepared.prompt_id == prompt.id
    assert len(prepared.notification_ids) == 1
    assert publications.delivered_prompt is not None
    assert publications.delivered_prompt.id == prompt.id
    assert tuple(entry.id for entry in publications.notifications) == (
        prepared.notification_ids
    )
    remaining = store.agent_notifications()
    assert len(remaining) == 1
    assert remaining[0].data["description"] == "second"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["pre-ack", "after-start", "history-retry", "mixed-input"])
async def test_tui_inbox_failed_wake_does_not_spin_and_renders_new_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    import zeta.project_inbox as project_inbox_module
    from zeta.project_inbox import ProjectInbox
    from zeta.project_registry import ProjectRegistry
    from zeta.tools import ToolRegistry

    # test-contract: seam expire wake claims without waiting for the filesystem TTL.
    monkeypatch.setattr(project_inbox_module, "_WAKE_CLAIM_SECONDS", 0)
    registry = ProjectRegistry(tmp_path / "projects")
    store = ConversationStore(tmp_path / "sessions")
    old, new = "1" * 32, "2" * 32
    history_retry = failure == "history-retry"
    mixed_input = failure == "mixed-input"
    backend = _NotificationBackend(
        errors={0: ErrorInfo("http_error", "unauthorized", status_code=401)}
        if failure in {"pre-ack", "after-start"} else None,
        starts={0} if failure == "after-start" else frozenset(),
    )
    timers, captured = _capture_notification_timers(monkeypatch)
    try:
        project = await asyncio.to_thread(registry.create_project, "demo", "tui", tmp_path)
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "sessions")
        tools = ToolRegistry(
            tmp_path, skill_catalog=SkillCatalog.empty(), project_registry=registry,
            project_id=project.project_id, inbox_enabled=True,
        )
        loop = AgentLoop(backend, store, registry=tools, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), width=200))

        async def publish(message_id: str) -> None:
            await asyncio.to_thread(
                inbox.send_user, from_project=project.project_id, from_session=store.session_id,
                to_project=project.project_id, to_session=store.session_id, kind="info",
                title="Update", body="hello", message_id=message_id,
            )
            loop.notify_project_inbox_publication()

        try:
            await loop.activate()
            prepare = loop.prepare_session_tree_budget
            preparations = 0

            async def prepare_turn() -> None:
                nonlocal preparations
                preparations += 1
                if preparations == 1:
                    if history_retry:
                        raise OSError(errno.EMFILE, "synthetic pre-provider failure")
                    if mixed_input:
                        assert task.id in store.delivery_fold.active_notifications
                        raise PermissionError(errno.EACCES, "synthetic pre-provider failure")
                await prepare()

            # test-contract: seam fail during real turn preparation, before provider dispatch.
            monkeypatch.setattr(loop, "prepare_session_tree_budget", prepare_turn)
            if mixed_input:
                task = store.append_task_notification(
                    task_id="mixed-task", command="synthetic", exit_code=1,
                )
            await publish(old)
            if history_retry:
                timer = await await_or_fail(captured.get(), what="TUI history retry timer")
                assert not backend.calls
            else:
                await _rendered(app, "automatic retry stopped")
                assert len(backend.calls) == (0 if mixed_input else 1)
                assert timers == []
            assert store.delivery_fold.completed_inbox_message_ids == set()
            if failure == "after-start":
                assert not any(
                    entry.data.get("message_ids") == [old]
                    for entry in store.delivery_fold.active_notifications.values()
                ), "MESSAGE_START did not acknowledge the first inbox row"
            # test-contract: seam force a rescan with an expired wake claim, without sleeping for the TTL.
            loop._inbox_scanner.rescan_pending = True
            await loop._poll_project_inbox_once()
            await settle()
            assert preparations == 1, "unchanged inbox retried after a failed TUI wake"
            assert loop.notification_system_message() is None
            if failure == "after-start":
                assert any(
                    entry.data.get("message_ids") == [old]
                    for entry in store.delivery_fold.active_notifications.values()
                ), "expired claim did not republish the same inbox ID"

            if history_retry:
                timer.fire()
                # test-contract: seam no public completion event for a notification retry.
                await _until(lambda: not app._submissions._notification_retry.pending, "history retry settled")
                assert len(backend.calls) == 1, "TUI history retry did not dispatch unchanged inbox work"
                assert store.delivery_fold.completed_inbox_message_ids == {old}
                assert len(timers) == 1

            await publish(new)
            await _rendered(app, "done")
            await _until(
                lambda: store.delivery_fold.completed_inbox_message_ids == {old, new},
                "new TUI inbox batch completes",
            )
            if mixed_input:
                assert len(backend.calls) == 1
                assert task.id not in store.delivery_fold.active_notifications
        finally:
            await app.close()
            await loop.close()
    finally:
        store.close()
        registry._storage_lease.close()
