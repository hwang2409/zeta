from __future__ import annotations

import asyncio
import gc
import json
import sys
from collections.abc import AsyncIterator, Awaitable, Sequence
from contextvars import copy_context
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from tests.support.completion import ManualDeadlineClock
from tests.support.owned import await_or_fail
from zeta.accounts import AccountCredentialLockTimeoutError, AccountId
from zeta.accounts.exhaustion import SubscriptionLimit
from zeta.core.abort import AbortSignal
from zeta.core.session_tree_budget import AttemptLease, TurnLease
from zeta.models.catalog import OpenAIModelMetadata
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    StreamEvent,
    StreamEventType,
    ToolSchema,
)
from zeta.providers.anthropic import AnthropicLoginRequiredError, _decode_response
from zeta.providers.codex import _decode_response as _decode_codex_response
from zeta.providers.completion import (
    AttemptSignal,
    CompletionClock,
    CompletionControl,
    CompletionRetryBudget,
    CompletionRun,
    IteratorProviderAttempt,
    ProviderAttempt,
    ResetPolicy,
    TaskDeadlineExceeded,
    TransportActivity,
    report_attempt_usage,
    report_provider_record,
    report_transport_activity,
)
from zeta.providers.ollama import OllamaBackend
from zeta.providers.openai_compat import OpenAICompatBackend
from zeta.tui.render import render_event


async def _within[T](awaitable: Awaitable[T]) -> T:
    return await asyncio.wait_for(awaitable, 10)


async def _collect(completion: Any) -> list[StreamEvent]:
    return [event async for event in completion]


class _SequenceAttempt(ProviderAttempt):
    def __init__(self, *items: AttemptSignal | BaseException) -> None:
        self.items = list(items)
        self.closed = 0

    def __aiter__(self) -> _SequenceAttempt:
        return self

    async def __anext__(self) -> AttemptSignal:
        if not self.items:
            raise StopAsyncIteration
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self) -> None:
        self.closed += 1


class _AttemptBackend:
    provider = "test"

    def __init__(
        self,
        attempts: Sequence[ProviderAttempt],
        clock: CompletionClock,
        wait: Any = None,
    ) -> None:
        self.attempts = list(attempts)
        self.created = 0
        self.clock = clock
        self.client_close_started = False
        self.wait = wait or _no_wait

    def create_attempt(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        token: str | None = None,
    ) -> ProviderAttempt:
        del messages, tool_schemas, token
        attempt = self.attempts[self.created]
        self.created += 1
        return attempt

    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        return CompletionRun(
            self,
            messages,
            tool_schemas,
            control=control,
            clock=self.clock,
            wait=self.wait,
        )


async def _no_wait(_delay: float) -> None:
    return None


class _RetryableError(RuntimeError):
    retryable = True
    retry_after = 0.0




class _DeadlineBlockedStep:
    def __init__(self, clock: ManualDeadlineClock, deadline: float) -> None:
        self.clock = clock
        self.deadline = deadline
        self.started = asyncio.Event()
        self.deadline_observed = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def __call__(self, _delay: float | None = None) -> str:
        self.started.set()
        try:
            await self.clock.wait_until(self.deadline)
            self.deadline_observed.set()
            await await_or_fail(self.release.wait(), what="release blocked policy step")
            return "refreshed-token"
        except asyncio.CancelledError:
            self.cancelled = True
            self.deadline_observed.set()
            raise


class _BlockedRefreshAttempt(_SequenceAttempt):
    def __init__(self, refresh: _DeadlineBlockedStep) -> None:
        unauthorized = RuntimeError("expired token")
        unauthorized.status_code = 401  # type: ignore[attr-defined]
        super().__init__(unauthorized)
        self.refresh = refresh

    async def refresh_auth(self) -> str:
        return await self.refresh()

def _control(
    *,
    reset: ResetPolicy = ResetPolicy.NO_RESET,
    budget: CompletionRetryBudget | None = None,
) -> CompletionControl:
    return CompletionControl(
        abort=None,
        reset=reset,
        budget=budget or CompletionRetryBudget(),
        task_deadline=None,
    )


@pytest.mark.asyncio
async def test_retryable_refused_connection_renders_network_error() -> None:
    class RetryableRefusal(ConnectionRefusedError):
        retryable = True
        retry_after = 0.0

    backend = _AttemptBackend(
        [_SequenceAttempt(RetryableRefusal("connection refused"))], ManualDeadlineClock()
    )
    completion = backend.complete([], [], control=_control())
    try:
        retry = await _within(completion.__anext__())
    finally:
        await _within(completion.aclose())
    assert retry.type is StreamEventType.RETRY
    assert str(render_event(retry)).split(",", 1)[0] == "network error"


class _PartialUnauthorizedAttempt(_SequenceAttempt):
    def __init__(self) -> None:
        self.error = ErrorInfo("auth_error", "expired token", status_code=401)
        self.refreshed = False
        super().__init__(
            AttemptSignal(
                TransportActivity.MODEL_PROGRESS,
                StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="Hello "),
            ),
            AttemptSignal(
                TransportActivity.MODEL_PROGRESS,
                StreamEvent(StreamEventType.ERROR, error=self.error),
            ),
        )

    async def refresh_auth(self) -> str:
        self.refreshed = True
        return "new-token"


@pytest.mark.asyncio
async def test_401_after_visible_output() -> None:
    first = _PartialUnauthorizedAttempt()
    second = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="Hello world"),
        ),
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_END),
        ),
    )
    backend = _AttemptBackend([first, second], ManualDeadlineClock())
    completion = backend.complete(
        [], [], control=_control(reset=ResetPolicy.ALLOW_ASSISTANT_RESET)
    )
    try:
        visible = await _within(completion.__anext__())
        assert visible.delta == "Hello "
        reset = await _within(completion.__anext__())
        assert reset.type is StreamEventType.ASSISTANT_RESET
        assert first.closed == 1
        assert backend.created == 2
        events = await _within(_collect(completion))
    finally:
        await _within(completion.aclose())
    assert backend.created == 2
    assert [event.type for event in events] == [
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
    ]
    assert events[0].delta == "Hello world"


@pytest.mark.asyncio
async def test_401_on_last_attempt_preserves_partial_output() -> None:
    first = _PartialUnauthorizedAttempt()
    backend = _AttemptBackend([first], ManualDeadlineClock())
    completion = backend.complete(
        [],
        [],
        control=_control(
            reset=ResetPolicy.ALLOW_ASSISTANT_RESET,
            budget=CompletionRetryBudget(max_attempts=1),
        )
    )
    try:
        visible = await _within(completion.__anext__())
        assert visible.delta == "Hello "
        failure = await _within(completion.__anext__())
        assert failure.type is StreamEventType.ERROR
        assert failure.error is first.error
        with pytest.raises(StopAsyncIteration):
            await _within(completion.__anext__())
    finally:
        await _within(completion.aclose())
    assert not first.refreshed
    assert backend.created == first.closed == 1


@pytest.mark.asyncio
async def test_commit_rejects_retry_after_visible_output() -> None:
    clock = ManualDeadlineClock()
    first = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="visible"),
        ),
        _RetryableError("late disconnect"),
    )
    backend = _AttemptBackend([first, _SequenceAttempt()], clock)
    completion = backend.complete(
        [], [], control=_control(reset=ResetPolicy.ALLOW_ASSISTANT_RESET)
    )
    try:
        event = await _within(completion.__anext__())
        assert event.delta == "visible"
        completion.commit()
        completion.commit()
        with pytest.raises(_RetryableError, match="late disconnect"):
            await _within(completion.__anext__())
        assert backend.created == 1
    finally:
        await _within(completion.aclose())
    assert first.closed == 1


@pytest.mark.asyncio
async def test_allow_assistant_reset_retries_partial_memory_output() -> None:
    clock = ManualDeadlineClock()
    first = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="partial"),
        ),
        _RetryableError("repairable"),
    )
    second = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="complete"),
        ),
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_END),
        ),
    )
    backend = _AttemptBackend([first, second], clock)
    completion = backend.complete(
        [], [], control=_control(reset=ResetPolicy.ALLOW_ASSISTANT_RESET)
    )
    try:
        events = [event async for event in completion]
    finally:
        await _within(completion.aclose())
    assert [event.type for event in events] == [
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.RETRY,
        StreamEventType.ASSISTANT_RESET,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
    ]
    assert events[-2].delta == "complete"
    assert first.closed == second.closed == 1






@pytest.mark.asyncio
async def test_provider_error_event_remains_public_error_event() -> None:
    clock = ManualDeadlineClock()
    error = ErrorInfo("invalid_request", "bad request")
    attempt = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.ERROR, error=error),
        )
    )
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=_control())
    try:
        event = await _within(completion.__anext__())
        assert event.type is StreamEventType.ERROR
        assert event.error == error
    finally:
        await _within(completion.aclose())


class _StallError(_RetryableError):
    is_stall = True
    stall_seconds = 90.0


@pytest.mark.asyncio
async def test_retry_after_and_shared_attempt_budget_are_owner_policy() -> None:
    clock = ManualDeadlineClock()
    delays: list[float] = []

    async def wait(delay: float) -> None:
        delays.append(delay)
        clock.current += delay

    errors = [_SequenceAttempt(_RetryableError("busy")) for _ in range(5)]
    backend = _AttemptBackend(errors, clock, wait=wait)
    budget = CompletionRetryBudget()
    completion = backend.complete([], [], control=_control(budget=budget))
    try:
        with pytest.raises(_RetryableError, match="busy"):
            async for _event in completion:
                pass
    finally:
        await _within(completion.aclose())
    assert backend.created == 5
    assert len(delays) == 4
    assert all(attempt.closed == 1 for attempt in errors)


@pytest.mark.asyncio
async def test_account_lock_timeout_waits_then_retries_same_completion() -> None:
    clock = ManualDeadlineClock()
    delays: list[float] = []

    async def wait(delay: float) -> None:
        delays.append(delay)
        clock.current += delay

    first = _SequenceAttempt(AccountCredentialLockTimeoutError())
    second = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="done"),
        ),
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_END),
        ),
    )
    backend = _AttemptBackend([first, second], clock, wait=wait)
    completion = backend.complete([], [], control=_control())
    try:
        events = await _collect(completion)
    finally:
        await _within(completion.aclose())

    retry = next(event for event in events if event.type is StreamEventType.RETRY)
    assert retry.data["kind"] == "account_lock_wait"
    assert retry.data["text"].startswith("waiting for account lock; retrying in ")
    assert not any(event.type is StreamEventType.ERROR for event in events)
    assert events[-2].delta == "done"
    assert backend.created == 2
    assert len(delays) == 1


def test_account_lock_before_generic_error_does_not_extend_generic_window() -> None:
    budget = CompletionRetryBudget()
    account_error = AccountCredentialLockTimeoutError()
    generic_error = _RetryableError("busy")

    assert budget.start_attempt("test", 0.0)
    assert budget.plan(account_error, 90.0) is not None
    assert budget.start_attempt("test", 100.0)
    assert budget.plan(generic_error, 100.0) is not None
    assert budget.plan(generic_error, 160.0) is not None
    assert budget.plan(generic_error, 160.001) is None


@pytest.mark.asyncio
async def test_account_lock_retry_does_not_consume_transient_attempt_budget() -> None:
    clock = ManualDeadlineClock()

    async def wait(delay: float) -> None:
        clock.current += delay

    attempts = [
        _SequenceAttempt(AccountCredentialLockTimeoutError()),
        *[_SequenceAttempt(_RetryableError("busy")) for _ in range(5)],
    ]
    backend = _AttemptBackend(attempts, clock, wait=wait)
    completion = backend.complete([], [], control=_control())
    try:
        with pytest.raises(_RetryableError, match="busy"):
            await _collect(completion)
    finally:
        await _within(completion.aclose())

    assert backend.created == 6


@pytest.mark.asyncio
async def test_lock_waits_do_not_grant_a_sixth_provider_attempt_to_a_later_request() -> None:
    clock = ManualDeadlineClock()

    async def wait(delay: float) -> None:
        clock.current += delay

    done = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_END),
        )
    )
    attempts = [
        _SequenceAttempt(AccountCredentialLockTimeoutError()),
        *[_SequenceAttempt(_RetryableError("busy")) for _ in range(4)],
        done,
        _SequenceAttempt(_RetryableError("must not start")),
    ]
    backend = _AttemptBackend(attempts, clock, wait=wait)
    budget = CompletionRetryBudget()
    first = backend.complete([], [], control=_control(budget=budget))
    try:
        await _collect(first)
    finally:
        await _within(first.aclose())
    assert backend.created == 6

    later = backend.complete([], [], control=_control(budget=budget))
    try:
        with pytest.raises(RuntimeError, match="budget exhausted"):
            await _collect(later)
    finally:
        await _within(later.aclose())
    assert backend.created == 6


@pytest.mark.asyncio
async def test_account_lock_exhaustion_stops_after_five_attempts() -> None:
    clock = ManualDeadlineClock()

    async def wait(delay: float) -> None:
        clock.current += delay

    attempts = [
        _SequenceAttempt(AccountCredentialLockTimeoutError()) for _ in range(5)
    ]
    backend = _AttemptBackend(attempts, clock, wait=wait)
    completion = backend.complete([], [], control=_control())
    try:
        with pytest.raises(AccountCredentialLockTimeoutError):
            await _collect(completion)
    finally:
        await _within(completion.aclose())

    assert backend.created == 5


@pytest.mark.asyncio
async def test_task_deadline_bounds_blocked_retry_waiter() -> None:
    clock = ManualDeadlineClock()
    retry_wait = _DeadlineBlockedStep(clock, 30.0)
    backend = _AttemptBackend(
        [
            _SequenceAttempt(_RetryableError("busy")),
            _SequenceAttempt(
                AttemptSignal(
                    TransportActivity.MODEL_PROGRESS,
                    StreamEvent(StreamEventType.MESSAGE_END),
                )
            ),
        ],
        clock,
        wait=retry_wait,
    )
    completion = backend.complete([], [], control=_deadline_control(30.0))
    next_event: asyncio.Task[StreamEvent] | None = None
    try:
        retry = await _within(completion.__anext__())
        assert retry.type is StreamEventType.RETRY
        next_event = asyncio.create_task(completion.__anext__())
        await _within(retry_wait.started.wait())
        clock.advance(30.0)
        await _within(retry_wait.deadline_observed.wait())
        retry_wait.release.set()
        outcome = (await _within(asyncio.gather(next_event, return_exceptions=True)))[0]
        assert retry_wait.cancelled
        assert isinstance(outcome, TaskDeadlineExceeded)
    finally:
        retry_wait.release.set()
        if next_event is not None and not next_event.done():
            next_event.cancel()
            await _within(asyncio.gather(next_event, return_exceptions=True))
        await _within(completion.aclose())


@pytest.mark.asyncio
async def test_task_deadline_bounds_blocked_auth_refresh() -> None:
    clock = ManualDeadlineClock()
    refresh = _DeadlineBlockedStep(clock, 30.0)
    backend = _AttemptBackend(
        [
            _BlockedRefreshAttempt(refresh),
            _SequenceAttempt(
                AttemptSignal(
                    TransportActivity.MODEL_PROGRESS,
                    StreamEvent(StreamEventType.MESSAGE_END),
                )
            ),
        ],
        clock,
    )
    completion = backend.complete([], [], control=_deadline_control(30.0))
    next_event = asyncio.create_task(completion.__anext__())
    try:
        await _within(refresh.started.wait())
        clock.advance(30.0)
        await _within(refresh.deadline_observed.wait())
        refresh.release.set()
        outcome = (await _within(asyncio.gather(next_event, return_exceptions=True)))[0]
        assert refresh.cancelled
        assert isinstance(outcome, TaskDeadlineExceeded)
    finally:
        refresh.release.set()
        if not next_event.done():
            next_event.cancel()
            await _within(asyncio.gather(next_event, return_exceptions=True))
        await _within(completion.aclose())


@pytest.mark.asyncio
async def test_stall_retry_count_is_bounded_by_owner() -> None:
    clock = ManualDeadlineClock()
    attempts = [_SequenceAttempt(_StallError("stalled")) for _ in range(3)]
    backend = _AttemptBackend(attempts, clock)
    completion = backend.complete([], [], control=_control())
    try:
        with pytest.raises(_StallError, match="stalled"):
            async for _event in completion:
                pass
    finally:
        await _within(completion.aclose())
    assert backend.created == 3
    assert all(attempt.closed == 1 for attempt in attempts)


@pytest.mark.asyncio
async def test_retry_window_starts_at_first_failure_not_request_start() -> None:
    clock = ManualDeadlineClock()

    class _LateFailure(ProviderAttempt):
        def __aiter__(self) -> _LateFailure:
            return self

        async def __anext__(self) -> AttemptSignal:
            clock.current = 753.0
            raise _RetryableError("late server error")

        async def aclose(self) -> None:
            return None

    second = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_END),
        )
    )
    backend = _AttemptBackend([_LateFailure(), second], clock)
    budget = CompletionRetryBudget()
    completion = backend.complete([], [], control=_control(budget=budget))
    try:
        events = [event async for event in completion]
    finally:
        await _within(completion.aclose())
    assert events[-1].type is StreamEventType.MESSAGE_END
    assert backend.created == 2
    assert budget.started_at == 753.0


class _DrivenAttempt(ProviderAttempt):
    def __init__(self) -> None:
        self.signals: asyncio.Queue[AttemptSignal] = asyncio.Queue()
        self.reads: asyncio.Queue[int] = asyncio.Queue()
        self.read_count = 0
        self.read_cancelled = False
        self.closed = 0

    def __aiter__(self) -> _DrivenAttempt:
        return self

    async def __anext__(self) -> AttemptSignal:
        self.read_count += 1
        self.reads.put_nowait(self.read_count)
        try:
            return await self.signals.get()
        except asyncio.CancelledError:
            self.read_cancelled = True
            raise

    async def aclose(self) -> None:
        self.closed += 1


@pytest.mark.asyncio
async def test_cancel_after_queue_wake_settles_terminal_usage_once() -> None:
    clock = ManualDeadlineClock()
    lease = AsyncMock(spec=AttemptLease)
    turn = AsyncMock(spec=TurnLease)
    turn.admit_attempt.return_value = lease
    stale = {"input_tokens": 5, "output_tokens": 1}
    terminal = {"input_tokens": 5, "output_tokens": 9}
    buffered_at_cancel: list[int] = []
    published: list[StreamEvent] = []

    def cancel_owner() -> None:
        buffered_at_cancel.append(attempt._queue.qsize())
        owner.cancel()

    async def source() -> AsyncIterator[StreamEvent]:
        report_attempt_usage(stale)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="first", data={"usage": stale})
        # Run after the producer enqueues the end (and wakes the owner), but
        # ahead of the owner's wake callback in the ready queue.
        asyncio.get_running_loop().call_soon(cancel_owner)
        report_attempt_usage(terminal, terminal=True)
        yield StreamEvent(StreamEventType.MESSAGE_END, data={"usage": terminal})

    attempt = IteratorProviderAttempt(source())
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=replace(_control(), session_tree_turn=turn))

    async def consume() -> None:
        async for event in completion:
            published.append(event)

    owner = asyncio.create_task(consume())
    try:
        with pytest.raises(asyncio.CancelledError):
            await _within(owner)
    finally:
        await _within(completion.aclose())
    assert buffered_at_cancel == [1]
    assert [event.type for event in published] == [StreamEventType.MESSAGE_UPDATE]
    # test-contract: seam the turn lease admits once through the accounting interface
    turn.admit_attempt.assert_awaited_once()
    # test-contract: seam retirement is visible at the turn lease, not in the stream
    turn.retire.assert_awaited_once()
    # test-contract: seam settlement is visible at the attempt lease, not in the stream
    lease.settle.assert_awaited_once_with(terminal)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["claude", "claude-invalid-delta", "openai", "ollama"])
async def test_cancel_settles_usage_before_terminal_event(provider: str) -> None:
    lease = AsyncMock(spec=AttemptLease)
    turn = AsyncMock(spec=TurnLease)
    turn.admit_attempt.return_value = lease
    control = replace(_control(), session_tree_turn=turn)
    parked = asyncio.Event()
    resume = asyncio.Event()
    published: list[StreamEvent] = []
    cumulative = {"input_tokens": 5, "output_tokens": 9}
    expected = dict(cumulative)
    if provider.startswith("claude"):
        frames = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 5, "output_tokens": 1}}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
        ]
        if provider == "claude-invalid-delta":
            frames.append({"type": "message_delta", "delta": {}, "usage": {"output_tokens": None}})
    elif provider == "openai":
        frames = [{"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 9}}]
        expected.update(frames[0]["usage"])
    else:
        frames = [{"message": {"content": "first"}, "prompt_eval_count": 5, "eval_count": 9}]
        expected.update(prompt_tokens=5, completion_tokens=9)

    class Wire(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for frame in frames:
                payload = json.dumps(frame)
                yield (f"{payload}\n" if provider == "ollama" else f"data: {payload}\n\n").encode()
            parked.set()
            await _within(resume.wait())

    async def consume(completion: CompletionRun) -> None:
        async for event in completion:
            published.append(event)
            if provider == "ollama" and event.type is StreamEventType.MESSAGE_START:
                # The decoder is suspended at its first output from the counter frame.
                parked.set()
                await _within(resume.wait())

    response = httpx.Response(200, stream=Wire())
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
        if provider.startswith("claude"):
            attempt = IteratorProviderAttempt(_decode_response(response))
            backend = _AttemptBackend([attempt], ManualDeadlineClock())
        elif provider == "openai":
            backend = OpenAICompatBackend(
                model="openai:fixture/vendor/model", base_url="https://fixture.invalid/v1",
                capabilities=OpenAIModelMetadata(), client=client,
            )
        else:
            backend = OllamaBackend(client=client)
        completion = backend.complete([], [], control=control)
        owner = asyncio.create_task(consume(completion))
        try:
            await _within(parked.wait())
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _within(owner)
        finally:
            owner.cancel()
            await _within(asyncio.gather(owner, return_exceptions=True))
            await _within(completion.aclose())
            if not provider.startswith("claude"):
                await _within(backend.aclose())
    assert not any(event.type is StreamEventType.MESSAGE_END for event in published)
    # test-contract: seam one admission through the turn lease
    turn.admit_attempt.assert_awaited_once()
    # test-contract: seam one retirement through the turn lease
    turn.retire.assert_awaited_once()
    # test-contract: seam accounting is visible at the attempt lease, not in the stream
    lease.settle.assert_awaited_once_with(expected)


@pytest.mark.asyncio
async def test_codex_failed_terminal_and_retry_settle_independent_usage() -> None:
    first_lease = AsyncMock(spec=AttemptLease)
    second_lease = AsyncMock(spec=AttemptLease)
    turn = AsyncMock(spec=TurnLease)
    turn.admit_attempt.side_effect = [first_lease, second_lease]
    failed_usage = {"input_tokens": 5, "output_tokens": 2}
    retry_usage = {"input_tokens": 13, "output_tokens": 3}

    def attempt(kind: str, terminal: dict[str, Any]) -> IteratorProviderAttempt:
        frames = [{"type": "response.created", "response": {}}, {"type": kind, "response": terminal}]
        content = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames).encode()
        return IteratorProviderAttempt(_decode_codex_response(httpx.Response(200, content=content)))

    backend = _AttemptBackend([
        attempt("response.failed", {"error": {"code": "invalid_request_error"}, "usage": failed_usage}),
        attempt("response.completed", {"usage": retry_usage}),
    ], ManualDeadlineClock())
    completion = backend.complete([], [], control=replace(_control(), session_tree_turn=turn))
    try:
        events = await _within(_collect(completion))
    finally:
        await _within(completion.aclose())
    assert [event.type for event in events] == [
        StreamEventType.MESSAGE_START, StreamEventType.RETRY,
        StreamEventType.MESSAGE_START, StreamEventType.MESSAGE_END,
    ]
    assert events[1].data["reason"] == "invalid_request_error"
    # test-contract: seam each admission owns its own settlement
    first_lease.settle.assert_awaited_once_with(failed_usage)
    # test-contract: seam the retry settles independently
    second_lease.settle.assert_awaited_once_with(retry_usage)
    # test-contract: seam retirement is visible at the turn lease
    turn.retire.assert_awaited_once()


@pytest.mark.asyncio
async def test_transport_deadline_retries_attempt_through_public_completion() -> None:
    clock = ManualDeadlineClock()
    stalled = _DrivenAttempt()
    success = _SequenceAttempt(
        AttemptSignal(
            TransportActivity.MODEL_PROGRESS,
            StreamEvent(StreamEventType.MESSAGE_END),
        )
    )
    backend = _AttemptBackend([stalled, success], clock)
    completion = backend.complete([], [], control=_control())
    drain = asyncio.create_task(_collect(completion))
    try:
        assert await _within(stalled.reads.get()) == 1
        await _within(clock.waiter_added.wait())
        clock.advance(90.0)
        events = await _within(drain)
    finally:
        if not drain.done():
            drain.cancel()
            await _within(asyncio.gather(drain, return_exceptions=True))
        await _within(completion.aclose())
    assert [event.type for event in events] == [
        StreamEventType.RETRY,
        StreamEventType.MESSAGE_END,
    ]
    assert events[0].data["is_stall"] is True
    assert stalled.read_cancelled is True
    assert stalled.closed == 1


@pytest.mark.asyncio
async def test_transport_only_activity_does_not_reset_model_progress_deadline() -> None:
    clock = ManualDeadlineClock()
    bursts: asyncio.Queue[None] = asyncio.Queue()
    markers: list[int] = []
    producer_closed = asyncio.Event()
    contexts = []

    async def source() -> AsyncIterator[StreamEvent]:
        contexts.append(copy_context())
        try:
            while True:
                await _within(bursts.get())
                for _ in range(256):
                    report_transport_activity()
                # No queue read can interleave with a burst. Count its actual
                # enqueues, not tasks, to guard the coalescing independently.
                markers.append(stalled._queue.qsize())
        finally:
            producer_closed.set()
        yield StreamEvent(StreamEventType.MESSAGE_END)

    stalled = IteratorProviderAttempt(source())
    backend = _AttemptBackend([stalled], clock)
    completion = backend.complete([], [], control=_control())
    next_event = asyncio.create_task(completion.__anext__())
    try:
        for index in range(11):
            await _within(clock.waiter_added.wait())
            assert not next_event.done()
            assert [deadline for deadline, _ in clock.waiters] == [min(90 + 89 * index, 900)]
            if index == 10:
                break
            clock.waiter_added.clear()
            clock.advance(float(89 * (index + 1)))
            bursts.put_nowait(None)
        clock.advance(900.0)
        retry = await _within(next_event)
    finally:
        if not next_event.done():
            next_event.cancel()
        await _within(asyncio.gather(next_event, return_exceptions=True))
        await _within(completion.aclose())
    assert retry.type is StreamEventType.RETRY
    assert retry.data["is_stall"] is True
    assert producer_closed.is_set()
    assert markers == [1] * 10

    # A callback can still hold the closed producer's context. Reports in it
    # should not enqueue either kind of activity, even without a consumer.
    pending = stalled._queue.qsize()
    contexts[0].run(report_transport_activity)
    contexts[0].run(report_transport_activity, TransportActivity.MODEL_PROGRESS)
    assert stalled._queue.qsize() == pending


@pytest.mark.asyncio
async def test_continuous_wire_wakes_cannot_defer_elapsed_model_deadline() -> None:
    clock = ManualDeadlineClock()
    reports: list[float] = []

    async def source() -> AsyncIterator[StreamEvent]:
        for now in [*range(0, 900, 89), *range(900, 916)]:
            report_transport_activity()
            reports.append(now)
            clock.advance(now)
            # Wake the actual queue read ahead of the expiry callback, then
            # repeat without leaving an idle turn for the owner timer to win.
            await asyncio.sleep(0)
        yield StreamEvent(StreamEventType.MESSAGE_END)

    attempt = IteratorProviderAttempt(source())
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=_control())
    try:
        event = await _within(anext(completion))
    finally:
        await _within(completion.aclose())
    assert event.type is StreamEventType.RETRY
    assert event.data["is_stall"] is True
    # The last wire wake before expiry was at 890; transport cannot expire before 980.
    assert 900 <= reports[-1] < 915


@pytest.mark.asyncio
async def test_ready_progress_behind_wire_wins_elapsed_model_deadline() -> None:
    clock = ManualDeadlineClock()
    terminal = StreamEvent(StreamEventType.MESSAGE_END)

    async def source() -> AsyncIterator[StreamEvent]:
        for now in range(0, 900, 89):
            report_transport_activity()
            clock.advance(now)
            await asyncio.sleep(0)
        # A whole SSE record can be processed in the same producer turn:
        # wire first, decoded model progress next, then the public event.
        report_transport_activity()
        report_provider_record("response.completed")
        clock.advance(900)
        yield terminal

    backend = _AttemptBackend([IteratorProviderAttempt(source())], clock)
    completion = backend.complete([], [], control=_control())
    try:
        event = await _within(anext(completion))
    finally:
        await _within(completion.aclose())
    assert event == terminal


class _BlockingCloseAttempt(_SequenceAttempt):
    """One stream item, then a response-context close that blocks."""

    def __init__(
        self,
        *,
        slow_cancel: asyncio.Event | None = None,
        clock: ManualDeadlineClock | None = None,
        deadline: float = 0.0,
    ) -> None:
        super().__init__(
            AttemptSignal(
                TransportActivity.MODEL_PROGRESS,
                StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="partial"),
            )
        )
        self.slow_cancel = slow_cancel
        self.clock = clock
        self.deadline = deadline
        self.close_started = asyncio.Event()
        self.deadline_observed = asyncio.Event()
        self.release = asyncio.Event()
        self.close_cancelled = asyncio.Event()
        self.close_finished = asyncio.Event()

    async def aclose(self) -> None:
        waiter = self.clock.add_waiter(self.deadline) if self.clock is not None else None
        self.close_started.set()
        try:
            if waiter is None:
                await await_or_fail(
                    asyncio.Event().wait(), what="blocking response close"
                )
            else:
                await await_or_fail(waiter, what="response close deadline")
                self.deadline_observed.set()
                await await_or_fail(self.release.wait(), what="release response close")
        except asyncio.CancelledError:
            self.close_cancelled.set()
            self.deadline_observed.set()
            if self.slow_cancel is not None:
                await await_or_fail(self.slow_cancel.wait(), what="slow close cancellation")
            raise
        finally:
            if waiter is not None and self.clock is not None:
                self.clock.waiters = [
                    item for item in self.clock.waiters if item[1] is not waiter
                ]
            self.close_finished.set()


def _deadline_control(task_deadline: float) -> CompletionControl:
    return CompletionControl(
        abort=None,
        reset=ResetPolicy.ALLOW_ASSISTANT_RESET,
        budget=CompletionRetryBudget(),
        task_deadline=task_deadline,
    )


@pytest.mark.asyncio
async def test_task_deadline_bounds_the_stream_close() -> None:
    clock = ManualDeadlineClock()
    attempt = _BlockingCloseAttempt(clock=clock, deadline=30.0)
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=_deadline_control(30.0))
    event = await _within(completion.__anext__())
    assert event.delta == "partial"
    closing = asyncio.create_task(completion.aclose())
    try:
        await _within(attempt.close_started.wait())
        clock.advance(30.0)
        await _within(attempt.deadline_observed.wait())
        attempt.release.set()
        outcome = (await _within(asyncio.gather(closing, return_exceptions=True)))[0]
        assert attempt.close_cancelled.is_set()
        assert isinstance(outcome, TaskDeadlineExceeded)
        assert attempt.close_finished.is_set()
        assert not backend.client_close_started
    finally:
        if not closing.done():
            closing.cancel()
        await _within(asyncio.gather(closing, return_exceptions=True))


@pytest.mark.asyncio
async def test_outer_cancel_during_stream_close_drains_attempt() -> None:
    clock = ManualDeadlineClock()
    slow_cancel = asyncio.Event()
    attempt = _BlockingCloseAttempt(slow_cancel=slow_cancel)
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=_deadline_control(30.0))
    await _within(completion.__anext__())
    closing = asyncio.create_task(completion.aclose())
    try:
        await _within(attempt.close_started.wait())
        closing.cancel()
        await _within(attempt.close_cancelled.wait())
        assert not closing.done()
        slow_cancel.set()
        with pytest.raises(asyncio.CancelledError):
            await _within(closing)
        assert attempt.close_finished.is_set()
        assert not backend.client_close_started
    finally:
        slow_cancel.set()
        if not closing.done():
            closing.cancel()
        await _within(asyncio.gather(closing, return_exceptions=True))


@pytest.mark.asyncio
async def test_outer_cancel_during_task_deadline_drain_waits_for_close() -> None:
    clock = ManualDeadlineClock()
    slow_cancel = asyncio.Event()
    attempt = _BlockingCloseAttempt(slow_cancel=slow_cancel)
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=_deadline_control(30.0))
    await _within(completion.__anext__())
    closing = asyncio.create_task(completion.aclose())
    try:
        await _within(attempt.close_started.wait())
        await _within(clock.waiter_added.wait())
        clock.advance(30.0)
        await _within(attempt.close_cancelled.wait())
        closing.cancel()
        assert not closing.done()
        slow_cancel.set()
        with pytest.raises(asyncio.CancelledError):
            await _within(closing)
        assert attempt.close_finished.is_set()
        assert not backend.client_close_started
    finally:
        slow_cancel.set()
        if not closing.done():
            closing.cancel()
        await _within(asyncio.gather(closing, return_exceptions=True))


class _TokenRecordingBackend(_AttemptBackend):
    def __init__(self, attempts: Sequence[ProviderAttempt], token_store: Any) -> None:
        super().__init__(attempts, ManualDeadlineClock(), wait=self._relogin)
        self.token_store = token_store
        self.tokens: list[str | None] = []

    async def _relogin(self, _delay: float) -> None:
        self.token_store.path.write_text("new login")

    def create_attempt(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        token: str | None = None,
    ) -> ProviderAttempt:
        self.tokens.append(token)
        return super().create_attempt(messages, tool_schemas, token)


class _UnauthorizedAttempt(_SequenceAttempt):
    def __init__(self, error: BaseException) -> None:
        super().__init__(error)
        self.refreshes = 0

    async def refresh_auth(self) -> str:
        self.refreshes += 1
        return "refreshed-token"


@pytest.mark.asyncio
async def test_relogin_during_hold_drops_the_refreshed_token(tmp_path: Any) -> None:
    unauthorized = RuntimeError("expired token")
    unauthorized.status_code = 401  # type: ignore[attr-defined]
    limited = RuntimeError("usage limit")
    limited.subscription_limit = SubscriptionLimit(  # type: ignore[attr-defined]
        AccountId("codex", "work"), datetime.now(UTC) + timedelta(hours=1), 300
    )
    credentials = tmp_path / "credentials.json"
    credentials.write_text("old")
    end = AttemptSignal(
        TransportActivity.MODEL_PROGRESS, StreamEvent(StreamEventType.MESSAGE_END)
    )
    backend = _TokenRecordingBackend(
        [
            _UnauthorizedAttempt(unauthorized),
            _SequenceAttempt(limited),
            _SequenceAttempt(end),
        ],
        SimpleNamespace(path=credentials),
    )
    completion = backend.complete([], [], control=_control())
    try:
        events = await _within(_collect(completion))
    finally:
        await _within(completion.aclose())
    assert events[-1].type is StreamEventType.MESSAGE_END
    # the hold woke on the re-login: the next attempt reads the new login itself
    assert backend.tokens == [None, "refreshed-token", None]


@pytest.mark.asyncio
async def test_login_required_error_is_not_refreshed() -> None:
    error = AnthropicLoginRequiredError("refresh failed", status_code=401)
    attempt = _UnauthorizedAttempt(error)
    backend = _AttemptBackend([attempt, _SequenceAttempt(error)], ManualDeadlineClock())
    completion = backend.complete([], [], control=_control())
    try:
        with pytest.raises(AnthropicLoginRequiredError):
            await _within(_collect(completion))
    finally:
        await _within(completion.aclose())
    assert attempt.refreshes == 0
    assert backend.created == 1


class _BlockedAttempt(_SequenceAttempt):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __anext__(self) -> AttemptSignal:
        self.started.set()
        await await_or_fail(self.release.wait(), what="release blocked attempt")
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_outside_cancel_with_the_task_deadline_stays_a_cancel() -> None:
    clock = ManualDeadlineClock()
    attempt = _BlockedAttempt()
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=_deadline_control(30.0))
    scope_ready = asyncio.Event()
    scopes: list[asyncio.Timeout] = []

    async def drive() -> None:
        async with asyncio.timeout(None) as scope:
            scopes.append(scope)
            scope_ready.set()
            await completion.__anext__()

    task = asyncio.create_task(drive())
    try:
        await _within(scope_ready.wait())
        await _within(attempt.started.wait())
        clock.current = 30.0
        # the finish gate's timeout and an outside cancel land in the same window
        scopes[0].reschedule(asyncio.get_running_loop().time())
        task.cancel()
        outcome = await _within(asyncio.gather(task, return_exceptions=True))
    finally:
        attempt.release.set()
        await _within(completion.aclose())
    assert isinstance(outcome[0], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_outside_cancel_after_inner_timeout_requests_cancel() -> None:
    clock = ManualDeadlineClock()
    started = asyncio.Event()
    unblock = asyncio.Event()
    cancel_counts: list[int] = []

    async def source() -> AsyncIterator[StreamEvent]:
        started.set()
        await _within(unblock.wait())
        yield StreamEvent(StreamEventType.MESSAGE_END)

    backend = _AttemptBackend([IteratorProviderAttempt(source())], clock)
    completion = backend.complete([], [], control=_deadline_control(30.0))
    owner = asyncio.create_task(anext(completion))

    def cancel_outside() -> None:
        cancel_counts.append(owner.cancelling())
        owner.cancel()

    try:
        await _within(started.wait())
        clock.advance(30.0)
        # Let the clock callback schedule the deferred timeout, then let the
        # deferred callback arm the actual cancellation for the next loop turn.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # Run after the inner timeout requests cancel but before the owner wakes.
        asyncio.get_running_loop().call_soon(cancel_outside)
        with pytest.raises(asyncio.CancelledError):
            await _within(owner)
    finally:
        unblock.set()
        if not owner.done():
            owner.cancel()
        await _within(asyncio.gather(owner, return_exceptions=True))
        await _within(completion.aclose())
    assert cancel_counts == [1], "inner timeout must request cancellation first"


def test_an_abandoned_attempt_producer_is_collected_without_a_context_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a caller that drops an attempt unclosed (a nested fake decoder whose
    # outer generator is cancelled) leaves its producer task pending; when the
    # task is destroyed, closing the coroutine must not touch the reporter.
    unraisable: list[str] = []
    monkeypatch.setattr(
        sys, "unraisablehook", lambda hook: unraisable.append(repr(hook.exc_value))
    )

    async def source() -> AsyncIterator[StreamEvent]:
        report_transport_activity(TransportActivity.TRANSPORT_ONLY)
        yield StreamEvent(StreamEventType.MESSAGE_START)
        # test-contract: seam the test abandons the attempt at this wait
        await asyncio.Event().wait()

    async def read_two() -> tuple[IteratorProviderAttempt, list[AttemptSignal]]:
        attempt = IteratorProviderAttempt(source())
        signals = [await _within(attempt.__anext__()) for _ in range(2)]
        return attempt, signals

    loop = asyncio.new_event_loop()
    try:
        attempt, signals = loop.run_until_complete(read_two())
    finally:
        loop.close()
    # the decoder reports through the reporter its producer installed
    assert (signals[0].activity, signals[0].event) == (
        TransportActivity.TRANSPORT_ONLY,
        None,
    )
    assert signals[1].event is not None
    del attempt, signals
    gc.collect()
    assert unraisable == [], unraisable


@pytest.mark.parametrize(
    ("scenario", "types", "error"),
    [
        ("success", ["MESSAGE_UPDATE", "MESSAGE_END"], None),
        ("stall", ["RETRY", "MESSAGE_END"], None),
        ("provider-timeout", ["RETRY", "MESSAGE_END"], None),
        ("reset", ["MESSAGE_UPDATE", "RETRY", "ASSISTANT_RESET", "MESSAGE_END"], None),
        ("no-reset", ["MESSAGE_UPDATE"], ConnectionError),
        ("turn-deadline", [], TaskDeadlineExceeded),
        ("parent-cancel", [], asyncio.CancelledError),
    ],
)
async def test_completion_stream_transport_matrix(
    scenario: str, types: list[str], error: type[BaseException] | None
) -> None:
    clock = ManualDeadlineClock()
    blocked = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    contexts = []
    seen = []
    terminal = StreamEvent(StreamEventType.MESSAGE_END)

    async def first() -> AsyncIterator[StreamEvent]:
        contexts.append(copy_context())
        try:
            if scenario in {"success", "reset", "no-reset"}:
                for _ in range(5):
                    report_transport_activity()
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="partial")
            if scenario == "success":
                yield terminal
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="late")
                yield terminal
            elif scenario in {"reset", "no-reset"}:
                raise ConnectionError("response reset")
            elif scenario == "provider-timeout":
                raise TimeoutError("upstream timeout")
            else:
                blocked.set()
                await await_or_fail(release.wait(), what="release fake transport")
        finally:
            closed.set()

    async def second() -> AsyncIterator[StreamEvent]:
        # Duplicate and stale activity carries the first attempt's context.
        for _ in range(5):
            contexts[0].run(report_transport_activity)
        yield terminal

    backend = _AttemptBackend([IteratorProviderAttempt(first()), IteratorProviderAttempt(second())], clock)
    control = CompletionControl(
        None,
        ResetPolicy.NO_RESET if scenario == "no-reset" else ResetPolicy.ALLOW_ASSISTANT_RESET,
        CompletionRetryBudget(),
        90.0 if scenario == "turn-deadline" else None,
    )
    completion = backend.complete([], [], control=control)

    async def consume() -> None:
        async for event in completion:
            seen.append(event)

    task = asyncio.create_task(consume())
    try:
        if scenario in {"stall", "turn-deadline", "parent-cancel"}:
            await _within(blocked.wait())
            if scenario == "parent-cancel":
                task.cancel()
            else:
                await _within(clock.waiter_added.wait())
                clock.advance(90.0)
        outcome, = await _within(asyncio.gather(task, return_exceptions=True))
        assert [event.type.name for event in seen] == types
        assert closed.is_set()
        if error is None:
            assert outcome is None
        else:
            assert type(outcome) is error
        if scenario in {"stall", "provider-timeout"}:
            assert bool(seen[0].data.get("is_stall")) == (scenario == "stall")
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await _within(asyncio.gather(task, return_exceptions=True))
        await _within(completion.aclose())
        if contexts:
            contexts[0].run(report_transport_activity)


@pytest.mark.parametrize("task_deadline", [None, 90.0])
async def test_completion_deadline_tie_with_ready_signal(task_deadline: float | None) -> None:
    clock = ManualDeadlineClock()
    attempt = _DrivenAttempt()
    backend = _AttemptBackend([attempt], clock)
    completion = backend.complete([], [], control=CompletionControl(
        None, ResetPolicy.NO_RESET, CompletionRetryBudget(), task_deadline
    ))
    read = asyncio.create_task(anext(completion))
    try:
        assert await _within(attempt.reads.get()) == 1
        await _within(clock.waiter_added.wait())
        clock.advance(90.0)
        attempt.signals.put_nowait(AttemptSignal(
            TransportActivity.MODEL_PROGRESS, StreamEvent(StreamEventType.MESSAGE_END)
        ))
        outcome, = await _within(asyncio.gather(read, return_exceptions=True))
        if task_deadline is None:
            assert outcome.type is StreamEventType.MESSAGE_END
        else:
            assert isinstance(outcome, TaskDeadlineExceeded)
    finally:
        if not read.done():
            read.cancel()
            await _within(asyncio.gather(read, return_exceptions=True))
        await _within(completion.aclose())


async def test_completion_stream_task_count_is_constant() -> None:
    async def run(count: int) -> int:
        async def transport() -> AsyncIterator[StreamEvent]:
            for _ in range(count):
                for _ in range(4):
                    report_transport_activity()
                report_transport_activity(TransportActivity.MODEL_PROGRESS)
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="x")
            yield StreamEvent(StreamEventType.MESSAGE_END)

        loop = asyncio.get_running_loop()
        original = loop.get_task_factory()
        tasks = 0

        def create_task(loop, coro, **kwargs):
            nonlocal tasks
            tasks += 1
            if original is not None:
                return original(loop, coro, **kwargs)
            return asyncio.Task(coro, loop=loop, **kwargs)

        backend = _AttemptBackend([IteratorProviderAttempt(transport())], ManualDeadlineClock())
        completion = backend.complete([], [], control=_control())
        loop.set_task_factory(create_task)
        try:
            events = await _within(_collect(completion))
            assert [event.delta for event in events[:-1]] == ["x"] * count
            assert events[-1].type is StreamEventType.MESSAGE_END
            return tasks
        finally:
            try:
                await _within(completion.aclose())
            finally:
                loop.set_task_factory(original)

    short = await run(1)
    long = await run(256)
    assert long <= short + 2, f"task creation scaled with delta count: {short} -> {long}"


@pytest.mark.parametrize("point", ["retry-wait", "retry-abort", "auth-refresh", "close"])
async def test_completion_cancel_at_policy_wait(point: str) -> None:
    clock = ManualDeadlineClock()
    blocked = _DeadlineBlockedStep(clock, 30.0)
    abort = AbortSignal()
    if point == "auth-refresh":
        attempt = _BlockedRefreshAttempt(blocked)
        started = blocked.started
    elif point == "close":
        attempt = _BlockingCloseAttempt()
        started = attempt.close_started
    else:
        attempt = _SequenceAttempt(_RetryableError("busy"))
        started = blocked.started
    backend = _AttemptBackend([attempt], clock, wait=blocked)
    completion = backend.complete([], [], control=CompletionControl(
        abort, ResetPolicy.ALLOW_ASSISTANT_RESET, CompletionRetryBudget(), 30.0
    ))
    task = asyncio.create_task(_collect(completion))
    try:
        await _within(started.wait())
        if point == "retry-abort":
            abort.abort()
        else:
            task.cancel()
        outcome, = await _within(asyncio.gather(task, return_exceptions=True))
        assert isinstance(outcome, asyncio.CancelledError)
        if isinstance(attempt, _BlockingCloseAttempt):
            assert attempt.close_finished.is_set()
        else:
            assert attempt.closed == 1
            assert blocked.cancelled
        assert backend.created == 1
    finally:
        blocked.release.set()
        if not task.done():
            task.cancel()
            await _within(asyncio.gather(task, return_exceptions=True))
        await _within(completion.aclose())
