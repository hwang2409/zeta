"""Script the same loop turns against the stream owner and its base oracle."""

import asyncio
import random
from collections.abc import AsyncIterator, Mapping
from contextvars import Context, copy_context
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.support.base_completion_owner import BaseCompletionOwner, BaseIteratorAttempt
from tests.support.completion import ManualDeadlineClock
from tests.support.owned import await_or_fail, hang_guard
from zeta.core.abort import AbortSignal
from zeta.core.session_tree_budget import AttemptLease, TurnLease, observed_tokens
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    CompletionRun,
    IteratorProviderAttempt,
    ResetPolicy,
    TransportActivity,
    report_attempt_usage,
    report_transport_activity,
)


class _Clock(ManualDeadlineClock):
    async def wait_until(self, deadline: float) -> None:
        # As in the real monotonic clock, even an overdue timer gets a callback.
        ready = asyncio.get_running_loop().create_future()
        disarm = self.call_at(deadline, lambda: ready.set_result(None))
        try:
            await asyncio.wait_for(ready, hang_guard(10))
        finally:
            disarm()


class _ProviderTimeout(TimeoutError):
    retryable = True
    retry_after = 0.0


@dataclass(frozen=True)
class _Script:
    bound: str
    action: str
    # Negative: action before arming expiry. Otherwise: loop turns from expiry.
    offset: int
    wires: int = 0
    visible: bool = False
    reset: bool = False
    # Publish at the deadline without dispatching the timer first.
    clock_only: bool = False
    progress: bool = False


def _scripts() -> list[_Script]:
    rng = random.Random(2623)
    return [
        _Script("model", "used", 0, wires=1),
        _Script("model", "used", 1, wires=1),
        _Script("turn", "used", 0, clock_only=True),
        _Script("transport", "missing", -1),
        _Script("model", "used", 0, wires=3, progress=True),
        _Script("model", "used", 6, wires=12, visible=True, reset=True),
        *[
            _Script(
                bound=rng.choice(("transport", "model", "turn")),
                action=rng.choice(("used", "missing", "stall", "error", "user", "parent")),
                offset=rng.choice((-1, 0, 1, 2, 5, 6)),
                wires=rng.choice((0, 1, 3, 12)),
                visible=rng.choice((False, True)),
                reset=rng.choice((False, True)),
            )
            for _ in range(384)
        ],
    ]


@dataclass
class _Outcome:
    events: list[tuple[StreamEventType, Any, Any]]
    error: type[BaseException] | None
    retries: int
    settlements: list[Mapping[str, Any] | None]
    retirements: int
    first_report: Mapping[str, Any] | None


async def _drive(script: _Script, *, base: bool) -> _Outcome:
    clock = _Clock()
    abort = AbortSignal()
    started = asyncio.Event()
    release = asyncio.Event()
    stop = asyncio.Event()
    settlements = []
    first_report = None
    lease = AsyncMock(spec=AttemptLease)
    turn = AsyncMock(spec=TurnLease)
    turn.admit_attempt.return_value = lease

    async def settle(usage: Mapping[str, Any] | None) -> None:
        settlements.append(usage)
        if usage is not None:
            observed_tokens(usage)

    lease.settle.side_effect = settle

    def terminal(tokens: int) -> StreamEvent:
        usage = {"input_tokens": 5, "output_tokens": tokens}
        report_attempt_usage(usage, terminal=True)
        return StreamEvent(StreamEventType.MESSAGE_END, data={"usage": usage})

    producer_context: list[Context] = []

    async def source() -> AsyncIterator[StreamEvent]:
        nonlocal first_report
        if script.visible:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="partial")
        producer_context.append(copy_context())
        started.set()
        await asyncio.wait_for(release.wait(), hang_guard(10))
        if script.action == "used":
            event = terminal(7)
            first_report = event.data["usage"]
            yield event
        elif script.action == "missing":
            yield StreamEvent(StreamEventType.MESSAGE_END)
        elif script.action == "error":
            raise _ProviderTimeout("provider timed out")
        else:
            await await_or_fail(stop.wait(), what="close stalled producer")

    async def retry() -> AsyncIterator[StreamEvent]:
        yield terminal(11)

    attempt_type = BaseIteratorAttempt if base else IteratorProviderAttempt

    class Adapter:
        provider = "parity"
        attempts = 0

        def create_attempt(self, *_args: object) -> IteratorProviderAttempt:
            self.attempts += 1
            return attempt_type(source() if self.attempts == 1 else retry())

    async def no_wait(_delay: float) -> None:
        pass

    budget = CompletionRetryBudget()
    run_type = BaseCompletionOwner if base else CompletionRun
    run = run_type(
        Adapter(), [], [],
        CompletionControl(
            abort,
            ResetPolicy.ALLOW_ASSISTANT_RESET if script.reset else ResetPolicy.NO_RESET,
            budget,
            10.0 if script.bound == "turn" else None,
            session_tree_turn=turn,
        ),
        clock=clock,
        wait=no_wait,
        transport_idle=10.0 if script.bound == "transport" else 100.0,
        model_idle=10.0 if script.bound == "model" else 100.0,
    )
    events = []

    async def consume() -> None:
        async for event in run:
            events.append((event.type, event.delta, event.data.get("usage")))

    owner = asyncio.create_task(consume())
    try:
        await await_or_fail(started.wait(), what="producer parked on scripted input")
        if script.clock_only:
            clock.current = 10.0
        elif script.offset >= 0:
            clock.advance(10.0)
        # Invoke reports in the producer context. A burst of wire lines may
        # be queued at the deadline, before the delayed record becomes ready.
        if script.wires:
            # test-contract: seam call the decoder reporter in its producer context
            assert producer_context
            for _ in range(script.wires):
                producer_context[0].run(report_transport_activity)
        if script.progress:
            producer_context[0].run(report_transport_activity, TransportActivity.MODEL_PROGRESS)
        for _ in range(max(0, script.offset)):
            await asyncio.sleep(0)
        if script.action in {"user", "parent"} and not owner.done():
            if script.action == "user":
                abort.abort()
            owner.cancel()
        release.set()
        if script.action == "stall":
            for _ in range(128):
                await asyncio.sleep(0)
            clock.advance(20.0)
        result, = await await_or_fail(
            asyncio.gather(owner, return_exceptions=True), what="scripted completion outcome",
        )
    finally:
        owner.cancel()
        stop.set()
        release.set()
        await await_or_fail(asyncio.gather(owner, return_exceptions=True), what="owner teardown")
        await await_or_fail(run.aclose(), what="completion close")
    return _Outcome(
        events, type(result) if result is not None else None,
        sum(kind is StreamEventType.RETRY for kind, _, _ in events),
        settlements, turn.retire.await_count, first_report,
    )


@pytest.mark.parametrize("script", _scripts())
async def test_stream_owner_interleaving_parity(script: _Script) -> None:
    expected = await _drive(script, base=True)
    actual = await _drive(script, base=False)
    if (
        script.bound == "model" and script.wires > 1 and script.offset >= 6
        and script.action == "used" and expected.first_report is not None
        and not any(kind is StreamEventType.MESSAGE_END and usage == expected.first_report
                    for kind, _, usage in actual.events)
    ):
        # Repeated queued wire markers could prolong the base grace. The new
        # owner treats this as a model stall, including the same reset policy.
        assert any(kind is StreamEventType.MESSAGE_END and usage == expected.first_report
                   for kind, _, usage in expected.events)
        expected = await _drive(replace(script, action="stall", wires=0), base=True)
    # Base could stop reading before it observed a decoded terminal record.
    # Charge those tokens without changing the deadline/cancellation outcome.
    if (
        actual.first_report is not None
        and expected.settlements[:1] == [None]
        and not any(kind is StreamEventType.MESSAGE_END and usage == actual.first_report
                    for kind, _, usage in actual.events)
    ):
        expected = replace(expected, settlements=[actual.first_report, *expected.settlements[1:]])
    assert replace(actual, first_report=None) == replace(expected, first_report=None), (
        script, actual, expected
    )
