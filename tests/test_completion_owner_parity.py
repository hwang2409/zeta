"""Script the same loop turns against the stream owner and its base oracle."""

import asyncio
import itertools
from collections.abc import AsyncIterator, Mapping
from contextvars import Context, copy_context
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, cast

import pytest

from tests.support.base_completion_owner import BaseCompletionOwner, BaseIteratorAttempt
from tests.support.completion import ManualDeadlineClock
from tests.support.owned import await_or_fail, hang_guard
from zeta.core.abort import AbortSignal
from zeta.core.session_tree_budget import AttemptLease, TurnLease, observed_tokens
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    ToolCall,
)
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    CompletionRun,
    ResetPolicy,
)
from zeta.providers.stream_attempt import (
    IteratorProviderAttempt,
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
    burst: tuple[int, int] | None = None
    cancel: str | None = None
    phase: str | None = None
    # Move the clock across an adjacent turn bound during model-expiry grace.
    cross_turn: int | None = None
    event_only_usage: bool = False


def _scripts() -> list[_Script]:
    return [
        _Script("model", "used", 0, wires=1),
        _Script("model", "used", 1, wires=1),
        _Script("turn", "used", 0, clock_only=True),
        _Script("transport", "missing", -1),
        _Script("model", "used", 0, wires=3, progress=True),
        _Script("model", "used", 6, wires=12, visible=True, reset=True),
        *[
            _Script(bound, action, offset, wires=wires, visible=visible, reset=reset)
            for bound, action, offset, wires, visible, reset in itertools.product(
                ("transport", "model", "turn"),
                ("used", "missing", "stall", "error", "user", "parent"),
                (-1, 0, 1, 2, 5, 6),
                (0, 1, 3, 12),
                (False, True),
                (False, True),
            )
        ],
    ]


def _race_scripts() -> list[_Script]:
    return [
        _Script("model", action, offset, burst=burst, cross_turn=cross_turn,
                wires=3 if burst is None and phase != "timeout drain" else 0,
                cancel=cancel, phase=phase)
        for burst, offset, action, cross_turn, (cancel, phase) in itertools.product(
            ((0, 3), (1, 2), (2, 1), (3, 0), None),
            (-1, 0, 3, 4, 7, 9),
            ("used", "error", "stall"),
            (None, 1, 4),
            ((None, None), *((kind, phase) for kind, phase in itertools.product(
                ("user", "parent"), ("queue wake", "grace", "timeout drain", "settlement"),
            ))),
        )
        # A timeout drain needs an empty queue; grace needs wire first; a
        # success settlement needs an event. Keep only applicable subproducts.
        if (phase != "timeout drain" or (
            action == "stall" and cross_turn is None and offset >= 0 and burst is None
        ))
        and (phase != "grace" or ((burst is None or burst[0]) and offset >= 0))
        and (phase != "settlement" or (action == "used" and cross_turn is None))
    ]


class _Event(NamedTuple):
    kind: StreamEventType
    delta: str | None
    usage: Any
    payload: tuple[Any, ...]
    retry: dict[str, Any]


def _error_classes(error: BaseException | None) -> tuple[type[BaseException], ...]:
    chain = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(type(error))
        error = error.__cause__
    return tuple(chain)


@dataclass
class _Outcome:
    events: list[_Event]
    error: tuple[type[BaseException], ...]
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
    async def settle(usage: Mapping[str, Any] | None) -> None:
        settlements.append(usage)
        if script.phase == "settlement" and not phase_hits:
            phase_hits.append("settlement")
            asyncio.get_running_loop().call_soon(cancel_owner)
            await asyncio.sleep(0)  # cancel the caller while settle is suspended
        if usage is not None:
            observed_tokens(usage)

    class Lease:
        async def settle(self, usage: Mapping[str, Any] | None) -> None:
            await settle(usage)

    class Turn:
        retirements = 0

        async def admit_attempt(self) -> AttemptLease:
            return cast(AttemptLease, Lease())

        async def retire(self) -> None:
            self.retirements += 1

    turn = Turn()

    def terminal(tokens: int) -> StreamEvent:
        usage = {"input_tokens": 5, "output_tokens": tokens}
        if not script.event_only_usage:
            report_attempt_usage(usage, terminal=True)
        return StreamEvent(StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT),
                           data={"usage": usage})

    producer_context: list[Context] = []

    async def source() -> AsyncIterator[StreamEvent]:
        nonlocal first_report
        if script.visible:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="partial",
                              tool_call=ToolCall("call-parity", "lookup", {"key": 7}),
                              data={"tool_call_delta": True})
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
            raise _ProviderTimeout("provider timed out") from ConnectionResetError()
        else:
            await await_or_fail(stop.wait(), what="close stalled producer")

    async def retry() -> AsyncIterator[StreamEvent]:
        yield terminal(11)

    attempt_type = BaseIteratorAttempt if base else IteratorProviderAttempt

    def cancel_owner() -> None:
        if script.cancel == "user":
            abort.abort()
        owner.cancel()

    class Attempt(attempt_type):
        async def __anext__(self):
            signal = await super().__anext__()
            if (
                self is first_attempt and signal.activity is TransportActivity.TRANSPORT_ONLY
                and script.phase == "grace" and clock.now() >= 10 and not phase_hits
            ):
                phase_hits.append("grace")
                asyncio.get_running_loop().call_soon(cancel_owner)
            return signal

    class Queue(asyncio.Queue):
        async def get(self):
            try:
                return await super().get()
            except asyncio.CancelledError:
                if script.phase == "timeout drain" and clock.now() == 10 and not phase_hits:
                    phase_hits.append("timeout drain")
                    asyncio.get_running_loop().call_soon(cancel_owner)
                raise

        def put_nowait(self, item: object) -> None:
            waking = bool(self._getters)
            super().put_nowait(item)
            if script.phase == "queue wake" and waking and not phase_hits:
                phase_hits.append("queue wake")
                asyncio.get_running_loop().call_soon(cancel_owner)

    phase_hits: list[str] = []
    first_attempt = None

    class Adapter:
        provider = "parity"
        attempts = 0

        def create_attempt(self, *_args: object) -> IteratorProviderAttempt:
            nonlocal first_attempt
            self.attempts += 1
            if self.attempts == 1:
                first_attempt = Attempt(source())
                first_attempt._queue = Queue()
                return first_attempt
            return attempt_type(retry())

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
            10.0 if script.bound == "turn" else 11.0 if script.cross_turn is not None else None,
            session_tree_turn=cast(TurnLease, turn),
        ),
        clock=clock,
        wait=no_wait,
        transport_idle=10.0 if script.bound == "transport" else 100.0,
        model_idle=10.0 if script.bound == "model" else 100.0,
    )
    events = []

    cancelled = None

    async def consume() -> None:
        nonlocal cancelled
        try:
            async for event in run:
                events.append(_Event(
                    event.type, event.delta, event.data.get("usage"),
                    tuple(value.to_dict() if value is not None else None for value in (
                        event.message, event.content, event.tool_call, event.tool_result,
                    )),
                    {key: event.data[key] for key in (
                        "kind", "reason", "is_stall", "retry", "attempt", "limit", "status_code",
                    ) if key in event.data} if event.type is StreamEventType.RETRY else {},
                ))
        except asyncio.CancelledError as error:
            cancelled = error
            raise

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
        if script.burst is not None and script.phase != "timeout drain":
            before, after = script.burst
            report = producer_context[0].run
            for _ in range(before):
                report(report_transport_activity)
            report(report_transport_activity, TransportActivity.MODEL_PROGRESS)
            for _ in range(after):
                report(report_transport_activity)
        if script.cross_turn is not None:
            def cross_turn(turns: int) -> None:
                if turns == 0:
                    clock.advance(11.0)
                else:
                    asyncio.get_running_loop().call_soon(cross_turn, turns - 1)

            asyncio.get_running_loop().call_soon(cross_turn, script.cross_turn)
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
    if script.phase is not None:
        assert phase_hits == [script.phase]
    return _Outcome(
        events, _error_classes(cancelled or result),
        sum(event.kind is StreamEventType.RETRY for event in events),
        settlements, turn.retirements, first_report,
    )


@pytest.mark.parametrize("script", [*_scripts(), *_race_scripts()])
async def test_stream_owner_interleaving_parity(script: _Script) -> None:
    expected = await _drive(script, base=True)
    actual = await _drive(script, base=False)
    # Base could stop reading before it observed a decoded terminal record.
    # Charge those tokens without changing the deadline/cancellation outcome.
    if (
        actual.first_report is not None
        and expected.settlements[:1] == [None]
        and not any(event.kind is StreamEventType.MESSAGE_END and event.usage == actual.first_report
                    for event in actual.events)
    ):
        expected = replace(expected, settlements=[actual.first_report, *expected.settlements[1:]])
    assert replace(actual, first_report=None) == replace(expected, first_report=None), (
        script, actual, expected
    )


async def test_idle_terminal_settles_usage_without_decoder_report() -> None:
    script = _Script("model", "used", -1, event_only_usage=True)
    expected = await _drive(script, base=True)
    actual = await _drive(script, base=False)
    assert actual == expected
    assert actual.error == ()
    assert actual.settlements == [{"input_tokens": 5, "output_tokens": 7}]
    assert [event.kind for event in actual.events] == [StreamEventType.MESSAGE_END]
