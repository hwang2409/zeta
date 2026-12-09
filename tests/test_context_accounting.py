import pytest

from zeta import context_accounting
from zeta.context_accounting import (
    compact_json_length,
    cooperative_call,
    cooperative_pause,
    message_token_count,
)
from zeta.protocol import host_context
from zeta.protocol.types import Message, MessageRole, TextContent


class _Clock:
    def __init__(self, sleep_cost: float) -> None:
        self.now = 100.0
        self.sleep_cost = sleep_cost
        self.sleeps: list[float] = []

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(self.now)
        self.now += self.sleep_cost


@pytest.mark.parametrize(
    ("sleep_cost", "work_quantum"), [(0.0002, 0.0002), (0.005, 0.001)]
)
def test_cooperative_pause_sleeps_after_min_of_pause_cost_and_1ms_of_work(
    monkeypatch: pytest.MonkeyPatch, sleep_cost: float, work_quantum: float
) -> None:
    clock = _Clock(sleep_cost)
    monkeypatch.setattr(context_accounting, "time", clock)
    step = work_quantum / 10

    def work() -> list[float]:
        pause_ends = []
        for _ in range(60):
            before = len(clock.sleeps)
            cooperative_pause()
            if len(clock.sleeps) > before:
                pause_ends.append(clock.now)
            clock.now += step
        return pause_ends

    pause_ends = cooperative_call(work)
    assert len(pause_ends) >= 3
    for end, next_start in zip(pause_ends, clock.sleeps[1:]):
        assert next_start - end >= work_quantum - 1e-12
        assert next_start - end <= work_quantum + step + 1e-12

    cooperative_pause()
    assert len(clock.sleeps) == len(pause_ends), "paused outside cooperative_call"

    restarted = len(clock.sleeps)
    cooperative_call(cooperative_pause)
    cooperative_call(cooperative_pause)
    assert len(clock.sleeps) == restarted + 2, "new cooperative_call did not reset"


def test_user_message_count_includes_its_framed_host_context() -> None:
    plain = Message(MessageRole.USER, [TextContent("what blocks this?")])
    context = host_context.validate({"label": "ticket", "data": {"body": "x" * 4000}})
    framed = host_context.framed_text(context)

    count = message_token_count(host_context.attach(plain, context))

    expected = -(-(compact_json_length(plain.to_dict()) + compact_json_length(framed)) // 4)
    assert count == expected
    assert count > message_token_count(plain) + 1000
