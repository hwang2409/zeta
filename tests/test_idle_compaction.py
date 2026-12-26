"""Idle-time compaction: one deterministic eviction between turns (ZETA-602)."""

from __future__ import annotations

import asyncio
import threading
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, close_owned_app, hang_guard
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from zeta.core.context import ContextAssembler
from zeta.core.context_parts.runs import compact_idle
from zeta.core.store import ConversationStore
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
from zeta.skills import SkillCatalog
from zeta.tui import layout, render
from zeta.tui.app import TUIApp

pytest_plugins = ("tests.support.socket_fixtures",)

T = 20_000


def _user(text: str) -> Message:
    return with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)


def seed(store: ConversationStore, rounds: int, *, prefix: str = "r") -> None:
    """Append ``rounds`` exchanges of one ~1K-token read each, ending on an answer."""
    for index in range(rounds):
        store.append_message(_user(f"{prefix} request {index}"))
        call = ToolCall(f"{prefix}-{index}", "read", {"path": f"f{index}.md"})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(Message(
            MessageRole.TOOL_RESULT, tool_result=ToolResult(call.id, f"line {index}\n" * 500),
        ))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"{prefix} done {index}")]))


class ParkedPlan:
    """Hold the assembler's eviction planner on a thread until released."""

    def __init__(self, assembler: ContextAssembler) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        original = assembler._plan_eviction

        def parked(**kwargs):
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                if not self.release.wait(hang_guard(10)):
                    raise TimeoutError("parked plan was never released")
            return original(**kwargs)

        assembler._plan_eviction = parked

    async def wait_entered(self) -> None:
        assert await asyncio.to_thread(self.entered.wait, hang_guard(10)), "the idle plan never started"


async def run_idle(assembler: ContextAssembler, *, threshold: int | None = T, started: list[int] | None = None):
    return await compact_idle(
        assembler, threshold_tokens=threshold, target_tokens=T // 2, min_freed_tokens=T // 4,
        reserved_estimator_tokens=0,
        on_start=(started if started is not None else []).append,
    )


@pytest.mark.asyncio
async def test_two_idle_runs_on_a_1m_budget_each_write_one_marker(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 40)
        # no backend: an idle run that tried a summary or any request would fail
        assembler = ContextAssembler(store, token_budget=1_000_000)
        before = (await assembler.assemble_context()).token_count
        assert before > T
        first = await run_idle(assembler)
        assert first.outcome == "committed"
        assert first.token_count <= T // 2 * 1.05 < before
        assert store.compaction_marker_count() == 1
        # far below the 1M hysteresis growth: the idle run must still evict again
        seed(store, 30, prefix="s")
        second = await run_idle(assembler)
        assert second.outcome == "committed"
        assert store.compaction_marker_count() == 2
        assert (await assembler.assemble_context()).token_count == second.token_count
        assert assembler.tokens_used_this_session == 0


@pytest.mark.asyncio
async def test_small_context_is_not_needed_and_starts_nothing(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 2)
        assembler = ContextAssembler(store, token_budget=1_000_000)
        started: list[int] = []
        result = await run_idle(assembler, threshold=None, started=started)
        assert (result.outcome, started, store.compaction_marker_count()) == ("not_needed", [], 0)


@pytest.mark.asyncio
async def test_floor_above_target_that_frees_under_a_quarter_of_t_writes_no_marker(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 2)
        # the latest request is pinned verbatim and alone exceeds the target
        store.append_message(_user("paste " + "word " * 60_000))
        assembler = ContextAssembler(store, token_budget=1_000_000)
        before = (await assembler.assemble_context()).token_count
        result = await run_idle(assembler)
        assert result.outcome == "floor_above_target"
        assert result.token_count == before
        assert result.floor_tokens > T // 2 * 1.05
        assert result.request_tokens - result.floor_tokens < T // 4
        assert store.compaction_marker_count() == 0


@pytest.mark.asyncio
async def test_a_plan_above_target_that_frees_a_quarter_of_t_commits_one_marker(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 10)
        store.append_message(_user("paste " + "word " * 60_000))
        assembler = ContextAssembler(store, token_budget=1_000_000)
        before = (await assembler.assemble_context()).token_count
        first = await run_idle(assembler, threshold=None)
        assert first.outcome == "committed"
        assert first.request_tokens > T // 2 * 1.05, "this plan cannot reach the target"
        assert before - first.request_tokens >= T // 4
        assert store.compaction_marker_count() == 1
        # the floor is reached: a second pass frees nothing more and writes nothing
        second = await run_idle(assembler, threshold=None)
        assert second.outcome == "floor_above_target"
        assert store.compaction_marker_count() == 1


@pytest.mark.asyncio
async def test_branch_moving_during_the_plan_makes_the_run_stale(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 40)
        assembler = ContextAssembler(store, token_budget=1_000_000)
        parked = ParkedPlan(assembler)
        try:
            task = asyncio.create_task(run_idle(assembler))
            await parked.wait_entered()
            store.append_message(_user("arrived while planning"))
            parked.release.set()
            result = await await_or_fail(task, what="stale idle run")
        finally:
            parked.release.set()
        assert result.outcome == "stale"
        assert store.compaction_marker_count() == 0
        assert parked.calls == 1, "a stale idle run must not re-plan or re-assemble"


@pytest.mark.asyncio
async def test_foreground_assembly_cancels_a_parked_idle_run(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 40)
        assembler = ContextAssembler(store, token_budget=1_000_000)
        uncompacted = await assembler.assemble_context()
        parked = ParkedPlan(assembler)
        try:
            task = asyncio.create_task(run_idle(assembler))
            await parked.wait_entered()
            context = await await_or_fail(assembler.assemble_context(), what="foreground assembly")
            assert task.cancelled()
        finally:
            parked.release.set()
        assert store.compaction_marker_count() == 0
        assert context.token_count == uncompacted.token_count


def _loop(store: ConversationStore, turns: int = 1) -> tuple[AgentLoop, FakeBackend, list[StreamEvent]]:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")]) for _ in range(turns)])
    loop = AgentLoop(backend, store, token_budget=1_000_000, skill_catalog=SkillCatalog.empty())
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    loop.idle_compaction.tokens = T
    loop.idle_compaction.delay_seconds = 0
    return loop, backend, events


async def _collect(stream) -> list[StreamEvent]:
    return [event async for event in stream]


def _compaction(events: list[StreamEvent]) -> list[tuple[StreamEventType, dict]]:
    return [
        (event.type, dict(event.data)) for event in events
        if event.type in {StreamEventType.COMPACTION_START, StreamEventType.COMPACTION_END}
    ]


@pytest.mark.asyncio
async def test_turn_end_runs_one_idle_compaction_and_the_repeat_gate_holds(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 40)
        loop, _backend, events = _loop(store, turns=2)
        try:
            await _collect(loop.run_turn("next", origin=MessageOrigin.USER))
            await await_or_fail(loop.idle_compaction._task, what="idle run")
            [(start, start_data), (end, end_data)] = _compaction(events)
            assert (start, start_data) == (StreamEventType.COMPACTION_START, {"turn": 0, "cause": "idle"})
            assert end is StreamEventType.COMPACTION_END
            assert end_data["outcome"] == "committed" and end_data["cause"] == "idle"
            assert store.compaction_marker_count() == 1
            assert loop.idle_compaction.status == f"at {T}, to {T // 2}"
            # one more short turn: far less than T/2 growth since the run, so no second run
            await _collect(loop.run_turn("again", origin=MessageOrigin.USER))
            await await_or_fail(loop.idle_compaction._task, what="gated idle run")
            assert len(_compaction(events)) == 2
            assert store.compaction_marker_count() == 1
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_a_turn_preempts_the_idle_run_and_sends_the_uncompacted_context(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 40)
        loop, backend, events = _loop(store)
        uncompacted = len((await loop.context_assembler.assemble_context()).messages)
        parked = ParkedPlan(loop.context_assembler)
        try:
            assert loop.idle_compaction.request()["state"] == "started"
            await parked.wait_entered()
            assert loop.idle_compaction.request()["state"] == "running"
            loop.idle_compaction.tokens = 0  # no new run after this turn
            await await_or_fail(_collect(loop.run_turn("now", origin=MessageOrigin.USER)), what="turn")
        finally:
            parked.release.set()
            await loop.close()
        assert store.compaction_marker_count() == 0
        # the turn's request: the whole history, plus its own user message
        assert len(backend.calls[0][0]) == uncompacted + 1
        [(_, start), (_, end)] = _compaction(events)
        assert start == {"turn": 0, "cause": "request"}
        assert end["outcome"] == "cancelled" and end["cause"] == "request"


@pytest.mark.asyncio
async def test_a_floor_above_target_run_is_not_repeated_after_the_next_turn(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 2)
        loop, _backend, events = _loop(store, turns=2)
        assembler = loop.context_assembler
        plans: list[None] = []
        original = assembler._plan_eviction

        def counted(**kwargs):
            plans.append(None)
            return original(**kwargs)

        assembler._plan_eviction = counted
        try:
            # the pinned latest request alone exceeds the target: the run cannot reach T/2
            await _collect(loop.run_turn("paste " + "word " * 60_000, origin=MessageOrigin.USER))
            await await_or_fail(loop.idle_compaction._task, what="idle run")
            [_, (_, end)] = _compaction(events)
            assert end["outcome"] == "floor_above_target"
            planned = len(plans)
            assert planned > 0
            # far less than T/2 growth since that run: the next turn end plans nothing
            await _collect(loop.run_turn("again", origin=MessageOrigin.USER))
            await await_or_fail(loop.idle_compaction._task, what="gated idle run")
            assert len(plans) == planned, "a turn end re-planned under the repeat gate"
            assert len(_compaction(events)) == 2
            assert store.compaction_marker_count() == 0
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_reply_events_and_status_report_sizes_in_the_units_of_t(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 2)
        loop, _backend, events = _loop(store, turns=1)
        assembler = loop.context_assembler
        # provider tokens are twice the estimate: estimator units would read half
        assembler._request_budget.calibration.ratio = 2.0
        loop.idle_compaction.tokens = 0  # no automatic run after this turn
        try:
            await _collect(loop.run_turn("paste " + "word " * 30_000, origin=MessageOrigin.USER))
            loop.idle_compaction.tokens = T * 4
            reply = loop.idle_compaction.request()
            assert reply["state"] == "started" and reply["target_tokens"] == T * 2
            await await_or_fail(loop.idle_compaction._task, what="requested run")
            [_, (_, end)] = _compaction(events)
            assert end["outcome"] == "floor_above_target"
            # the floor note reads in the target's units: above the target it missed
            floor = int(loop.idle_compaction.status.rsplit("(", 1)[1].rstrip(")"))
            assert floor > T * 2 * 1.05, "the floor reads below the target it could not reach"
            estimator, request_tokens = end["token_count"], end.get("request_tokens")
            assert request_tokens is not None and request_tokens >= 2 * estimator
            # the reply and the event measure the same whole request
            assert abs(reply["token_count"] - request_tokens) <= request_tokens * 0.05
            assert floor <= request_tokens < floor + T
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_a_turn_cancels_a_run_parked_before_its_plan_before_it_assembles(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        seed(store, 40)
        loop, _backend, _events = _loop(store)
        assembler = loop.context_assembler
        entered, release = threading.Event(), threading.Event()
        estimate = assembler.estimate_tool_schemas

        def parked_estimate(schemas):
            if not entered.is_set():
                entered.set()
                if not release.wait(hang_guard(10)):
                    raise TimeoutError("parked estimate was never released")
            return estimate(schemas)

        assembler.estimate_tool_schemas = parked_estimate
        # the idle task's state at the turn's first context read
        seen: list[bool] = []

        def observe(method):
            async def observed(*args, **kwargs):
                if not seen:
                    seen.append(task.cancelled())
                return await method(*args, **kwargs)

            return observed

        assembler.prepare_context = observe(assembler.prepare_context)
        assembler.assemble_context = observe(assembler.assemble_context)
        try:
            assert loop.idle_compaction.request()["state"] == "started"
            task = loop.idle_compaction._task
            # the run waits in the tool-schema reserve, before compact_idle owns the assembler
            assert await asyncio.to_thread(entered.wait, hang_guard(10)), "the idle run never reached its reserve"
            loop.idle_compaction.tokens = 0  # no new run after this turn
            await await_or_fail(_collect(loop.run_turn("now", origin=MessageOrigin.USER)), what="turn")
        finally:
            release.set()
            await loop.close()
        assert seen == [True], "the turn read context beside a live idle run"
        assert store.compaction_marker_count() == 0


@pytest.mark.asyncio
async def test_disabled_states(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        loop, _backend, _events = _loop(store)
        try:
            loop.idle_compaction.tokens = 0
            assert loop.idle_compaction.request() == {"state": "disabled"}
            assert loop.idle_compaction.status == "off"
            # at or above the hard trigger (90% of the window) idle compaction is off
            loop.idle_compaction.tokens = 950_000
            assert loop.idle_compaction.request() == {"state": "disabled"}
            assert loop.idle_compaction.status == "off: above hard trigger"
        finally:
            await loop.close()


async def _frames_until(client, event: str) -> list[dict]:
    frames = []
    while True:
        frame = await client.read()
        if "id" in frame:
            continue
        frames.append(frame["params"])
        if frame["params"].get("event") == event:
            return frames


@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated", [True, False], ids=["with-feature", "without-feature"])
async def test_serve_session_compact_and_event_fields(tmp_path: Path, negotiated: bool) -> None:
    server = replay_server(tmp_path, "unix", lambda _p, m, _h: (FakeBackend([]), m or "offline"))
    await server.start()
    owner = await connect_replay(server, "unix")
    try:
        hello = await negotiate(
            owner, replay=False, protocol_version="1.2", extra=("session_compact_v1",) if negotiated else (),
        )
        assert ("session_compact" in hello["result"]["capabilities"]["requests"]) is negotiated
        created = await owner.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        loop = server.controllers.attached().runtime.loop
        seed(loop.store, 40)
        loop.idle_compaction.tokens = T
        reply = await owner.request(3, "session_compact", {"session_id": session_id})
        if negotiated:
            assert reply["result"]["state"] == "started"
            assert reply["result"]["target_tokens"] == T // 2
        else:
            assert reply["error"]["code"] == -32601
            assert loop.idle_compaction.request()["state"] == "started"
        frames = await await_or_fail(_frames_until(owner, "compaction_end"), what="compaction events")
        compaction = [frame for frame in frames if frame["event"].startswith("compaction_")]
        start, end = compaction
        if negotiated:
            assert start["data"] == {"turn": 0, "cause": "request"}
            assert end["data"]["outcome"] == "committed"
            # the whole request includes the tool schemas the estimator count leaves out
            assert end["data"]["request_tokens"] > end["data"]["token_count"]
        else:
            assert start["data"] == {"turn": 0}
            assert set(end["data"]) == {"turn", "token_count"}
        assert loop.store.compaction_marker_count() == 1
        if negotiated:
            mismatch = await owner.request(4, "session_compact", {"session_id": "other"})
            assert mismatch["error"]["data"]["code"] == "session_mismatch"
    finally:
        await owner.close()
        await server.close()


@pytest.mark.asyncio
async def test_tui_renders_an_idle_compaction_once_and_returns_to_idle(tmp_path: Path) -> None:
    with ConversationStore(tmp_path, session_id="root") as store:
        seed(store, 40)
        loop, _backend, _events = _loop(store)
        app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=False))
        app._active_session = app._make_session()
        try:
            states: list[str] = []
            handle = app._handle_background_event

            def observe(event: StreamEvent) -> None:
                handle(event)
                if event.type in {StreamEventType.COMPACTION_START, StreamEventType.COMPACTION_END}:
                    states.append(app._loop_state)

            loop.set_background_event_sink(observe)
            assert app._loop_state == "idle"
            assert loop.idle_compaction.request()["state"] == "started"
            await await_or_fail(loop.idle_compaction._task, what="idle run")
            assert states == [render.IDLE_COMPACTING, "idle"]
            rendered = app._transcript.render(120)
            assert rendered.count("compacted entries") == 1
            # a late start behind a turn that is already streaming keeps the turn's state
            app._loop_state = "streaming"
            app._handle_background_event_now(StreamEvent(StreamEventType.COMPACTION_START, data={"turn": 0}))
            app._handle_background_event_now(StreamEvent(
                StreamEventType.COMPACTION_END, data={"turn": 0, "token_count": 1},
            ))
            assert app._loop_state == "streaming"
            assert app._transcript.render(120).count("compacted entries") == 1
        finally:
            await close_owned_app(app)


@pytest.mark.asyncio
async def test_a_workspace_step_does_not_bring_back_an_ended_idle_run_in_the_footer(tmp_path: Path) -> None:
    with ConversationStore(tmp_path, session_id="root") as store:
        seed(store, 40)
        loop, _backend, _events = _loop(store)
        app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=False))
        app._active_session = app._make_session()
        parked = ParkedPlan(loop.context_assembler)

        def footer() -> str:
            return "".join(text for _style, text in layout.status_toolbar(app, 120))

        try:
            loop.set_background_event_sink(app._handle_background_event)
            assert loop.idle_compaction.request()["state"] == "started"
            await parked.wait_entered()
            assert render.IDLE_COMPACTING in footer()
            shown: list[str] = []

            async def restore() -> str:
                shown.append(footer())
                # the restore's store mutation stops the idle run; its end arrives during the step
                await loop.context_assembler.preempt_idle_compaction()
                return "restored"

            result = await await_or_fail(
                app._await_committed_branch_operation(restore(), progress="restoring workspace"),
                what="workspace step",
            )
            assert result == "restored"
            assert "restoring workspace" in shown[0]
            assert loop.idle_compaction._task.cancelled()
            assert app._loop_state == "idle"
            assert "compacting" not in footer()
        finally:
            parked.release.set()
            await close_owned_app(app)
