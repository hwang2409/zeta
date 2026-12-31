"""ZETA-590: every way a root claim can end pays the owed frontend wake once, or drops it on purpose.

Each row runs one root turn. Input lands while the turn is active, so the
frontend wake it would cause is owed to the turn end. The row ends the claim
that takes that input in one way and asserts the exact number of frontend
wakes and whether the input is still pending.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail, hang_guard
from zeta.agent.conversation_channel import child_note_prefix
from zeta.agent.pending_delivery import NotificationInput, PromptInput
from zeta.core.context import BudgetExceeded
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    TextContent,
    ToolCall,
    user_message_for_turn,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

TOOL = ScriptedTurn(tool_calls=[ToolCall("noop-1", "noop", {})])
TEXT = ScriptedTurn(content=[TextContent("done")])


class _Backend(FakeBackend):
    """FakeBackend that runs a hook before scripted call ``n``, or breaks its stream once started."""

    def __init__(self, turns: list[ScriptedTurn]) -> None:
        super().__init__(turns)
        self.hooks: dict[int, Callable[[], Awaitable[object]]] = {}
        self.broken: set[int] = set()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        index = len(self.calls)
        hook = self.hooks.get(index)
        if hook is not None:
            await hook()
        async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event
            if index in self.broken:
                raise ValueError("the provider stream broke after it started")


@dataclass
class _Run:
    tmp_path: Path
    turns: list[ScriptedTurn]
    max_turns: int = 4
    wakes: int = 0
    blocked: asyncio.Event = field(default_factory=asyncio.Event)
    store: ConversationStore = field(init=False)
    backend: _Backend = field(init=False)
    loop: AgentLoop = field(init=False)

    def __post_init__(self) -> None:
        async def noop(arguments, abort_signal, publisher) -> str:
            del arguments, abort_signal, publisher
            return "ok"

        self.store = ConversationStore(self.tmp_path, session_id="root")
        self.backend = _Backend(self.turns)
        self.loop = AgentLoop(
            self.backend, self.store, tools={"noop": noop}, max_turns=self.max_turns,
            skill_catalog=SkillCatalog.empty(),
        )
        self.loop.set_background_wake_callback(self.wake)

    def wake(self) -> None:
        self.wakes += 1

    async def notify(self):
        flow = self.loop.step_delivery
        assert flow is not None
        return await flow.produce(
            NotificationInput("child_completion", notification_payloads()["agent_completion"], dedupe_key="root:1")
        )

    async def block(self) -> None:
        """Park this await until the test cancels the turn."""
        self.blocked.set()
        await asyncio.wait_for(asyncio.Event().wait(), hang_guard(10))

    def notified(self) -> bool:
        """The claim that took the owed wake holds the notification."""
        flow = self.loop.step_delivery
        return flow is not None and bool(flow.active_notification_ids)

    async def turn(self, *, cancel: bool = False) -> list[str]:
        """Run one root turn; return its stream error codes."""
        errors: list[str] = []
        task = asyncio.ensure_future(_drain(self.loop.run_turn("start", origin=MessageOrigin.USER), errors))
        try:
            if cancel:
                await await_or_fail(self.blocked.wait(), what="turn reached the parked await")
                task.cancel()
            await await_or_fail(asyncio.wait([task]), what="turn end")
        finally:
            task.cancel()
        # a pre-dispatch failure leaves the turn by its exception; every other end is a stream event
        if not task.cancelled() and not isinstance(task.exception(), (type(None), _AdmissionFailed)):
            raise task.exception()
        return errors

    @property
    def pending(self) -> bool:
        flow = self.loop.step_delivery
        return flow is not None and flow.has_pending_edge


class _AdmissionFailed(RuntimeError):
    pass


async def _drain(events, errors: list[str]) -> None:
    async for event in events:
        if event.error is not None:
            errors.append(event.error.code)


def _notify_mid_turn(run: _Run) -> None:
    run.backend.hooks[0] = run.notify


def _acked(run: _Run, _monkeypatch) -> None:
    _notify_mid_turn(run)


def _released_unsent(run: _Run, monkeypatch) -> None:
    _notify_mid_turn(run)
    admit = run.loop.context_assembler.admit_request

    async def refuse(messages, tool_schemas):
        if run.notified():
            raise _AdmissionFailed("admission failed before the request was sent")
        return await admit(messages, tool_schemas)

    # test-contract: seam fails request admission after the claim staged the notification
    monkeypatch.setattr(run.loop.context_assembler, "admit_request", refuse)


def _request_failure(run: _Run, _monkeypatch) -> None:
    _notify_mid_turn(run)
    run.backend.turns.pop()  # the second request has no scripted reply, so the provider call fails


def _park_in_store_staging(run: _Run, monkeypatch) -> None:
    _notify_mid_turn(run)
    stage = run.store.stage_delivery_request

    async def parked(*args, **kwargs):
        if run.backend.calls:
            await run.block()
        return await stage(*args, **kwargs)

    # test-contract: seam parks the claim inside its durable staging write
    monkeypatch.setattr(run.store, "stage_delivery_request", parked)


def _park_in_admission(run: _Run, monkeypatch) -> None:
    _notify_mid_turn(run)
    admit = run.loop.context_assembler.admit_request

    async def parked(messages, tool_schemas):
        if run.notified():
            await run.block()
        return await admit(messages, tool_schemas)

    # test-contract: seam parks request admission after the claim staged the notification
    monkeypatch.setattr(run.loop.context_assembler, "admit_request", parked)


def _park_in_provider(run: _Run, _monkeypatch) -> None:
    _notify_mid_turn(run)
    run.backend.hooks[1] = run.block


def _overflow_defer(run: _Run, monkeypatch) -> None:
    async def prompt_and_notification() -> None:
        flow = run.loop.step_delivery
        assert flow is not None
        await flow.produce(PromptInput("follow up", MessageOrigin.AGENT_SEND, None))
        await run.notify()

    run.backend.hooks[0] = prompt_and_notification
    run.backend.broken.add(1)  # the prompt sent alone fails once started: the turn ends on this step
    admit = run.loop.context_assembler.admit_request
    overflowed = False

    async def overflow_with_notification(messages, tool_schemas):
        nonlocal overflowed
        if run.notified() and not overflowed:
            overflowed = True
            raise BudgetExceeded("the notification does not fit")
        return await admit(messages, tool_schemas)

    # test-contract: seam makes the staged notification overflow so the prompt is sent alone
    monkeypatch.setattr(run.loop.context_assembler, "admit_request", overflow_with_notification)


def _steering(run: _Run, _monkeypatch) -> None:
    async def steer_and_notify() -> None:
        run.loop.steer(user_message_for_turn("steer", origin=MessageOrigin.USER))
        await run.notify()

    run.backend.hooks[0] = steer_and_notify


def _max_turns(run: _Run, _monkeypatch) -> None:
    # input in the last allowed step: the loop claims it before it stops on max_turns
    run.backend.hooks[1] = run.notify


def _duplicate_input(run: _Run, _monkeypatch) -> None:
    async def twice() -> None:
        assert (await run.notify()).changed
        assert not (await run.notify()).changed, "the second completion for the child is a duplicate"

    run.backend.hooks[0] = twice


@dataclass(frozen=True)
class Row:
    arrange: Callable[[_Run, pytest.MonkeyPatch], None]
    wakes: int
    pending: bool
    errors: tuple[str, ...] = ()
    cancel: bool = False
    restart: bool = False
    max_turns: int = 4
    turns: tuple[ScriptedTurn, ...] = (TOOL, TEXT)


ROWS = {
    "acked": Row(_acked, wakes=0, pending=False),
    "released unsent": Row(_released_unsent, wakes=1, pending=True, errors=("harness_error",)),
    "request failure": Row(_request_failure, wakes=1, pending=True, errors=("backend_error",)),
    "cancel in claim staging": Row(_park_in_store_staging, wakes=1, pending=True, cancel=True),
    "cancel in request admission": Row(_park_in_admission, wakes=1, pending=True, cancel=True),
    "cancel in provider send": Row(_park_in_provider, wakes=1, pending=True, cancel=True),
    "overflow defer": Row(_overflow_defer, wakes=1, pending=True, errors=("backend_error",)),
    "steering": Row(_steering, wakes=0, pending=False),
    "max_turns stop": Row(
        _max_turns, wakes=0, pending=False, errors=("max_turns",), max_turns=2, turns=(TOOL, TOOL, TOOL),
    ),
    "duplicate input": Row(_duplicate_input, wakes=0, pending=False),
    "restart after cancel": Row(_park_in_provider, wakes=1, pending=True, cancel=True, restart=True),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("row", ROWS.values(), ids=ROWS.keys())
async def test_each_claim_end_wakes_the_root_frontend_exactly_as_owed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: Row,
) -> None:
    run = _Run(tmp_path, list(row.turns), max_turns=row.max_turns)
    try:
        row.arrange(run, monkeypatch)
        errors = await run.turn(cancel=row.cancel)
        await asyncio.sleep(0)
        assert tuple(errors) == row.errors, "the turn ended the way the row says"
        assert run.wakes == row.wakes, "owed frontend wakes at the claim end"
        if row.restart:
            await run.loop.close()
            run.store.close()
            # a fresh loop and flow on the same store find the input from the resident edges
            run = _Run(tmp_path, [TEXT])
            assert run.loop.notification_system_message() is not None, "the restart sees the pending input"
            assert run.wakes == 0
        assert run.pending is row.pending, "input still waits for delivery"
    finally:
        await run.loop.close()
        run.store.close()


def _passive_note_mid_turn(run: _Run, _monkeypatch: pytest.MonkeyPatch) -> None:
    async def produce_note() -> None:
        flow = run.loop.step_delivery
        assert flow is not None
        payload = {
            **notification_payloads()["child_idle"],
            "display_only": True,
            "text": child_note_prefix("root:1", "note") + "mid-turn progress",
        }
        await flow.produce(NotificationInput("child_idle", payload))

    run.backend.hooks[0] = produce_note
    run.backend.hooks[1] = run.block


def _passive_digest_cancel_in_provider(run: _Run, _monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        **notification_payloads()["child_idle"],
        "display_only": True,
        "text": child_note_prefix("root:1", "note") + "staged progress",
    }
    run.store._append_row("notification", payload)
    run.backend.hooks[0] = run.block


def _urgent_plus_passive_mid_turn(run: _Run, _monkeypatch: pytest.MonkeyPatch) -> None:
    async def both() -> None:
        flow = run.loop.step_delivery
        assert flow is not None
        note = {
            **notification_payloads()["child_idle"],
            "display_only": True,
            "text": child_note_prefix("root:1", "note") + "routine step",
        }
        await flow.produce(NotificationInput("child_idle", note))
        await run.notify()

    run.backend.hooks[0] = both
    run.backend.hooks[1] = run.block


WAKE_POLICY_ROWS = {
    "passive routine note cancelled": Row(
        _passive_note_mid_turn, wakes=0, pending=False, cancel=True, restart=True,
    ),
    "passive digest cancelled in provider": Row(
        _passive_digest_cancel_in_provider, wakes=0, pending=False, cancel=True, restart=True,
        turns=(TEXT,),
    ),
    "urgent alongside passive still owes wake": Row(
        _urgent_plus_passive_mid_turn, wakes=1, pending=True, cancel=True, restart=True,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("row", WAKE_POLICY_ROWS.values(), ids=WAKE_POLICY_ROWS.keys())
async def test_wake_policy_preserves_owed_frontend_wake_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: Row,
) -> None:
    run = _Run(tmp_path, list(row.turns), max_turns=row.max_turns)
    try:
        row.arrange(run, monkeypatch)
        errors = await run.turn(cancel=row.cancel)
        await asyncio.sleep(0)
        assert tuple(errors) == row.errors
        assert run.wakes == row.wakes
        assert run.pending is row.pending
        if row.restart:
            await run.loop.close()
            run.store.close()
            run = _Run(tmp_path, [TEXT])
            assert (run.loop.notification_system_message() is not None) is row.pending
            assert run.wakes == 0
        assert run.pending is row.pending
    finally:
        await run.loop.close()
        run.store.close()
