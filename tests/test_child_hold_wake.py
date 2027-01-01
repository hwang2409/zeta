"""A background child that enters a long provider hold is shown once; only an unrecovering hold wakes."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import (
    FakeBackend,
    PerActorFakeBackend,
    ScriptedTurn,
    _public_input_prompt,
)
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from tests.test_accounts_exhaustion import _account_context
from tests.test_anthropic_exhaustion import EXTRA_USAGE_400
from tests.test_rate_limit_hold import _collect
from zeta.accounts import SessionAccountContext
from zeta.accounts.exhaustion import classify_subscription_limit
from zeta.accounts.store import AccountId, AccountStore
from zeta.accounts.usage import UsageSnapshot, UsageWindow, record_usage_snapshot
from zeta.agent.conversation_channel import HoldWake
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import NotificationInput
from zeta.oauth import OAuthTokens
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.providers.anthropic_errors import http_error
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server.control import ServeControl
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.tui.render import render_event

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

LONG_RETRY_AFTER = 524749.0


def _rate_limited(retry_after: float) -> BaseException:
    error = RuntimeError("busy")
    error.status_code = 429
    error.retry_after = retry_after
    error.retryable = True
    return error


def _usage_limit_reached(resets_at: int) -> BaseException:
    error = RuntimeError("The usage limit has been reached")
    error.status_code = 429
    error.response_body = json.dumps(
        {
            "error": {
                "type": "usage_limit_reached",
                "resets_at": resets_at,
                "limit_window_minutes": 10080,
            }
        }
    ).encode()
    # the same classification the codex adapter applies to this 429 body
    error.subscription_limit = classify_subscription_limit(
        "codex", AccountId("codex", "first"), error
    )
    assert error.subscription_limit is not None
    return error


class HeldChildBackend(PerActorFakeBackend):
    """The child's first requests fail; the first hold wait blocks until released.

    A background child's first failure waits for ``parent_idle``: the hold lands after
    the root's start turn, so it stays pending and wakes the frontend (ZETA-592).
    """

    provider = "codex"

    def __init__(
        self,
        failures: list[BaseException],
        *,
        parent_turns: int,
        background: bool = True,
    ) -> None:
        call = ToolCall(
            "background-agent",
            "agent",
            {"prompt": "inspect", "description": "worker", "background": background},
        )
        super().__init__(
            [ScriptedTurn(tool_calls=[call])]
            + [ScriptedTurn([TextContent("noted")])] * (parent_turns - 1),
            {"inspect": [ScriptedTurn([TextContent("child done")])]},
            parent_prompt="start",
            gated_child_prompts=set(),
            parent_waits_for_children=False,
        )
        self.failures = failures
        self.background = background
        self.parent_idle = asyncio.Event()
        self.waits: list[float] = []
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self._completion_wait = self._wait

    async def _wait(self, delay: float) -> None:
        # a fake clock: hold waits return at once, except the first, which the test owns
        self.waits.append(delay)
        if len(self.waits) == 1:
            self.held.set()
            await asyncio.wait_for(self.release.wait(), 10)

    @owned_completion
    async def complete(self, messages, tool_schemas):
        prompt = _public_input_prompt(messages, {*self.parent_prompts, *self.children})
        if prompt == "inspect" and self.failures:
            if self.background:
                await await_or_fail(self.parent_idle.wait(), what="root start turn end")
            raise self.failures.pop(0)
        async for event in PerActorFakeBackend.complete.__wrapped__(
            self, messages, tool_schemas
        ):
            yield event


class HeldTree:
    """A root loop with named codex accounts and one background child in a hold."""

    def __init__(
        self, tmp_path: Path, backend: HeldChildBackend, accounts=_account_context
    ) -> None:
        self.context, self.opened, _first, _second = accounts(tmp_path)
        self.backend = backend
        self.loop = AgentLoop(
            backend, self.opened.store, max_turns=1, skill_catalog=SkillCatalog.empty()
        )
        self.loop.manager = self.context.manager
        self.loop.session_metadata = self.context.metadata
        self.loop.account_context = self.context
        self.loop.tool_registry.account_context = self.context
        self.wakes = 0
        self.loop._background_owner.set_wake_callback(self._woke)
        # The root's background sink: every client (TUI, serve) gets child frames from it.
        self.frames: list[StreamEvent] = []
        self.hold_shown = asyncio.Event()
        self.loop.set_background_event_sink(self._frame)
        self.child_ended: asyncio.Future[object] | None = None

    def _woke(self) -> None:
        self.wakes += 1

    def _frame(self, event: StreamEvent) -> None:
        self.frames.append(event)
        if self.hold_frames():
            self.hold_shown.set()

    def hold_frames(self) -> list[StreamEvent]:
        return [
            event for event in self.frames
            if event.type is StreamEventType.AGENT_NOTIFICATION and event.data.get("kind") == "child_hold"
        ]

    async def start_and_hold(self, *, wait_for_frame: bool = False) -> None:
        await _collect(self.loop.run_turn("start", origin=MessageOrigin.USER))
        self.backend.parent_idle.set()
        self.child_ended = asyncio.ensure_future(
            asyncio.wait_for(self.loop._background_owner.wait(), 10)
        )
        await await_or_fail(self.backend.held.wait(), what="child hold")
        if wait_for_frame:
            await await_or_fail(self.hold_shown.wait(), what="hold frame publication")
        assert not self.child_ended.done(), "the child must hold, not fail"

    def holds(self, *, pending_only: bool = True) -> list[dict[str, object]]:
        return [
            entry.data
            for entry in self.opened.store.agent_notifications(pending_only=pending_only)
            if entry.data.get("kind") == "child_hold"
        ]

    async def child_state(self) -> dict[str, object]:
        status = await self.loop.tool_registry.execute(
            ToolCall("status-call", "agent_status", {})
        )
        return status["structuredContent"]["children"][0]

    async def close(self) -> None:
        # closing the root cancels a still-held child without running out its hold
        await self.loop.close()
        if self.child_ended is not None:
            await asyncio.wait_for(
                asyncio.gather(self.child_ended, return_exceptions=True), 10
            )
        self.opened.store.close()


async def _serve_frames(event: StreamEvent) -> list[tuple[str, dict[str, object]]]:
    control = object.__new__(ServeControl)
    control.runtime = SimpleNamespace(state=None)
    control._protocol_version = lambda: "1.2"
    frames: list[tuple[str, dict[str, object]]] = []

    async def notify(name: object, session_id: str | None, **fields: object) -> bool:
        del session_id
        frames.append((getattr(name, "value", name), fields))
        return True

    control._notify = notify

    control._end_stale_approvals = lambda _session_id: None
    await control._event(event, session_id="session", background=True)
    return frames


@pytest.mark.asyncio
async def test_long_rate_limit_hold_is_shown_once_without_a_root_wake_across_reprobes(
    tmp_path: Path,
) -> None:
    # two 429s: the second probe re-enters the same hold
    backend = HeldChildBackend(
        [_rate_limited(LONG_RETRY_AFTER), _rate_limited(LONG_RETRY_AFTER - 300)],
        parent_turns=2,
    )
    tree = await asyncio.to_thread(HeldTree, tmp_path, backend)

    def seed_usage() -> None:
        now = datetime.now(UTC)
        for name, percent in (("first", 85.0), ("second", 10.0)):
            record_usage_snapshot(
                tree.context.store,
                AccountId("codex", name),
                UsageSnapshot(now, "usage_endpoint", (
                    UsageWindow("primary", percent, 300, now + timedelta(hours=1)),
                )),
                now,
            )

    before = time.time()
    try:
        await asyncio.to_thread(seed_usage)
        preflight = await tree.loop.tool_registry.execute(ToolCall("preflight", "agent_status", {}))
        assert preflight["structuredContent"].get("session_account_status") == [{
            "account": "codex:first", "held": False, "usable_alternatives": 1,
            "cached_used_percent": 85.0,
        }], "status must show cached headroom before any child starts"
        await tree.start_and_hold(wait_for_frame=True)
        assert tree.holds() == [], "a recovering hold is board-only at root: nothing is pending"
        holds = tree.holds(pending_only=False)
        assert len(holds) == 1, "a long hold is recorded once"
        hold = holds[0]
        assert hold["child_category"] == "recovering_hold" and hold["child_disposition"] == "board_only"
        assert tree.wakes == 0, "a board-only hold must not wake the root model"
        assert hold["reason"] == "rate_limit"
        assert hold["provider"] == "codex"
        assert hold["account"] == "codex:first"
        assert hold["retry_after"] == LONG_RETRY_AFTER
        until = datetime.fromisoformat(str(hold["until"])).timestamp()
        assert before + LONG_RETRY_AFTER <= until <= time.time() + LONG_RETRY_AFTER
        assert hold.get("display_only") is None

        call = ToolCall("held-status", "agent_status", {})
        result = await tree.loop.tool_registry.execute(call)
        child = result["structuredContent"]["children"][0]
        assert child["state"] == "running", "a held child is not idle or stalled"
        assert child.get("idle_since") is None
        assert child.get("account_status") == {
            "account": "codex:first", "held": True, "usable_alternatives": 1,
            "cached_used_percent": 85.0,
        }, "holding one account must not look like provider exhaustion"
        status_card = render_event(StreamEvent(
            StreamEventType.TOOL_EXECUTION_END, tool_call=call,
            tool_result=ToolResult(call.id, result["content"][0]["text"],
                                   structured_content=result["structuredContent"]),
        ))
        assert "codex:first held" in _plain(status_card)
        assert "1 other codex account with headroom" in _plain(status_card)
        assert not [
            entry
            for entry in tree.opened.store.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_idle"
        ]

        # clients get the hold card once, from the channel, with no root turn
        delivered = tree.hold_frames()
        assert len(delivered) == 1
        [hold_row] = [
            entry for entry in tree.opened.store.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_hold"
        ]
        assert delivered[0].data["notification_id"] == hold_row.id and delivered[0].row_seq == hold_row.seq
        rendered = _plain(render_event(delivered[0]))
        assert "hold ←" in rendered and "worker" in rendered
        assert f"rate limit until {hold['until']}" in rendered
        assert "1 other codex account with headroom" in rendered
        frames = await _serve_frames(delivered[0])
        assert [name for name, _fields in frames] == ["child_hold"]
        served = frames[0][1]["data"]
        assert {key: served[key] for key in ("reason", "until", "account")} == {
            key: hold[key] for key in ("reason", "until", "account")
        }

        backend.release.set()
        assert tree.child_ended is not None
        await await_or_fail(tree.child_ended, what="held child end")
    finally:
        await tree.close()

    assert len(backend.waits) > 1, "the second probe must re-enter the hold"
    assert len(tree.holds(pending_only=False)) == 1, "a re-probe is the same hold"
    assert len(tree.hold_frames()) == 1, "a re-probe shows no second card"
    assert tree.wakes == 0


@pytest.mark.asyncio
async def test_hold_that_lands_in_the_root_turn_is_shown_once_and_not_delivered(
    tmp_path: Path, monkeypatch
) -> None:
    from zeta.tools.registry import ToolRegistry

    backend = HeldChildBackend([_rate_limited(LONG_RETRY_AFTER)], parent_turns=2)
    backend.parent_idle.set()  # the child may hold at once
    tree = await asyncio.to_thread(HeldTree, tmp_path, backend)
    execute = ToolRegistry.execute

    async def agent_then_hold(self, tool_call, *args, **kwargs):
        result = await execute(self, tool_call, *args, **kwargs)
        if tool_call.name == "agent":
            await await_or_fail(backend.held.wait(), what="child hold")
        return result

    # test-contract: seam keeps the root's start turn open until the child's hold is published
    monkeypatch.setattr(ToolRegistry, "execute", agent_then_hold)
    try:
        events = await await_or_fail(
            _collect(tree.loop.run_turn("start", origin=MessageOrigin.USER)),
            what="root start turn",
        )
        delivered = [
            event
            for event in events
            if event.type is StreamEventType.AGENT_NOTIFICATION
            and event.data.get("kind") == "child_hold"
        ]
        assert delivered == [], "the turn never stages a board-only hold"
        assert tree.holds() == [], "a board-only hold is never pending"
        [hold] = tree.holds(pending_only=False)
        assert hold["child_disposition"] == "board_only"
        assert len(tree.hold_frames()) == 1, "clients still get the hold card once"
        assert tree.wakes == 0, "a board-only hold owes no frontend wake"
    finally:
        backend.release.set()
        await tree.close()


@pytest.mark.asyncio
async def test_boundary_rate_limit_hold_does_not_wake_parent(tmp_path: Path) -> None:
    backend = HeldChildBackend([_rate_limited(900.0)], parent_turns=1)
    tree = await asyncio.to_thread(HeldTree, tmp_path, backend)
    try:
        await tree.start_and_hold()
        assert tree.holds() == []
        backend.release.set()
        assert tree.child_ended is not None
        await await_or_fail(tree.child_ended, what="held child end")
    finally:
        await tree.close()
    assert tree.holds(pending_only=False) == []


@pytest.mark.asyncio
async def test_new_hold_after_response_wakes_again_and_uses_current_pin() -> None:
    published: list[dict[str, object]] = []

    class Channel:
        async def publish_hold(self, **data: object) -> None:
            published.append(data)

    class Pins(dict[str, str]):
        def __init__(self) -> None:
            super().__init__(codex="codex:first")
            self.account = "codex:first"

        def snapshot(self) -> dict[str, str]:
            return {"codex": self.account}

    pins = Pins()
    wake = HoldWake(Channel(), "child", "/child", "worker", pins)
    hold = {
        "kind": "provider_rate_limit_hold",
        "provider": "codex",
        "retry_after": LONG_RETRY_AFTER,
        "until": int(time.time()) + int(LONG_RETRY_AFTER),
    }
    retry = StreamEvent(StreamEventType.RETRY, data=hold)
    assert await wake.observe(retry)
    pins.account = "codex:second"
    assert await wake.observe(retry)
    assert len(published) == 1, "re-probes remain one hold"
    assert not await wake.observe(StreamEvent(StreamEventType.MESSAGE_START))
    assert await wake.observe(retry)
    assert [item["account"] for item in published] == ["codex:first", "codex:second"]


@pytest.mark.asyncio
async def test_foreground_child_abandons_long_hold_at_once(tmp_path: Path) -> None:
    # a foreground caller is blocked on the child; a long hold must not hang it.
    backend = HeldChildBackend(
        [_rate_limited(LONG_RETRY_AFTER)], parent_turns=1, background=False
    )
    tree = await asyncio.to_thread(HeldTree, tmp_path, backend)
    try:
        events = await await_or_fail(
            _collect(tree.loop.run_turn("start", origin=MessageOrigin.USER)),
            what="foreground parent turn",
        )
    finally:
        await tree.close()

    assert backend.waits == [], "a foreground child must not wait out a long hold"
    assert tree.holds(pending_only=False) == [], "a foreground hold never wakes the parent"
    terminal = next(
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END
        and event.tool_call is not None
        and event.tool_call.name == "agent"
    )
    assert terminal.tool_result is not None
    assert terminal.tool_result.is_error, "the abandoned child reports a failed receipt"
    text = terminal.tool_result.content
    assert "foreground child not run" in text
    assert "held by a rate limit" in text
    assert "codex" in text


@pytest.mark.asyncio
async def test_subscription_limit_days_away_with_known_reset_is_board_only(tmp_path: Path) -> None:
    resets_at = int(time.time()) + 3 * 86400
    backend = HeldChildBackend([_usage_limit_reached(resets_at)], parent_turns=1)
    tree = await asyncio.to_thread(HeldTree, tmp_path, backend)
    try:
        await tree.start_and_hold(wait_for_frame=True)
        # A known reset recovers by itself: the board shows it, the root model is not woken.
        assert tree.holds() == []
        holds = tree.holds(pending_only=False)
        assert len(holds) == 1, "a subscription hold days away is recorded once"
        hold = holds[0]
        assert hold["child_category"] == "recovering_hold" and hold["child_disposition"] == "board_only"
        assert len(tree.hold_frames()) == 1 and tree.wakes == 0
        assert hold["reason"] == "subscription_limit"
        assert hold["account"] == "codex:first"
        assert hold["until"] == datetime.fromtimestamp(resets_at, UTC).isoformat()
        assert "subscription limit" in str(hold["text"])
        assert "as of " in str(hold["text"])
        # a built-in preset names no profile model, so it stays held and says why
        assert hold["provider_switch"]["reason"] == "no_fallback_model"
        assert "No provider switch: the general profile names no model" in str(hold["text"])
        assert "0 other codex accounts with headroom" in str(hold["text"])
        child = await tree.child_state()
        assert child["state"] == "running"
        assert child["account_status"]["usable_alternatives"] == 0
    finally:
        # the reset is days away; closing the tree cancels the held child
        await tree.close()


class AnthropicHeldChildBackend(HeldChildBackend):
    provider = "anthropic"


def _anthropic_accounts(tmp_path: Path):
    home = tmp_path / "home"
    advance(home, expected_epoch=0)
    first = AccountId("anthropic", "first")
    second = AccountId("anthropic", "second")
    for account in (first, second):
        named_account_credentials(home, "anthropic", account.name).save(
            OAuthTokens(f"token-{account.name}", "refresh", 4_000_000_000)
        )
    AccountStore(home).set_default(first)
    manager = SessionManager(home)
    opened = manager.create(provider="anthropic", model="claude-opus-5-5", cwd=tmp_path)
    return SessionAccountContext.load(home, manager, opened.metadata), opened, first, second


@pytest.mark.asyncio
async def test_extra_usage_hold_wakes_parent_once_across_reprobes(
    tmp_path: Path,
) -> None:
    # the extra-usage 400 holds only one 300 s probe, and every probe repeats it
    status, headers, body = EXTRA_USAGE_400
    first = AccountId("anthropic", "first")
    backend = AnthropicHeldChildBackend(
        [http_error(status, body, headers, account=first) for _ in range(2)],
        parent_turns=1,
    )
    tree = await asyncio.to_thread(HeldTree, tmp_path, backend, _anthropic_accounts)
    try:
        await tree.start_and_hold()
        holds = tree.holds()
        assert len(holds) == 1, "a subscription hold must wake the parent, however short"
        assert holds[0]["reason"] == "subscription_limit"
        assert holds[0]["account"] == "anthropic:first"
        backend.release.set()
        assert tree.child_ended is not None
        await await_or_fail(tree.child_ended, what="held child end")
    finally:
        await tree.close()

    assert len(backend.waits) > 1, "the second probe must re-enter the hold"
    assert len(tree.holds(pending_only=False)) == 1, "a re-probe is the same hold"


@pytest.mark.asyncio
async def test_hold_wake_survives_parent_resume_and_is_delivered_once(
    tmp_path: Path,
) -> None:
    store = await asyncio.to_thread(ConversationStore, tmp_path)
    session_id = store.session_id
    store._commit_delivery_input(
        NotificationInput("child_hold", notification_payloads()["child_hold"])
    )
    store.close()

    # the parent restarted before its next step: the resumed session still wakes
    resumed = await asyncio.to_thread(
        ConversationStore, tmp_path, session_id=session_id
    )
    backend = FakeBackend([ScriptedTurn([TextContent("noted")])])
    loop = AgentLoop(backend, resumed, skill_catalog=SkillCatalog.empty())
    try:
        assert [entry.data["kind"] for entry in resumed.agent_notifications()] == [
            "child_hold"
        ]
        events = await await_or_fail(
            _collect(loop.run_notification_turn()), what="resumed wake turn"
        )
    finally:
        await loop.close()
        resumed.close()
    assert [
        event.data.get("kind")
        for event in events
        if event.type is StreamEventType.AGENT_NOTIFICATION
    ] == ["child_hold"]

    again = await asyncio.to_thread(ConversationStore, tmp_path, session_id=session_id)
    try:
        assert again.agent_notifications() == [], "a delivered hold is not sent again"
    finally:
        again.close()


def _plain(renderable: object) -> str:
    from rich.console import Console

    console = Console(width=160, record=True, color_system=None)
    console.print(renderable)
    return console.export_text()


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize(('background', 'cancel'), [(True, False), (False, False), (True, True)])
async def test_child_hold_and_terminal_at_receiver(tmp_path: Path, monkeypatch, background, cancel) -> None:
    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.agent import background_lifecycle
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.reader import iter_operations
    from zeta.telemetry.recorder import ObservationRecorder

    observe = HoldWake.observe
    child_terminal = background_lifecycle.child_terminal

    def drain_facts():
        _WRITER.submit(lambda: None).result(hang_guard())

    async def observe_and_drain(wake, event):
        held = await observe(wake, event)
        if held:
            await asyncio.to_thread(drain_facts)
        return held

    def drain_and_record_terminal(recorder, child_id, state, turns):
        # The resumed probe and turn can fill the bounded dispatcher. Fence
        # before the offer: draining after child exit can't recover a dropped fact.
        drain_facts()
        child_terminal(recorder, child_id, state, turns)

    # test-contract: drain preceding facts at the real hold and terminal taps.
    # Keep both taps, bounded admission, and receiver commits intact.
    monkeypatch.setattr(HoldWake, 'observe', observe_and_drain)
    monkeypatch.setattr(background_lifecycle, 'child_terminal', drain_and_record_terminal)

    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')
        backend = HeldChildBackend([_rate_limited(LONG_RETRY_AFTER)], parent_turns=1, background=background)
        tree = await asyncio.to_thread(HeldTree, tmp_path, backend, lambda cwd: _account_context(cwd, home=env.home))
        try:
            recorder = ObservationRecorder.capture(env.home, tree.opened.store.session_id)
            assert recorder is not None
            tree.loop.capture_recorder = recorder
            if background:
                await tree.start_and_hold(wait_for_frame=True)
                state = await tree.child_state()
                assert state['state'] == 'running'
                if cancel:
                    response = await tree.loop.tool_registry.execute(
                        ToolCall('cancel-held-child', 'agent_cancel', {'handle': state['handle']})
                    )
                    assert not response.get('isError'), response
                else:
                    backend.release.set()
                assert tree.child_ended is not None
                await await_or_fail(tree.child_ended, what='held child terminal')
                status = await tree.loop.tool_registry.execute(ToolCall('status-after-hold', 'agent_status', {}))
                child, = status['structuredContent']['recent_terminal']
                assert child['handle'] == state['handle']
                assert child['state'] == ('canceled' if cancel else 'completed')
            else:
                events = await await_or_fail(
                    _collect(tree.loop.run_turn('start', origin=MessageOrigin.USER)),
                    what='foreground parent turn',
                )
                assert any(event.tool_result and event.tool_result.is_error
                           and 'foreground child not run' in event.tool_result.content for event in events)
                assert not backend.waits
            await asyncio.to_thread(drain_facts)
            rows = [row for row in iter_operations(env.home, recorder.owner) if row['operation_kind'] == 'child']
            trigger = 'hold' if background else 'hold_outwaited'
            holds = [row for row in rows if any(record['subtype'] == trigger for record in row['records'])]
            assert holds, [(row['terminal_kind'], [record['subtype'] for record in row['records']]) for row in rows]
            held, = holds
            terminals = [row for row in rows if any(record['scalar'].get('count') is not None for record in row['records'])]
            assert len(terminals) == 1, rows
            terminal, = terminals
            assert held['terminal_kind'] == 'success'
            assert terminal['terminal_kind'] == ('cancelled' if cancel else 'success' if background else 'failed')
            assert terminal['records'][-1]['scalar']['count'] == int(background and not cancel)
            held_link, = [record['scalar']['identity'] for record in held['records'] if record['record_kind'] == 'link' and record['subtype'] == 'child']
            terminal_link, = [record['scalar']['identity'] for record in terminal['records'] if record['record_kind'] == 'link' and record['subtype'] == 'child']
            assert held_link == terminal_link
        finally:
            backend.release.set()
            await tree.close()
