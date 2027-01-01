"""A Codex subscription limit holds the turn until reset, a re-login, or a user account switch."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from tests.support.branch_reads import branch_messages
from tests.support.credentials import named_account_credentials
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail
from tests.test_accounts import _codex_hello_sse
from tests.test_accounts_exhaustion import _account_context, _codex_token
from tests.test_rate_limit_hold import _collect, _serve_mapping
from zeta.accounts import AccountUsage
from zeta.accounts.session import SessionAccountContext
from zeta.accounts.usage import UsageSnapshot, UsageWindow
from zeta.oauth import OAuthTokens
from zeta.protocol.types import MessageOrigin, MessageRole, StreamEventType
from zeta.providers.codex import CodexBackend
from zeta.providers.rate_limit_hold import rate_limit_hold_text
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.render import render_event

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

RESETS_AT = int(time.time()) + 3 * 86400
HOLD_TEXT = re.compile(
    r"^codex:first subscription limit until \w{3} \d\d \d\d:\d\d; "
    r"log in to resume$"
)


def _usage_limit_reached(request: httpx.Request) -> httpx.Response:
    # the verified Codex Responses shape that classify_subscription_limit accepts
    return httpx.Response(
        429,
        json={
            "error": {
                "type": "usage_limit_reached",
                "message": "The usage limit has been reached",
                "resets_at": RESETS_AT,
                "limit_window_minutes": 10080,
            }
        },
        request=request,
    )


RATE_RETRY_AFTER = 600


def _rate_limited(request: httpx.Request) -> httpx.Response:
    # an ordinary rate limit: a long Retry-After, not a subscription exhaustion
    return httpx.Response(
        429,
        headers={"retry-after": str(RATE_RETRY_AFTER)},
        json={"error": {"type": "rate_limit_exceeded", "message": "Rate limit reached"}},
        request=request,
    )


class _Held:
    """Two codex accounts; the first answers ``limit_response`` (a subscription limit until RESETS_AT)."""

    def __init__(self, tmp_path: Path) -> None:
        self.context, self.opened, self.first, self.second = _account_context(tmp_path)
        now = datetime.now(UTC)
        # one fresh alternative: root failover (when wired) moves to it
        AccountUsage(self.context.store)._write(
            self.second,
            UsageSnapshot(
                now,
                "usage_endpoint",
                (UsageWindow("primary", 25, 10_080, now + timedelta(days=1)),),
            ),
            now,
            None,
            "succeeded",
            finished=now,
        )
        self.requests: list[httpx.Request] = []
        self.arrived: dict[int, asyncio.Event] = {}
        self.limited = True
        self.limit_response = _usage_limit_reached
        self.waits: list[float] = []
        # set: a request on the second account waits here, so it emits nothing
        self.second_gate: asyncio.Event | None = None
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        self.backends = {
            account: CodexBackend(
                client=self.client,
                token_store=named_account_credentials(
                    self.context.home, "codex", account.name
                ),
                base_url="https://test.invalid/codex/responses",
            )
            for account in (self.first, self.second)
        }
        self.loop = AgentLoop(
            self.backends[self.first],
            self.opened.store,
            skill_catalog=SkillCatalog.empty(),
        )
        self.loop.manager = self.context.manager
        self.loop.session_metadata = self.context.metadata
        self.loop.account_context = self.context

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.arrived.setdefault(len(self.requests), asyncio.Event()).set()
        if self.second_gate is not None and request.headers["authorization"] == f"Bearer {_codex_token('second')}":
            # test-contract: seam only the test's cancel ends this request
            await self.second_gate.wait()
        if self.limited and request.headers["authorization"] == f"Bearer {_codex_token('first')}":
            return self.limit_response(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_codex_hello_sse(),
            request=request,
        )

    async def request_number(self, count: int) -> None:
        await await_or_fail(
            self.arrived.setdefault(count, asyncio.Event()).wait(), timeout=10, what=f"provider request {count}"
        )

    def tokens(self) -> list[str]:
        return [request.headers["authorization"] for request in self.requests]

    def on_wait(self, wait) -> None:
        for backend in self.backends.values():
            backend._completion_wait = wait

    async def switch_to_second(self) -> None:
        await self.context.switch_active(
            self.loop,
            self.second,
            boundary=self.opened.store.active_branch_head_sequence(),
            provider="codex",
            build_backend=lambda account: self.backends[account],
        )

    async def close(self) -> None:
        await self.loop.close()
        await self.client.aclose()
        self.opened.store.close()


@pytest.mark.asyncio
async def test_subscription_limit_hold_without_failover_ends_at_a_user_switch(
    tmp_path: Path,
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)

    async def user_switches_after_three_polls(delay: float) -> None:
        held.waits.append(delay)
        # a bare loop has no root failover: one alternative exists, yet only the user's switch uses it
        assert held.tokens() == [f"Bearer {_codex_token('first')}"]
        if len(held.waits) == 3:
            await held.switch_to_second()

    held.on_wait(user_switches_after_three_polls)
    try:
        events = await await_or_fail(
            _collect(held.loop.run_turn("hello", origin=MessageOrigin.USER)),
            what="held turn",
        )
    finally:
        await held.close()

    errors = [event.error for event in events if event.type is StreamEventType.ERROR]
    assert errors == [], "a subscription limit must hold the turn, not end it"
    retries = [event for event in events if event.type is StreamEventType.RETRY]
    assert [event.data.get("kind") for event in retries] == ["provider_rate_limit_hold"]
    hold = retries[0].data
    assert hold["limit"] == "subscription"
    assert hold["account"] == "codex:first"
    assert hold["until"] == RESETS_AT
    assert HOLD_TEXT.match(hold["text"]), hold["text"]
    # the TUI, serve, and child progress (agent_status) show the same hold
    assert render_event(retries[0]).plain == hold["text"]
    frames = await _serve_mapping(retries[0])
    assert [name for name, _fields in frames] == ["retry"]
    served = frames[0][1].get("data", frames[0][1])
    assert {key: served[key] for key in ("kind", "limit", "account", "until", "text")} == {
        key: hold[key] for key in ("kind", "limit", "account", "until", "text")
    }
    assert hold["text"] == f"codex:first {rate_limit_hold_text(hold)}"
    assert held.waits == [5, 5, 5], "the hold polls credentials and never probes before reset"
    limit = next(event for event in events if event.type is StreamEventType.ACCOUNT_LIMIT)
    assert limit.data["account"] == "codex:first"
    assert events.index(retries[0]) < events.index(limit)
    assert held.tokens() == [
        f"Bearer {_codex_token('first')}",
        f"Bearer {_codex_token('second')}",
    ]
    assert held.loop.backend is held.backends[held.second]
    assert any(event.delta == "hello" for event in events)


@pytest.mark.asyncio
async def test_one_shot_root_ends_at_a_subscription_limit_instead_of_holding(tmp_path: Path) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    held.loop.one_shot = True

    async def switch_at_the_first_poll(delay: float) -> None:
        # a hold would wait here until reset; the switch only keeps a regression from hanging the test
        held.waits.append(delay)
        await held.switch_to_second()

    held.on_wait(switch_at_the_first_poll)
    try:
        events = await await_or_fail(
            _collect(held.loop.run_turn("hello", origin=MessageOrigin.USER)),
            what="one-shot turn",
        )
    finally:
        await held.close()

    errors = [event.error.code for event in events if event.type is StreamEventType.ERROR]
    assert errors == ["subscription_limit"], "headless -p has no user to log in: the limit ends the turn"
    assert held.waits == [], "a one-shot root never waits for the reset"
    assert held.tokens() == [f"Bearer {_codex_token('first')}"]
    assert [event.data["account"] for event in events if event.type is StreamEventType.ACCOUNT_LIMIT] == ["codex:first"]


@pytest.mark.asyncio
async def test_relogin_wakes_subscription_hold_and_probes(tmp_path: Path) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    relogin = _codex_token("relogin")

    async def relogin_during_hold(delay: float) -> None:
        held.waits.append(delay)
        if len(held.waits) == 1:
            await asyncio.to_thread(
                named_account_credentials(held.context.home, "codex", "first").save,
                OAuthTokens(relogin, "refresh", 4_000_000_000),
            )

    held.on_wait(relogin_during_hold)
    try:
        events = await await_or_fail(
            _collect(held.loop.run_turn("hello", origin=MessageOrigin.USER)),
            what="held turn",
        )
    finally:
        await held.close()

    assert not any(event.type is StreamEventType.ERROR for event in events)
    assert held.waits == [5], "a re-login must wake the hold at the next poll"
    assert held.tokens() == [f"Bearer {_codex_token('first')}", f"Bearer {relogin}"]
    assert held.loop.backend is held.backends[held.first]
    assert any(event.delta == "hello" for event in events)


@pytest.mark.asyncio
async def test_cancel_during_subscription_hold_ends_turn_at_once(tmp_path: Path) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    holding = asyncio.Event()

    async def wait_forever(delay: float) -> None:
        held.waits.append(delay)
        holding.set()
        # only the test's cancel ends this wait
        await asyncio.wait_for(asyncio.Event().wait(), 3600)

    held.on_wait(wait_forever)
    turn = asyncio.ensure_future(
        _collect(held.loop.run_turn("hello", origin=MessageOrigin.USER))
    )
    try:
        await await_or_fail(holding.wait(), what="subscription hold")
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(turn, what="cancelled held turn")
    finally:
        turn.cancel()
        await held.close()

    assert held.waits == [5]
    assert held.tokens() == [f"Bearer {_codex_token('first')}"]


def _held_records(held: _Held) -> list:
    return [
        message for message in branch_messages(held.opened.store)
        if message.role is MessageRole.ASSISTANT and message.metadata.get("turn_failed") is True
    ]


async def _cancel_in_hold(held: _Held, *, probes: int = 0) -> None:
    """Run a turn whose hold wait returns ``probes`` times (each a re-failing probe), then cancel it."""
    holding = asyncio.Event()

    async def probe_then_wait(delay: float) -> None:
        held.waits.append(delay)
        if len(held.waits) <= probes:
            return
        holding.set()
        # test-contract: seam only the test's cancel ends this wait
        await asyncio.Event().wait()

    held.on_wait(probe_then_wait)
    turn = asyncio.ensure_future(_collect(held.loop.run_turn("hello", origin=MessageOrigin.USER)))
    try:
        await await_or_fail(holding.wait(), what="subscription hold")
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(turn, what="cancelled held turn")
    finally:
        turn.cancel()


@pytest.mark.asyncio
async def test_cancel_during_subscription_hold_records_the_held_attempt(tmp_path: Path) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    try:
        await _cancel_in_hold(held)
        messages = branch_messages(held.opened.store)
    finally:
        await held.close()

    last = messages[-1]
    assert last.role is MessageRole.ASSISTANT, "a held attempt the user stops must leave a record"
    assert last.content == []
    assert last.metadata["turn_failed"] is True
    error = last.metadata["turn_error"]
    assert {key: error[key] for key in ("code", "status_code", "provider_error")} == {
        "code": "subscription_limit", "status_code": 429, "provider_error": True,
    }
    assert error["message"].startswith("codex:first · 1 held attempt, "), error["message"]
    assert "stopped during the hold" in error["message"]
    assert "usage_limit_reached" in error["message"], "the record keeps the provider's own error"
    assert len(error["message"]) <= 400


@pytest.mark.asyncio
async def test_repeated_probes_make_one_bounded_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # test-contract: seam one poll covers the whole hold, so each returned wait is one probe
    monkeypatch.setattr("zeta.providers.completion.RATE_LIMIT_CREDENTIAL_POLL_SECONDS", 10.0**9)
    held = await asyncio.to_thread(_Held, tmp_path)
    try:
        await _cancel_in_hold(held, probes=50)
        records = _held_records(held)
    finally:
        await held.close()

    assert len(held.requests) == 51
    assert len(records) == 1, "one record per hold episode, not one per probe"
    error = records[0].metadata["turn_error"]
    assert error["message"].startswith("codex:first · 51 held attempts, "), error["message"]
    assert len(error["message"]) <= 400
    holds = [record for record in records[0].metadata["provider_retries"] if record.get("reason") == "subscription_limit"]
    assert len(holds) == 1, "repeated hold probes must not grow the stored row"
    assert len(json.dumps(records[0].to_dict())) < 4096


@pytest.mark.parametrize("cancel_after_switch", [False, True])
@pytest.mark.asyncio
async def test_account_switch_during_hold_records_the_old_account(
    tmp_path: Path, cancel_after_switch: bool
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    if cancel_after_switch:
        held.second_gate = asyncio.Event()

    async def user_switches(delay: float) -> None:
        held.waits.append(delay)
        await held.switch_to_second()

    held.on_wait(user_switches)
    try:
        turn = asyncio.ensure_future(_collect(held.loop.run_turn("hello", origin=MessageOrigin.USER)))
        try:
            if cancel_after_switch:
                # a stop after the switch must add no second row; the new
                # account's request has its own retry budget
                await held.request_number(2)
                turn.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(turn, what="cancelled turn after switch")
            else:
                await await_or_fail(turn, what="switched turn")
        finally:
            turn.cancel()
        messages = branch_messages(held.opened.store)
    finally:
        await held.close()

    failed = [message for message in messages if message.metadata.get("turn_failed") is True]
    assert len(failed) == 1, "exactly one record for the switched-away account"
    error = failed[0].metadata["turn_error"]
    assert error["code"] == "subscription_limit"
    assert error["message"].startswith("codex:first · 1 held attempt, "), error["message"]
    assert "account switched during the hold" in error["message"]
    if not cancel_after_switch:
        assert messages[-1].role is MessageRole.ASSISTANT
        assert messages.index(failed[0]) < len(messages) - 1, "the record comes before the reply"


@pytest.mark.asyncio
async def test_switch_at_the_hold_event_sends_the_next_request_without_a_poll_wait(tmp_path: Path) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    waits_before_second: list[float] | None = None

    async def record_wait(delay: float) -> None:
        held.waits.append(delay)

    held.on_wait(record_wait)
    try:
        async for event in held.loop.run_turn("hello", origin=MessageOrigin.USER):
            if event.type is StreamEventType.RETRY and event.data.get("kind") == "provider_rate_limit_hold":
                # a child channel switches inline while the producer waits at this yield
                await held.switch_to_second()
            if waits_before_second is None and len(held.requests) >= 2:
                waits_before_second = list(held.waits)
    finally:
        await held.close()

    assert held.tokens() == [f"Bearer {_codex_token('first')}", f"Bearer {_codex_token('second')}"]
    assert waits_before_second == [], "a switch made at the hold event must not wait a poll step first"


PROBE_SECONDS = 0.02
SETTLE_SECONDS = 5 * PROBE_SECONDS


class HeldClock:
    """A fake wall clock for the notification gate; ``reset`` also lets the provider serve again."""

    def __init__(self, held: _Held, monkeypatch: pytest.MonkeyPatch) -> None:
        self.held = held
        self.offset = timedelta()
        self.entered = asyncio.Event()
        # test-contract: seam the release timer reads this wall clock; a test cannot wait days for a reset
        monkeypatch.setattr("zeta.agent.notifications._now", self.now, raising=False)
        # test-contract: seam a real probe period is minutes; the test checks the release in milliseconds
        monkeypatch.setattr(
            "zeta.agent.notifications.RATE_LIMIT_PROBE_SECONDS", PROBE_SECONDS, raising=False
        )

        async def hold_forever(delay: float) -> None:
            held.waits.append(delay)
            self.entered.set()
            # test-contract: seam a held turn waits here until the test cancels it
            await asyncio.Event().wait()

        held.on_wait(hold_forever)

    def now(self) -> datetime:
        return datetime.now(UTC) + self.offset

    def reset(self) -> None:
        self.held.limited = False
        self.offset = datetime.fromtimestamp(RESETS_AT, UTC) + timedelta(days=1) - datetime.now(UTC)


def seed_notification(held: _Held, child: str = "child") -> None:
    seed_completion(
        held.opened.store, child, child_session_path=f"/tmp/{child}", description=child,
        status="completed", text="done",
    )


async def settle() -> None:
    # test-contract: latency five probe periods prove that nothing more happens
    await asyncio.sleep(SETTLE_SECONDS)


async def first_of(turn: asyncio.Future[object], entered: asyncio.Event) -> str:
    """Which comes first: the turn ends, or it enters a subscription hold."""
    # test-contract: seam the race below bounds this wait with a 10 s guard
    hold = asyncio.ensure_future(entered.wait())
    try:
        done, _ = await await_or_fail(
            asyncio.wait([turn, hold], return_when=asyncio.FIRST_COMPLETED), timeout=10, what="turn end or hold"
        )
    finally:
        hold.cancel()
    return "end" if turn in done else "hold"


async def cancel(turn: asyncio.Future[object]) -> None:
    turn.cancel()
    await await_or_fail(asyncio.gather(turn, return_exceptions=True), timeout=10, what="cancel turn")


@pytest.mark.asyncio
async def test_root_wake_ends_on_limit_and_arms_its_own_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    clock = HeldClock(held, monkeypatch)
    woke = asyncio.Event()
    wakes = 0

    def wake() -> None:
        nonlocal wakes
        wakes += 1
        woke.set()

    turn: asyncio.Future[object] | None = None
    try:
        seed_notification(held)
        assert held.loop.notification_system_message() is not None
        held.loop.set_background_wake_callback(wake)
        turn = asyncio.ensure_future(_collect(held.loop.run_notification_turn()))
        assert await first_of(turn, clock.entered) == "end", "a root wake must end on the limit, not hold"
        events = turn.result()
        errors = [event.error for event in events if event.type is StreamEventType.ERROR]
        assert [error.code for error in errors] == ["subscription_limit"]
        assert any(event.type is StreamEventType.ACCOUNT_LIMIT for event in events)
        assert not [
            event for event in events
            if event.type is StreamEventType.RETRY and event.data.get("kind") == "provider_rate_limit_hold"
        ]
        await settle()
        assert wakes == 0, "nothing may wake the notification before the reset"
        clock.reset()
        await await_or_fail(woke.wait(), timeout=10, what="release wake")
        await settle()
        assert wakes == 1
        assert held.loop.schedule_notification_turn() is True
        assert len(held.requests) == 1
    finally:
        if turn is not None:
            await cancel(turn)
        await held.close()


@pytest.mark.asyncio
async def test_success_on_held_account_releases_gate_before_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    clock = HeldClock(held, monkeypatch)
    turn: asyncio.Future[object] | None = None
    try:
        seed_notification(held)
        assert held.loop.notification_system_message() is not None
        turn = asyncio.ensure_future(_collect(held.loop.run_notification_turn()))
        assert await first_of(turn, clock.entered) == "end", "a root wake must end on the limit, not hold"
        assert held.loop.schedule_notification_turn() is False, "the held account gates the notification"
        held.limited = False
        events = await await_or_fail(
            _collect(held.loop.run_turn("hi", origin=MessageOrigin.USER)), timeout=10, what="user turn"
        )
        assert any(event.type is StreamEventType.MESSAGE_END for event in events)
        seed_notification(held, "child-2")
        assert held.loop.schedule_notification_turn() is True, "a success on the account releases the gate"
    finally:
        if turn is not None:
            await cancel(turn)
        await held.close()


@pytest.mark.asyncio
async def test_root_wake_ends_on_rate_limit_and_arms_release_at_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    held.limit_response = _rate_limited
    clock = HeldClock(held, monkeypatch)
    woke = asyncio.Event()
    wakes = 0

    def wake() -> None:
        nonlocal wakes
        wakes += 1
        woke.set()

    turn: asyncio.Future[object] | None = None
    try:
        seed_notification(held)
        assert held.loop.notification_system_message() is not None
        held.loop.set_background_wake_callback(wake)
        turn = asyncio.ensure_future(_collect(held.loop.run_notification_turn()))
        assert await first_of(turn, clock.entered) == "end", "a root wake must end on a long rate limit, not hold"
        errors = [event.error for event in turn.result() if event.type is StreamEventType.ERROR]
        assert [error.status_code for error in errors] == [429]
        assert errors[0].provider_error is True
        assert re.fullmatch(r"codex:first is rate-limited; retry after (\w{3} \d\d )?\d\d:\d\d", errors[0].message)
        assert not any(event.type is StreamEventType.ACCOUNT_LIMIT for event in turn.result())
        await settle()
        assert wakes == 0, "nothing may wake the notification before the Retry-After"
        clock.offset = timedelta(seconds=RATE_RETRY_AFTER + 60)
        held.limited = False
        await await_or_fail(woke.wait(), timeout=10, what="release wake")
        await settle()
        assert wakes == 1
        assert held.loop.schedule_notification_turn() is True
        assert len(held.requests) == 1
    finally:
        if turn is not None:
            await cancel(turn)
        await held.close()


@pytest.mark.asyncio
async def test_unrecordable_rate_limited_wake_holds_in_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await asyncio.to_thread(_Held, tmp_path)
    held.limit_response = _rate_limited
    clock = HeldClock(held, monkeypatch)
    # a session with no account pin: the gate could not hold this account
    metadata = copy.copy(held.context.metadata)
    metadata.selected_accounts = {}
    held.loop.account_context = SessionAccountContext.load(held.context.home, held.context.manager, metadata)
    turn: asyncio.Future[object] | None = None
    try:
        seed_notification(held)
        assert held.loop.notification_system_message() is not None
        turn = asyncio.ensure_future(_collect(held.loop.run_notification_turn()))
        assert await first_of(turn, clock.entered) == "hold", "a rate limit the gate cannot hold keeps the in-turn hold"
        assert len(held.requests) == 1
    finally:
        if turn is not None:
            await cancel(turn)
        await held.close()
