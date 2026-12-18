"""Anthropic account exhaustion holds the turn like the Codex subscription limit (F073)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console
from rich.text import Text

from tests.support.branch_reads import branch_messages
from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail, owned_app
from tests.test_anthropic import SSE
from tests.test_rate_limit_hold import _collect
from zeta.accounts import AccountId, AccountStore, SessionAccountContext
from zeta.accounts.exhaustion import classify_subscription_limit
from zeta.accounts.usage import read_usage
from zeta.core.session import SessionManager
from zeta.oauth import OAuthTokens
from zeta.protocol.types import ErrorInfo, MessageOrigin, MessageRole, StreamEventType
from zeta.providers.anthropic import AnthropicBackend
from zeta.providers.anthropic_errors import http_error
from zeta.providers.completion import CompletionRetryBudget
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop._completion import subscription_limit_failure
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.tui.app import TUIApp
from zeta.tui.render import render_event

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

FIXTURES = Path(__file__).parent / "fixtures/usage"
ACCOUNT = AccountId("anthropic", "first")
EXTRA_USAGE = (
    "Third-party apps now draw from your extra usage, not your plan limits. "
    "Add more at claude.ai/settings/usage and keep going."
)


def _recorded(name: str) -> tuple[int, dict[str, str], bytes]:
    payload = json.loads((FIXTURES / name).read_text())
    meta = payload.pop("_fixture")
    return meta["http_status"], meta["headers"], json.dumps(payload).encode()


RATE_LIMIT_429 = _recorded("anthropic_messages_429_rate_limit_error.json")
EXTRA_USAGE_400 = _recorded("anthropic_messages_400_extra_usage.json")
OUT_OF_EXTRA_USAGE_400 = _recorded("anthropic_messages_400_out_of_extra_usage.json")
OUT_OF_EXTRA_USAGE = (
    "You're out of extra usage. Add more at claude.ai/settings/usage and keep going."
)


def _unified_429(claim: str, reset_in: float) -> tuple[int, dict[str, str], bytes]:
    """A spent plan window: no Retry-After, only the unified limiter headers.

    No real 5-hour or per-model 429 was recorded, so these cases use only the
    header names and values of the Claude Code client, never guessed body text.
    """

    status, _headers, body = RATE_LIMIT_429
    return status, {
        "anthropic-ratelimit-unified-status": "rejected",
        "anthropic-ratelimit-unified-reset": str(int(time.time() + reset_in)),
        "anthropic-ratelimit-unified-representative-claim": claim,
    }, body


# (claim, reset_in) pairs: the reset is computed when a test runs, never at import,
# so no case depends on the time since collection. The opus reset is under five
# hours, so only the claim, not the remaining time, can give the seven-day window.
FIVE_HOUR = ("five_hour", 2 * 3600)
OPUS_WEEK = ("seven_day_opus", 20 * 60)
SONNET_WEEK = ("seven_day_sonnet", 3 * 24 * 3600)


def _error(recorded: tuple[int, dict[str, str], bytes]):
    status, headers, body = recorded
    return http_error(status, body, headers)


def test_recorded_long_retry_after_429_is_account_exhaustion() -> None:
    before = datetime.now(UTC)
    limit = classify_subscription_limit("anthropic", ACCOUNT, _error(RATE_LIMIT_429))
    assert limit is not None, "a 2.5-day Retry-After 429 is an exhausted account"
    assert limit.account == ACCOUNT
    assert before + timedelta(seconds=213277) <= limit.resets_at
    assert limit.resets_at <= datetime.now(UTC) + timedelta(seconds=213277)
    # only the seven-day window can reset more than five hours out
    assert limit.window_minutes == 7 * 24 * 60


def test_recorded_extra_usage_400_is_account_exhaustion() -> None:
    before = datetime.now(UTC)
    limit = classify_subscription_limit("anthropic", ACCOUNT, _error(EXTRA_USAGE_400))
    assert limit is not None, "the extra-usage 400 is an exhausted account"
    # no reset time: hold for one bounded probe, like a long rate-limit hold
    assert limit.resets_at is None, "the provider gave no reset; the probe is not one"
    assert before + timedelta(seconds=300) <= limit.hold_until
    assert limit.hold_until <= datetime.now(UTC) + timedelta(seconds=300)
    assert limit.detail == EXTRA_USAGE


def test_recorded_out_of_extra_usage_400_is_account_exhaustion() -> None:
    before = datetime.now(UTC)
    limit = classify_subscription_limit(
        "anthropic", ACCOUNT, _error(OUT_OF_EXTRA_USAGE_400)
    )
    assert limit is not None, "the out-of-extra-usage 400 is an exhausted account"
    assert limit.resets_at is None, "the provider gave no reset; the probe is not one"
    assert before + timedelta(seconds=300) <= limit.hold_until
    assert limit.hold_until <= datetime.now(UTC) + timedelta(seconds=300)
    assert limit.detail == OUT_OF_EXTRA_USAGE


@pytest.mark.parametrize(
    ("recorded", "detail"),
    [(EXTRA_USAGE_400, EXTRA_USAGE), (OUT_OF_EXTRA_USAGE_400, OUT_OF_EXTRA_USAGE)],
    ids=["extra-usage", "out-of-extra-usage"],
)
def test_extra_usage_400_without_overage_reset_has_no_known_reset(
    recorded: tuple[int, dict[str, str], bytes], detail: str
) -> None:
    limit = classify_subscription_limit("anthropic", ACCOUNT, _error(recorded))
    assert limit is not None
    event = limit.recovery_event(frozen=False, alternatives=())
    assert event.get("reset_known") is False, "a probe time must not read as a reset"
    assert event.get("detail") == detail, "the provider's fix hint reaches the client"
    # old clients still get a string: the next check time
    assert event["resets_at"] == limit.hold_until.isoformat().replace("+00:00", "Z")
    assert isinstance(event["reset_local"], str)


def test_extra_usage_detail_is_one_capped_printable_line() -> None:
    message = (
        "You're out of extra usage.\n\tAdd more at claude.ai/settings/usage\x07 and keep going. "
        + "x" * 400
    )
    body = json.dumps(
        {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    ).encode()
    limit = classify_subscription_limit("anthropic", ACCOUNT, http_error(400, body, {}))
    assert limit is not None
    event = limit.recovery_event(frozen=False, alternatives=())
    detail = event.get("detail")
    assert isinstance(detail, str), "a long multi-line hint is still sent"
    assert detail.startswith(
        "You're out of extra usage. Add more at claude.ai/settings/usage and keep going. x"
    ), detail
    assert len(detail) <= 300 and detail.isprintable()


def test_extra_usage_400_takes_the_limiter_overage_reset() -> None:
    status, _headers, body = OUT_OF_EXTRA_USAGE_400
    reset = int(time.time()) + 3 * 24 * 3600
    error = http_error(
        status, body, {"Anthropic-Ratelimit-Unified-Overage-Reset": str(reset)}
    )
    limit = classify_subscription_limit("anthropic", ACCOUNT, error)
    assert limit is not None
    assert limit.resets_at == datetime.fromtimestamp(reset, UTC)


@pytest.mark.parametrize(
    ("unified", "window"),
    [(FIVE_HOUR, 300), (OPUS_WEEK, 10_080), (SONNET_WEEK, 10_080)],
    ids=["five-hour", "opus-week", "sonnet-week"],
)
def test_rejected_unified_429_is_account_exhaustion(
    unified: tuple[str, float], window: int
) -> None:
    recorded = _unified_429(*unified)
    limit = classify_subscription_limit("anthropic", ACCOUNT, _error(recorded))
    assert limit is not None, "a rejected unified limiter 429 is a spent plan window"
    reset = int(recorded[1]["anthropic-ratelimit-unified-reset"])
    assert limit.resets_at == datetime.fromtimestamp(reset, UTC)
    assert limit.window_minutes == window


@pytest.mark.parametrize("state", ["allowed", "allowed_warning"])
def test_plain_rate_limit_429_is_not_exhaustion(state: str) -> None:
    # an ordinary rate limit: short Retry-After, and the plan limiter still allows
    status, _headers, body = RATE_LIMIT_429
    error = http_error(status, body, {
        "retry-after": "5",
        "anthropic-ratelimit-unified-status": state,
        "anthropic-ratelimit-unified-reset": str(int(time.time()) + 3600),
        "anthropic-ratelimit-unified-representative-claim": "five_hour",
    }, account=ACCOUNT)
    assert getattr(error, "subscription_limit", None) is None
    budget = CompletionRetryBudget()
    budget.start_attempt("completion", 0.0)
    plan = budget.plan(error, 0.0)
    assert plan is not None and plan.subscription_limit is None
    assert plan.delay == 5.0


def test_rejected_unified_429_with_past_reset_is_an_ordinary_retry() -> None:
    # a reset already past names no spent window: the short Retry-After rule decides
    status, headers, body = _unified_429("five_hour", -60)
    error = http_error(status, body, {**headers, "retry-after": "5"}, account=ACCOUNT)
    assert getattr(error, "subscription_limit", None) is None
    assert classify_subscription_limit("anthropic", ACCOUNT, error) is None
    budget = CompletionRetryBudget()
    budget.start_attempt("completion", 0.0)
    plan = budget.plan(error, 0.0)
    assert plan is not None and not plan.is_rate_limit_hold
    assert plan.subscription_limit is None
    assert plan.delay == 5.0


def test_short_retry_after_429_still_retries_inside_budget() -> None:
    status, _headers, body = RATE_LIMIT_429
    error = http_error(status, body, {"retry-after": "5"})
    assert classify_subscription_limit("anthropic", ACCOUNT, error) is None
    budget = CompletionRetryBudget()
    budget.start_attempt("completion", 0.0)
    plan = budget.plan(error, 0.0)
    assert plan is not None and not plan.is_rate_limit_hold
    assert plan.subscription_limit is None
    assert plan.delay == 5.0


@pytest.mark.parametrize("value", ["inf", "1e15", "Fri, 31 Dec 9999 23:59:59 GMT"])
def test_absurd_retry_after_is_no_value(value: str) -> None:
    status, _headers, body = RATE_LIMIT_429
    try:
        error = http_error(status, body, {"retry-after": value}, account=ACCOUNT)
    except OverflowError:
        error = None
    assert error is not None, "an absurd Retry-After must not replace the HTTP error"
    assert error.status_code == 429
    assert error.retry_after is None
    assert getattr(error, "subscription_limit", None) is None


@pytest.mark.parametrize(
    "message",
    [
        "bad",
        "max_tokens: 64001 > 64000, which is the maximum allowed",
        "Your usage of tools is invalid: tool_use ids must be unique",
    ],
)
def test_other_anthropic_400_is_not_exhaustion(message: str) -> None:
    body = json.dumps(
        {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    ).encode()
    error = http_error(400, body, account=ACCOUNT)
    assert getattr(error, "subscription_limit", None) is None
    assert classify_subscription_limit("anthropic", ACCOUNT, error) is None


def test_codex_classifier_ignores_anthropic_shapes() -> None:
    for recorded in (RATE_LIMIT_429, EXTRA_USAGE_400):
        failure = _error(recorded)
        assert (
            classify_subscription_limit("codex", AccountId("codex", "pro"), failure)
            is None
        )


class _Held:
    """Two anthropic accounts; the first returns one recorded exhaustion response."""

    def __init__(
        self, tmp_path: Path, recorded: tuple[int, dict[str, str], bytes]
    ) -> None:
        self.recorded = recorded
        # the first account answers once with `recorded`, then recovers
        self.exhausted_once = False
        home = tmp_path / "home"
        advance(home, expected_epoch=0)
        self.first = ACCOUNT
        self.second = AccountId("anthropic", "second")
        for account in (self.first, self.second):
            named_account_credentials(home, "anthropic", account.name).save(
                OAuthTokens(f"token-{account.name}", "refresh", 4_000_000_000)
            )
        store = AccountStore(home)
        store.set_default(self.first)
        manager = SessionManager(home)
        self.opened = manager.create(
            provider="anthropic", model="claude-opus-5-5", cwd=tmp_path
        )
        self.context = SessionAccountContext.load(home, manager, self.opened.metadata)
        self.requests: list[httpx.Request] = []
        self.waits: list[float] = []
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        self.backends = {
            account: AnthropicBackend(
                client=self.client,
                token_store=named_account_credentials(home, "anthropic", account.name),
                base_url="https://test.invalid/v1/messages",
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

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.headers["authorization"] == "Bearer token-first" and (
            not self.exhausted_once or len(self.requests) == 1
        ):
            status, headers, body = self.recorded
            return httpx.Response(
                status, headers=headers, content=body, request=request
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    async def run(self, *, user_switches: bool = True):
        async def user_switches_on_first_poll(delay: float) -> None:
            self.waits.append(delay)
            if not user_switches:
                return
            await self.context.switch_active(
                self.loop,
                self.second,
                boundary=self.opened.store.active_branch_head_sequence(),
                provider="anthropic",
                build_backend=lambda account: self.backends[account],
            )

        for backend in self.backends.values():
            backend._completion_wait = user_switches_on_first_poll
        try:
            return await await_or_fail(
                _collect(self.loop.run_turn("hello", origin=MessageOrigin.USER)),
                what="held anthropic turn",
            )
        finally:
            await self.loop.close()
            await self.client.aclose()
            self.opened.store.close()


@pytest.mark.parametrize(
    ("recorded", "text"),
    [
        (
            RATE_LIMIT_429,
            (
                r"^anthropic:first subscription limit until \w{3} \d\d \d\d:\d\d; "
                r"switch account or log in to resume$"
            ),
        ),
        (
            EXTRA_USAGE_400,
            (
                r"^anthropic:first subscription limit with no reset time from the provider; "
                r"checking again at (\w{3} \d\d )?\d\d:\d\d; "
                r"switch account or log in to resume \("
                + re.escape(EXTRA_USAGE)
                + r"\)$"
            ),
        ),
        (
            OUT_OF_EXTRA_USAGE_400,
            (
                r"^anthropic:first subscription limit with no reset time from the provider; "
                r"checking again at (\w{3} \d\d )?\d\d:\d\d; "
                r"switch account or log in to resume \("
                + re.escape(OUT_OF_EXTRA_USAGE)
                + r"\)$"
            ),
        ),
        *(
            (
                recorded,
                (
                    r"^anthropic:first subscription limit until (\w{3} \d\d )?\d\d:\d\d; "
                    r"switch account or log in to resume$"
                ),
            )
            for recorded in (FIVE_HOUR, OPUS_WEEK, SONNET_WEEK)
        ),
    ],
    ids=["429-retry-after", "400-extra-usage", "400-out-of-extra-usage",
         "429-five-hour", "429-opus-week", "429-sonnet-week"],
)
@pytest.mark.asyncio
async def test_recorded_exhaustion_holds_turn_with_plain_message(
    tmp_path: Path,
    recorded: tuple[int, dict[str, str], bytes] | tuple[str, float],
    text: str,
) -> None:
    if isinstance(recorded[0], str):  # a (claim, reset_in) pair, built now
        recorded = _unified_429(*recorded)
    held = await asyncio.to_thread(_Held, tmp_path, recorded)
    events = await held.run()

    errors = [event.error for event in events if event.type is StreamEventType.ERROR]
    assert errors == [], (
        "an exhausted account must hold the turn, not end it with raw JSON"
    )
    hold = next(event for event in events if event.type is StreamEventType.RETRY)
    assert hold.data["limit"] == "subscription"
    assert hold.data["account"] == "anthropic:first"
    assert re.match(text, hold.data["text"]), hold.data["text"]
    assert render_event(hold).plain == hold.data["text"]
    assert "{" not in hold.data["text"]
    suggestion = next(
        event for event in events if event.type is StreamEventType.ACCOUNT_LIMIT
    )
    assert suggestion.data["account"] == "anthropic:first"
    # the recorded 400s carry no overage-reset header: the provider gave no reset
    detail = json.loads(recorded[2])["error"]["message"] if recorded[0] == 400 else None
    if detail is not None:
        assert suggestion.data.get("reset_known") is False
        assert suggestion.data.get("detail") == detail
        assert render_event(suggestion).plain == (
            f"account limit · anthropic:first · no reset time from the provider · {detail}"
            " · opening /accounts"
        )
    else:
        assert suggestion.data.get("reset_known") is True
        assert "detail" not in suggestion.data
        assert render_event(suggestion).plain.startswith(
            "account limit · anthropic:first · resets "
        )
    unified_reset = recorded[1].get("anthropic-ratelimit-unified-reset")
    if unified_reset is not None:
        # the limiter's own reset is the best known reset, not a guessed window
        assert suggestion.data["resets_at"] == datetime.fromtimestamp(
            int(unified_reset), UTC
        ).isoformat().replace("+00:00", "Z")
    # serve maps the same event to the client unchanged (test_child_hold_wake imports this module)
    from tests.test_child_hold_wake import _serve_frames

    assert await _serve_frames(suggestion) == [
        ("account_limit", {"data": suggestion.data})
    ]
    served = (await _serve_frames(suggestion))[0][1]["data"]
    assert served["reset_known"] is (detail is None)
    assert served.get("detail") == detail
    # the hold record makes status and recovery treat the account as out of usage
    state = read_usage(held.context.store, held.first, now=datetime.now(UTC))
    assert state.known_exhausted(datetime.now(UTC))
    assert held.waits == [5]
    assert [request.headers["authorization"] for request in held.requests] == [
        "Bearer token-first",
        "Bearer token-second",
    ]
    assert any(event.delta == "hello" for event in events)


@pytest.mark.asyncio
async def test_short_limit_holds_exactly_retry_after_and_never_switches_by_itself(
    tmp_path: Path,
) -> None:
    status, _headers, body = RATE_LIMIT_429
    held = await asyncio.to_thread(
        _Held, tmp_path, (status, {"retry-after": "120"}, body)
    )
    held.exhausted_once = True
    before = time.time()
    events = await held.run(user_switches=False)
    after = time.time()

    hold = next(event for event in events if event.type is StreamEventType.RETRY)
    assert hold.data["limit"] == "subscription"
    # the hold ends at now + Retry-After, with no longer default hold
    assert before + 120 <= hold.data["until"] <= after + 120
    assert 119 <= hold.data["delay"] <= 120
    assert sum(held.waits) == pytest.approx(hold.data["delay"])
    state = read_usage(held.context.store, held.first, now=datetime.now(UTC))
    assert state.snapshot is not None
    assert [w.window_minutes for w in state.snapshot.windows] == [300]
    # another account exists, yet only the user may switch to it
    assert [request.headers["authorization"] for request in held.requests] == [
        "Bearer token-first",
        "Bearer token-first",
    ]
    assert held.loop.backend is held.backends[held.first]
    assert any(event.delta == "hello" for event in events)


@pytest.mark.asyncio
async def test_extra_usage_hold_probes_for_a_top_up_before_the_overage_reset(
    tmp_path: Path,
) -> None:
    status, _headers, body = OUT_OF_EXTRA_USAGE_400
    reset = int(time.time()) + 3 * 24 * 3600
    recorded = (status, {"anthropic-ratelimit-unified-overage-reset": str(reset)}, body)
    held = await asyncio.to_thread(_Held, tmp_path, recorded)
    held.exhausted_once = True
    before = time.time()
    events = await held.run(user_switches=False)
    after = time.time()

    # the account_limit event and the usage record keep the limiter's overage reset
    suggestion = next(
        event for event in events if event.type is StreamEventType.ACCOUNT_LIMIT
    )
    assert suggestion.data["resets_at"] == datetime.fromtimestamp(
        reset, UTC
    ).isoformat().replace("+00:00", "Z")
    assert suggestion.data.get("reset_known") is True
    assert suggestion.data.get("detail") == OUT_OF_EXTRA_USAGE
    state = read_usage(held.context.store, held.first, now=datetime.now(UTC))
    assert state.snapshot is not None
    assert [w.resets_at for w in state.snapshot.windows] == [
        datetime.fromtimestamp(reset, UTC)
    ]
    # the hold wakes at the bounded probe, so a top-up resumes without a re-login
    hold = next(event for event in events if event.type is StreamEventType.RETRY)
    assert before + 300 <= hold.data["until"] <= after + 300
    assert 299 <= hold.data["delay"] <= 300
    assert sum(held.waits) == pytest.approx(hold.data["delay"])
    assert [request.headers["authorization"] for request in held.requests] == [
        "Bearer token-first",
        "Bearer token-first",
    ]
    assert any(event.delta == "hello" for event in events)


@pytest.mark.asyncio
async def test_cancelled_extra_usage_hold_records_status_request_id_and_account(
    tmp_path: Path,
) -> None:
    status, headers, body = OUT_OF_EXTRA_USAGE_400
    payload = json.loads(body)
    payload["request_id"] = "req_011Test"
    raw = json.dumps(payload)
    held = await asyncio.to_thread(_Held, tmp_path, (status, headers, raw.encode()))
    holding = asyncio.Event()

    async def wait_forever(delay: float) -> None:
        held.waits.append(delay)
        holding.set()
        # test-contract: seam only the test's cancel ends this wait
        await asyncio.Event().wait()

    for backend in held.backends.values():
        backend._completion_wait = wait_forever
    turn = asyncio.ensure_future(_collect(held.loop.run_turn("hello", origin=MessageOrigin.USER)))
    try:
        await await_or_fail(holding.wait(), what="extra-usage hold")
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(turn, what="cancelled held turn")
        last = branch_messages(held.opened.store)[-1]
        # the TUI shows the record when it replays history
        output = StringIO()
        app = TUIApp(
            held.loop, provider="anthropic", model="claude-opus-5-5",
            console=Console(file=output, force_terminal=False, width=1000),
        )
        async with owned_app(app):
            await app._rebuild_transcript_async()
        rendered = Text.from_ansi(output.getvalue()).plain
    finally:
        turn.cancel()
        await held.loop.close()
        await held.client.aclose()
        held.opened.store.close()

    assert last.role is MessageRole.ASSISTANT, "a held attempt the user stops must leave a record"
    error = last.metadata["turn_error"]
    assert {key: error[key] for key in ("code", "status_code", "provider_error")} == {
        "code": "subscription_limit", "status_code": 400, "provider_error": True,
    }
    message = error["message"]
    assert message.startswith("anthropic:first · 1 held attempt, "), message
    assert "HTTP 400" in message
    assert "req_011Test" in message
    assert OUT_OF_EXTRA_USAGE in message
    assert raw not in message, "the record keeps the redacted excerpt, never the raw body"
    assert len(message) <= 400
    assert "error · subscription_limit" in rendered
    assert "req_011Test" in rendered


@pytest.mark.parametrize(
    ("recorded", "detail"),
    [(OUT_OF_EXTRA_USAGE_400, OUT_OF_EXTRA_USAGE), (FIVE_HOUR, None)],
    ids=["400-no-reset", "429-five-hour"],
)
@pytest.mark.asyncio
async def test_notification_turn_limit_error_names_no_reset_when_the_provider_gave_none(
    tmp_path: Path,
    recorded: tuple[int, dict[str, str], bytes] | tuple[str, float],
    detail: str | None,
) -> None:
    if isinstance(recorded[0], str):  # a (claim, reset_in) pair, built now
        recorded = _unified_429(*recorded)
    held = await asyncio.to_thread(_Held, tmp_path, recorded)
    try:
        error, event = await subscription_limit_failure(
            held.context, ErrorInfo("provider_error", "raw"), _error(recorded)
        )
    finally:
        await held.loop.close()
        await held.client.aclose()
        held.opened.store.close()
    assert event is not None and error.code == "subscription_limit"
    if detail is None:
        assert error.message.startswith("anthropic:first reached its subscription limit; resets ")
        return
    assert error.message == (
        "anthropic:first reached its subscription limit; "
        f"the provider gave no reset time ({detail})"
    )
