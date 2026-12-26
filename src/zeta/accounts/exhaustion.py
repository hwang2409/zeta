"""Verified subscription-limit classification and recovery choices."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from .store import AccountId
from .usage import UsageSnapshot, UsageState, UsageWindow


@dataclass(frozen=True, slots=True)
class SubscriptionLimit:
    account: AccountId
    # None when the provider gave no reset time; the hold then only probes
    resets_at: datetime | None
    window_minutes: int
    # the provider's own recovery hint (one printable line, capped), shown with the hold
    detail: str | None = None
    # an earlier probe when the account can recover before the reset (a top-up)
    probe_at: datetime | None = None
    # spent extra usage: a plan-window usage poll cannot show it is back
    extra_usage: bool = False

    @property
    def hold_until(self) -> datetime:
        """When the hold retries the account; the reset unless a probe comes first."""
        until = self.probe_at or self.resets_at
        assert until is not None, "a limit with no reset always has a probe"
        return until

    def usage_state(self, captured_at: datetime) -> UsageState:
        # with no provider reset the probe ends the evidence window
        snapshot = UsageSnapshot(
            captured_at.astimezone(UTC),
            "provider_error",
            (UsageWindow(
                "primary", 100.0, self.window_minutes, self.resets_at or self.hold_until,
                reset_known=self.resets_at is not None,
            ),),
        )
        return UsageState(snapshot, "now")

    def recovery_event(
        self, *, frozen: bool, alternatives: tuple[AccountId, ...]
    ) -> dict[str, object]:
        candidate = alternatives[0] if not frozen and len(alternatives) == 1 else None
        # with no provider reset, resets_at is the next check time and reset_known says so
        reset = self.resets_at or self.hold_until
        event: dict[str, object] = {
            "account": str(self.account),
            "resets_at": reset.isoformat().replace("+00:00", "Z"),
            "window_minutes": self.window_minutes,
            "reset_local": reset.astimezone().strftime("%b %d %H:%M %Z").lower(),
            "reset_known": self.resets_at is not None,
            "action": "none" if frozen else ("switch" if candidate else "accounts"),
            "alternative": str(candidate) if candidate else None,
        }
        if self.detail:
            event["detail"] = self.detail
        return event


def classify_subscription_limit(
    provider: str, account: AccountId, failure: object
) -> SubscriptionLimit | None:
    """Accept only the verified Codex, Anthropic, and OpenAI-endpoint exhaustion shapes."""

    if provider == "openai":
        # the endpoint adapter never reads error bodies: classify on status and code only
        return _openai_credits(account, failure)
    error = _error_object(failure)
    if error is None:
        return None
    if provider == "anthropic":
        return _anthropic_limit(account, failure, error)
    if (
        provider != "codex"
        or getattr(failure, "status_code", None) != 429
        or error.get("type") != "usage_limit_reached"
    ):
        return None
    resets_at = error.get("resets_at")
    window_minutes = error.get("limit_window_minutes")
    if (
        type(resets_at) is not int
        or resets_at < 0
        or type(window_minutes) is not int
        or window_minutes <= 0
    ):
        return None
    try:
        reset = datetime.fromtimestamp(resets_at, UTC)
    except (OverflowError, OSError, ValueError):
        return None
    return SubscriptionLimit(account, reset, window_minutes)


def _error_object(failure: object) -> Mapping[str, object] | None:
    body = getattr(failure, "response_body", None)
    if not isinstance(body, bytes):
        return None
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    error = payload.get("error") if isinstance(payload, Mapping) else None
    return error if isinstance(error, Mapping) else None


# Claude subscription windows: five hours and seven days.
_FIVE_HOURS_MINUTES = 5 * 60
_SEVEN_DAYS_MINUTES = 7 * 24 * 60
# The unified subscription limiter's response headers (Claude Code client source):
# status `rejected` means a plan window is spent; reset is Unix seconds; the claim
# names the window (five_hour, seven_day, seven_day_opus, seven_day_sonnet, overage).
_UNIFIED = "anthropic-ratelimit-unified-"
_CLAIM_MINUTES = {
    "five_hour": _FIVE_HOURS_MINUTES,
    "seven_day": _SEVEN_DAYS_MINUTES,
    "seven_day_opus": _SEVEN_DAYS_MINUTES,
    "seven_day_sonnet": _SEVEN_DAYS_MINUTES,
}
# Both recorded extra-usage 400s name the spent extra usage and its settings page.
_EXTRA_USAGE_MARKERS = ("extra usage", "claude.ai/settings/usage")


def _anthropic_limit(
    account: AccountId, failure: object, error: Mapping[str, object]
) -> SubscriptionLimit | None:
    """Accept the recorded Anthropic Messages exhaustion responses (F073, ZETA-531)."""

    now = datetime.now(UTC)
    unified = getattr(failure, "ratelimit_unified", None) or {}
    status = getattr(failure, "status_code", None)
    if status == 429:
        return _unified_429(account, unified, now) or _long_retry_after_429(
            account, failure, error, now
        )
    if status == 400:
        return _extra_usage_400(account, unified, error, now)
    return None


def _unified_429(
    account: AccountId, unified: Mapping[str, str], now: datetime
) -> SubscriptionLimit | None:
    # the limiter's own verdict: a spent plan window with a future reset
    if unified.get(_UNIFIED + "status") != "rejected":
        return None
    reset = _unified_reset(unified.get(_UNIFIED + "reset"), now)
    if reset is None:
        return None
    claim = unified.get(_UNIFIED + "representative-claim")
    return SubscriptionLimit(account, reset, _claim_minutes(claim, reset - now))


def _long_retry_after_429(
    account: AccountId, failure: object, error: Mapping[str, object], now: datetime
) -> SubscriptionLimit | None:
    # a Retry-After the turn budget can never wait out means the plan window is spent
    from ..providers.completion import MAX_PROVIDER_RETRY_SECONDS

    retry_after = getattr(failure, "retry_after", None)
    if (
        error.get("type") != "rate_limit_error"
        or type(retry_after) not in {int, float}
        or retry_after <= MAX_PROVIDER_RETRY_SECONDS
    ):
        return None
    delta = timedelta(seconds=retry_after)
    return SubscriptionLimit(account, now + delta, _claim_minutes(None, delta))


def _extra_usage_400(
    account: AccountId,
    unified: Mapping[str, str],
    error: Mapping[str, object],
    now: datetime,
) -> SubscriptionLimit | None:
    from ..providers.rate_limit_hold import RATE_LIMIT_PROBE_SECONDS

    message = error.get("message")
    if (
        error.get("type") != "invalid_request_error"
        or not isinstance(message, str)
        or not all(marker in message.lower() for marker in _EXTRA_USAGE_MARKERS)
    ):
        return None
    # a top-up ends the hold at any time, so probe at the bounded rate-limit probe;
    # the limiter's overage reset, when sent, is the reported reset, else none is known
    probe = now + timedelta(seconds=RATE_LIMIT_PROBE_SECONDS)
    reset = _unified_reset(unified.get(_UNIFIED + "overage-reset"), now)
    minutes = max(1, int(((reset or probe) - now).total_seconds() // 60))
    return SubscriptionLimit(
        account,
        reset,
        minutes,
        detail=_one_line(message),
        probe_at=probe if reset is None else min(probe, reset),
        extra_usage=True,
    )


# fixed text: an endpoint's own error text never reaches clients or hold text
OPENAI_CREDITS_DETAIL = "insufficient credits on the endpoint; add credits there or choose another account with /accounts"


def _openai_credits(account: AccountId, failure: object) -> SubscriptionLimit | None:
    """An OpenAI-compatible 402: credits can come back at any time, so no reset is known."""
    from ..providers.rate_limit_hold import RATE_LIMIT_PROBE_SECONDS

    if getattr(failure, "status_code", None) != 402 and getattr(failure, "code", None) != "insufficient_credits":
        return None
    probe = datetime.now(UTC) + timedelta(seconds=RATE_LIMIT_PROBE_SECONDS)
    minutes = max(1, int(RATE_LIMIT_PROBE_SECONDS // 60))
    return SubscriptionLimit(account, None, minutes, detail=OPENAI_CREDITS_DETAIL, probe_at=probe)


# the provider's hint goes to clients and hold text: one printable line, bounded
_DETAIL_MAX_CHARS = 300


def _one_line(text: str) -> str | None:
    line = "".join(char for char in " ".join(text.split()) if char.isprintable())
    return line[:_DETAIL_MAX_CHARS] or None


def _unified_reset(value: object, now: datetime) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        reset = datetime.fromtimestamp(float(value), UTC)
    except (OverflowError, OSError, ValueError):
        return None
    return reset if reset > now else None


def _claim_minutes(claim: object, remaining: timedelta) -> int:
    if isinstance(claim, str) and claim in _CLAIM_MINUTES:
        return _CLAIM_MINUTES[claim]
    # only the seven-day window can reset more than five hours out
    if remaining <= timedelta(minutes=_FIVE_HOURS_MINUTES):
        return _FIVE_HOURS_MINUTES
    return _SEVEN_DAYS_MINUTES

