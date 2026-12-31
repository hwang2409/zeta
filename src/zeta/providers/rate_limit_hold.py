"""Decide and describe provider rate-limit holds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# cap a long provider retry at a bounded probe; credential changes can wake it sooner.
RATE_LIMIT_PROBE_SECONDS = 300.0
# poll credential and account generations while a rate-limit hold is active.
RATE_LIMIT_CREDENTIAL_POLL_SECONDS = 5.0
# floor for a subscription-limit probe, so a reset that already passed cannot spin.
SUBSCRIPTION_LIMIT_MIN_PROBE_SECONDS = 60.0
# a background child held longer than this wakes its parent once per hold.
LONG_HOLD_WAKE_SECONDS = 15 * 60.0


def retry_after_seconds(
    error: BaseException | object,
    event_data: Mapping[str, Any] | None = None,
) -> float | None:
    """Read a provider retry-after value from an error or emitted event."""
    value = getattr(error, "retry_after", None)
    if value is None and event_data is not None:
        value = event_data.get("retry_after")
    return max(0.0, float(value)) if type(value) in {int, float} else None


def is_rate_limit_hold(error: BaseException | object, retry_after: float | None) -> bool:
    """Return whether a retry should wait as a rate-limit hold."""
    return retry_after is not None and getattr(error, "status_code", None) in {402, 429, 503, 529}


def credential_fingerprint(token_store: object) -> tuple[int, int] | None:
    """Stat the on-disk credential file; a re-login changes it and wakes a hold."""
    path = getattr(token_store, "path", None)
    if not isinstance(path, Path):
        return None
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def subscription_limit_wait(resets_at: float, now: float) -> float:
    """Wait until the subscription reset; the hold wakes sooner on a re-login or switch."""
    return max(resets_at - now, SUBSCRIPTION_LIMIT_MIN_PROBE_SECONDS)


@dataclass(frozen=True, slots=True)
class HeldAttempts:
    """One hold episode: the provider attempts held on one account for one reason, in memory only."""

    source: object  # the latest held provider error
    reason: str
    account: object | None  # the subscription-limit account; None for a plain rate-limit hold
    count: int
    first_at: float  # wall-clock seconds
    last_at: float

    @staticmethod
    def after(held: HeldAttempts | None, plan: Any, source: object, now: float) -> HeldAttempts | None:
        """The episode after one more planned retry: None unless ``plan`` holds; a new one for
        another account or reason. Counted before the wait, so a stop during it keeps the attempt."""
        if plan is None or not plan.is_rate_limit_hold:
            return None
        account = getattr(plan.subscription_limit, "account", None)
        if held is not None and held.reason == plan.reason and held.account == account:
            return HeldAttempts(source, plan.reason, account, held.count + 1, held.first_at, now)
        return HeldAttempts(source, plan.reason, account, 1, now, now)


class ForegroundChildHeld(Exception):
    """A foreground child hit a hold too long to block its caller; its text is the receipt."""


def caller_outwaited(data: Mapping[str, Any]) -> bool:
    """A hold too long for a caller to wait on: a foreground child stops, a background one wakes its parent."""
    return (
        data.get("limit") == "subscription"
        or float(data["retry_after"]) > LONG_HOLD_WAKE_SECONDS
    )


def local_stamp(moment: datetime) -> str:
    """Local wall time; the date too when it is not today."""
    local = moment.astimezone()
    return local.strftime("%H:%M" if local.date() == datetime.now().astimezone().date() else "%b %d %H:%M")


def foreground_hold_text(data: Mapping[str, Any]) -> str:
    """Tell a blocked caller why a foreground child stopped rather than wait out a hold."""

    stamp = local_stamp(datetime.fromtimestamp(data["until"], UTC))
    who = data.get("account") or data["provider"]
    kind = "subscription limit" if data.get("limit") == "subscription" else "rate limit"
    return (
        f"foreground child not run: {who} is held by a {kind} until {stamp}. "
        "Start it in the background to wait the hold out, or log in."
    )


def rate_limit_hold_text(data: Mapping[str, Any], *, pinned: bool = False) -> str:
    """Describe a rate-limit hold event as local wall time plus the next probe."""

    until = datetime.fromtimestamp(data["until"]).astimezone()
    today = datetime.now().astimezone().date()
    stamp = until.strftime("%H:%M" if until.date() == today else "%b %d %H:%M")
    if data.get("provider") == "agy":
        return f"agy quota exhausted; waiting for the agy quota reset at {stamp}"
    if data.get("limit") == "subscription":
        # failover already moves an unpinned session when another account has room
        recovery = "log in on the pinned account to retry sooner" if pinned else "log in to resume"
        if data.get("reset_known") is False:
            return f"subscription limit with no reset time from the provider; checking again at {stamp}; {recovery}"
        return f"subscription limit until {stamp}; {recovery}"
    return (
        f"rate-limited until {stamp} (provider asks {format_duration(data['retry_after'])}); "
        f"checking again in {format_duration(data['delay'])}"
    )


def format_duration(seconds: float) -> str:
    """Format a non-negative duration for a hold notice."""

    total = max(0, int(seconds))
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    parts = [
        f"{value}{unit}"
        for value, unit in ((days, "d"), (hours, "h"), (minutes, "m"))
        if value
    ]
    if secs and not parts:
        parts.append(f"{secs}s")
    return " ".join(parts) or "0s"
