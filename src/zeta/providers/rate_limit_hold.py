"""Decide and describe provider rate-limit holds."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, auto
from pathlib import Path
from typing import Any

from ..accounts._credential_identity import (
    _credential_selection,
    _CredentialSelection,
    credential_fingerprint,
)
from ..accounts.static import StaticCredentials
from ..accounts.store import AccountCredentials

# cap a long provider retry at a bounded probe; credential changes can wake it sooner.
RATE_LIMIT_PROBE_SECONDS = 300.0
# poll credential and account generations while a rate-limit hold is active.
RATE_LIMIT_CREDENTIAL_POLL_SECONDS = 5.0
# floor for a subscription-limit probe, so a reset that already passed cannot spin.
SUBSCRIPTION_LIMIT_MIN_PROBE_SECONDS = 60.0
# a background child held longer than this wakes its parent once per hold.
LONG_HOLD_WAKE_SECONDS = 15 * 60.0


class _AccountSelection:
    """Bind the selected backend before dispatch can yield to an account switch."""

    def __init__(self, current: Callable[[], object]) -> None:
        self.current = current
        self.selected = current()

    def __call__(self) -> object:
        return self.current()


def _selected_account(current: Callable[[], object] | None) -> object:
    if isinstance(current, _AccountSelection):
        return current.selected
    return current() if current is not None else None


async def _attempt_selection(adapter: object, refreshed_fingerprint: object) -> _CredentialSelection:
    selection = _CredentialSelection(refreshed_fingerprint, parent=_credential_selection.get())
    token_store = getattr(adapter, "token_store", None)
    if (
        refreshed_fingerprint is None and isinstance(getattr(token_store, "path", None), Path)
        and not isinstance(token_store, (AccountCredentials, StaticCredentials))
    ):
        # Path-only stores have no guarded selection callback.
        selection.record(await asyncio.to_thread(credential_fingerprint, token_store))
    return selection


class _HoldWake(Enum):
    SWITCHED = auto()
    RELOGIN = auto()
    ELAPSED = auto()
    POOL = auto()  # another account became usable; this account is still held


async def _wait_for_hold_change(
    remaining: float,
    interval: float,
    wait: Callable[[float], Awaitable[None]],
    token_store: object | None,
    sample: Callable[[object], object],
    selected_credential: object,
    account: Callable[[], object] | None,
    selected_account: object,
    pool: Callable[[], object] | None = None,
    selected_pool: object = None,
) -> tuple[_HoldWake, float]:
    """The wake and the hold's remaining seconds (used only for a pool wake)."""
    while True:
        # check the account before each wait: a switch made at the hold event ends it at once
        if account is not None and account() != selected_account:
            return _HoldWake.SWITCHED, remaining
        if pool is not None and pool() != selected_pool:
            return _HoldWake.POOL, max(remaining, 0.0)
        if remaining <= 0:
            return _HoldWake.ELAPSED, 0.0
        step = min(remaining, interval)
        await wait(step)
        remaining -= step
        # the credential baseline is the attempt's own, so a relogin before the hold wakes at the first poll
        credential = None if token_store is None else await asyncio.to_thread(sample, token_store)
        if account is not None and account() != selected_account:
            return _HoldWake.SWITCHED, remaining
        if credential != selected_credential:
            return _HoldWake.RELOGIN, remaining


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
