"""Bounded account facts for local run status, from the existing usage files."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, TypedDict

from ..models.catalog import DEFAULT_MODELS
from .availability import AccountDisplay
from .registry import AccountId

if TYPE_CHECKING:
    from .usage import UsageState

# a cached hold that ends sooner than this is left for the child's own hold to wait out
SPAWN_REFUSE_HOLD_OVER = timedelta(minutes=10)
# headroom within this many points of the best counts as a tie, so children do not flap
CHILD_PICK_TIE_POINTS = 5.0
_MODEL_PROVIDER = {"anthropic": "claude", "codex": "codex"}


class AccountStatus(TypedDict):
    account: str
    held: bool
    usable_alternatives: int
    cached_used_percent: float | None


def account_status(
    displays: Sequence[AccountDisplay], account: AccountId, *, held: bool = False
) -> AccountStatus:
    now = datetime.now(UTC)
    alternatives = 0
    used_percent = None
    for item in displays:
        usage = item.usage
        if item.account.provider != account.provider or usage is None:
            continue
        if item.account != account:
            alternatives += _has_headroom(item, displays, now)
            continue
        if usage.known_exhausted(now):
            used_percent = 100.0
        if (windows := _live_windows(usage, now)) and usage.freshness == "now":
            used_percent = max(windows)
    return {
        "account": str(account),
        "held": held,
        "usable_alternatives": alternatives,
        "cached_used_percent": used_percent,
    }


def pick_child_account(
    current: AccountId,
    displays: Sequence[AccountDisplay],
    now: datetime,
    *,
    default: AccountId | None = None,
    eligible: Collection[AccountId] | None = None,
    fallback: Sequence[AccountId] = (),
) -> AccountId | None:
    """The ``current.provider`` account with the most fresh cached headroom.

    Headroom is 100 minus the highest live window use. Accounts within
    ``CHILD_PICK_TIE_POINTS`` of the best tie; a tie keeps ``current``, then
    ``default``, then the lowest ``provider:name``. None when no account has
    fresh usage, credentials, and room, unless ``fallback`` names one: its first
    account is used then. Only accounts in ``eligible`` (when given) are ranked,
    for example those whose model list does not omit the model.
    """
    headroom: dict[AccountId, float] = {}
    for item in displays:
        usage = item.usage
        if (
            item.account.provider != current.provider
            or not item.available
            or usage is None
            or usage.freshness != "now"
            or usage.auth_failed
            or failover_target_blocked(displays, item.account, now)
            or (eligible is not None and item.account not in eligible)
        ):
            continue
        headroom[item.account] = 100.0 - max(_live_windows(usage, now), default=0.0)
    if not headroom:
        return next(iter(fallback), None)
    best = max(headroom.values())
    tied = [account for account, room in headroom.items() if room >= best - CHILD_PICK_TIE_POINTS]
    for preferred in (current, default):
        if preferred in tied:
            return preferred
    return min(tied, key=str)


def spawn_hold_refusal(
    usage: UsageState,
    account: AccountId,
    displays: Callable[[], Sequence[AccountDisplay]],
) -> str | None:
    """Name a long cached hold on a child's ``account`` and other providers with headroom.

    The child already took the best account of its own provider, so only other
    providers can help.

    ``displays`` reads every account, so it runs only when a refusal is returned.
    """
    now = datetime.now(UTC)
    end = usage.exhausted_until(now)
    if end is None or end - now <= SPAWN_REFUSE_HOLD_OVER:
        return None
    local = end.astimezone().strftime("%b %d %H:%M %Z").lower()
    listed = displays()
    others = [
        f"{item.account} (model {DEFAULT_MODELS[_MODEL_PROVIDER[item.account.provider]]})"
        for item in listed
        if item.account.provider != account.provider and _has_headroom(item, listed, now)
    ]
    return (
        f"agent error: {account} is at its subscription limit until "
        f"{end.isoformat(timespec='seconds')} ({local}, cached); the child was not started. "
        + (
            "other provider accounts with cached headroom: " + ", ".join(others)
            if others
            else "no other provider account has confirmed cached headroom"
        )
        + ". pass model=... for another provider, or wait for the reset."
    )


def _live_windows(usage: UsageState, now: datetime) -> list[float]:
    snapshot = usage.snapshot
    if snapshot is None:
        return []
    return [
        window.used_percent for window in snapshot.windows if window.resets_at > now
    ]


def _has_headroom(item: AccountDisplay, displays: Sequence[AccountDisplay], now: datetime) -> bool:
    usage = item.usage
    return bool(
        item.available
        and usage is not None
        and usage.freshness == "now"
        and _live_windows(usage, now)
        and not usage.auth_failed
        and not failover_target_blocked(displays, item.account, now)
    )


def failover_target_blocked(
    displays: Sequence[AccountDisplay], account: AccountId, now: datetime
) -> bool:
    """Whether no automatic choice may pick ``account``: suggestion, move, or provider switch.

    Usage belongs to the provider login, so an account is blocked when it is spent or
    rejected for extra usage, or when another name of the same login is. An extra-usage
    rejection holds until a request on that login succeeds (``ExtraUsageRejections``).
    """
    def spent(item: AccountDisplay) -> bool:
        return item.extra_usage_rejected or (item.usage is not None and item.usage.known_exhausted(now))

    item = next((item for item in displays if item.account == account), None)
    if item is None:
        return False
    return spent(item) or item.identity is not None and any(
        other.identity == item.identity and spent(other) for other in displays
    )


def recovery_alternatives(
    current: AccountId, displays: Sequence[AccountDisplay], now: datetime
) -> tuple[AccountId, ...]:
    """The one account an ``account_limit`` suggests; none when zero or several qualify."""
    eligible = tuple(
        item.account
        for item in displays
        if item.account.provider == current.provider
        and item.account != current
        and _has_headroom(item, displays, now)
    )
    return eligible if len(eligible) == 1 else ()


def account_status_text(status: Mapping[str, object]) -> str:
    account = status["account"]
    provider = str(account).partition(":")[0]
    count = status["usable_alternatives"]
    used = status["cached_used_percent"]
    usage = f"{used:g}% used" if type(used) in {int, float} else "usage unknown"
    held = " held" if status["held"] else ""
    noun = "account" if count == 1 else "accounts"
    return f"{account}{held} (cached: {usage}; {count} other {provider} {noun} with headroom)"


def project_account_status(value: object) -> AccountStatus | None:
    if not isinstance(value, Mapping):
        return None
    account = value.get("account")
    held = value.get("held")
    count = value.get("usable_alternatives")
    used = value.get("cached_used_percent")
    if (
        not isinstance(account, str) or type(held) is not bool
        or type(count) is not int or count < 0
    ):
        return None
    if used is not None and (type(used) not in {int, float} or not 0 <= used <= 100):
        return None
    try:
        canonical = AccountId(*account.split(":", 1))
    except (TypeError, ValueError):
        return None
    return {
        "account": str(canonical), "held": held,
        "usable_alternatives": count, "cached_used_percent": used,
    }
