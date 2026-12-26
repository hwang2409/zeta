"""One hidden per-loop harness line with the agent's account use and elapsed time."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from ...accounts.registry import AccountError
from ...accounts.session import account_provider, api_key_mode
from ...accounts.usage import UsageState, _window_label, read_usage
from ...protocol.types import Message, harness_notice

MIN_INTERVAL = timedelta(minutes=10)
REPEAT_AFTER = timedelta(minutes=30)
STALE_SHOWN_FOR = timedelta(hours=6)
_WEEK_MINUTES = 7 * 24 * 60


def format_resources(
    account: str | None, state: UsageState | None, started: datetime | None, now: datetime
) -> tuple[str, str] | None:
    """Return (line text, text without the elapsed part), or None if nothing is known."""

    parts: list[str] = []
    if account is not None:
        parts.append(f"account {account}")
        parts.extend(_usage_parts(state, now))
    key = " · ".join(parts)
    if started is not None:
        parts.append(f"started {_elapsed(now - started)} ago")
    if not parts:
        return None
    return " · ".join(parts), key


def _usage_parts(state: UsageState | None, now: datetime) -> list[str]:
    snapshot = state.snapshot if state is not None else None
    live = [w for w in snapshot.windows if w.resets_at > now] if snapshot else []
    if snapshot is None or not live or now - snapshot.captured_at > STALE_SHOWN_FOR:
        return ["usage unknown"]
    parts = [
        f"{'week' if w.window_minutes == _WEEK_MINUTES else _window_label(w)} {w.used_percent:g}%"
        for w in live
    ]
    binding = max(live, key=lambda w: w.used_percent)
    parts.append(
        f"resets {binding.resets_at.astimezone().strftime('%m-%d %H:%M')}"
        if binding.reset_known
        else "no reset time from the provider"
    )
    if state is not None and state.freshness != "now":
        parts.append(f"as of {snapshot.captured_at.astimezone().strftime('%H:%M')}")
    return parts


def _elapsed(delta: timedelta) -> str:
    minutes = max(0, int(delta.total_seconds() // 60))
    if minutes < 120:
        return f"{minutes} min"
    if minutes < 48 * 60:
        return f"{minutes // 60} h"
    return f"{minutes // (24 * 60)} d"


def _read_account(account_context: Any, now: datetime) -> tuple[str | None, UsageState | None]:
    """Blocking: read the pinned (or default) account and its cached usage."""

    provider = account_context.active_provider if account_context is not None else None
    canonical = account_provider(provider or "")
    if canonical is None or api_key_mode(canonical):
        return None, None
    account = account_context.selected_accounts().get(canonical) or account_context.store.default(canonical)
    if account is None:
        return None, None
    return str(account), read_usage(account_context.store, account, now=now)


def _started_at(loop: Any) -> datetime | None:
    lifecycle = loop.store.agent_lifecycle()
    if lifecycle is not None:
        value = lifecycle.get("started_at")
    else:
        value = getattr(getattr(loop, "session_metadata", None), "created_at", None)
    if type(value) is not str:
        return None
    started = datetime.fromisoformat(value)
    return started if started.tzinfo is not None else None


@dataclass
class ResourceNotice:
    """Throttle: at most one line per 10 min, and only when usage changed or 30 min passed."""

    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    _last_at: datetime | None = None
    _last_key: str | None = None

    async def due(self, loop: Any) -> Message | None:
        now = self.clock()
        if self._last_at is not None and now - self._last_at < MIN_INTERVAL:
            return None
        account_context = getattr(loop, "account_context", None)
        if account_context is not None and account_context.account_state_unknown:
            return None
        try:
            started = _started_at(loop)
            account, state = await asyncio.to_thread(_read_account, account_context, now)
        except (AccountError, AttributeError, OSError, TypeError, ValueError):
            return None  # fail closed: a read error shows no line
        formatted = format_resources(account, state, started, now)
        if formatted is None:
            return None
        text, key = formatted
        if (
            self._last_at is not None
            and key == self._last_key
            and now - self._last_at < REPEAT_AFTER
        ):
            return None
        self._last_at, self._last_key = now, key
        return harness_notice("resources", text, event="resources", visible=False)


__all__ = ["ResourceNotice", "format_resources"]
