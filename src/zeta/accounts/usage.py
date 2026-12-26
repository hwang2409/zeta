"""Verified explicit subscription-usage refresh for named accounts."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx

from ..oauth import CredentialReadError

if TYPE_CHECKING:
    from .store import AccountId, AccountStore

logger = logging.getLogger(__name__)

# the closed set read_usage accepts has no "unreadable"; a new string is a format change
_UNREADABLE_ERROR = "internal refresh error; retry or restart zeta"
_AUTH_ERROR = "authentication failed; log in again"
_NETWORK_ERROR = "network error; check your connection and retry"
FRESH_FOR = timedelta(minutes=15)
REFRESH_COOLDOWN = timedelta(seconds=60)
_RATE_LIMITED_ERROR = "rate limited; retry later"
# background refresh waits longer after a 429 than an explicit refresh does
BACKGROUND_RATE_LIMIT_COOLDOWN = timedelta(minutes=15)
BACKGROUND_REFRESH_SECONDS = 300.0
BACKGROUND_STOP_WAIT_SECONDS = 5.0
REQUEST_TIMEOUT_SECONDS = 15.0
IN_FLIGHT_GRACE_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class UsageWindow:
    kind: str
    used_percent: float
    window_minutes: int
    resets_at: datetime
    # False when the provider gave no reset: resets_at is then only the next check
    reset_known: bool = True


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    captured_at: datetime
    source: str
    windows: tuple[UsageWindow, ...]
    # per-model weekly windows (Anthropic seven_day_opus/seven_day_sonnet): shown,
    # never counted as the whole account exhausted
    model_windows: tuple[UsageWindow, ...] = ()


@dataclass(frozen=True, slots=True)
class UsageState:
    snapshot: UsageSnapshot | None
    freshness: str
    error: str | None = None
    last_attempt_at: datetime | None = None

    @property
    def auth_failed(self) -> bool:
        return self.error == _AUTH_ERROR

    def known_exhausted(self, now: datetime | None = None) -> bool:
        return self.exhausted_until(now) is not None

    def exhausted_until(self, now: datetime | None = None) -> datetime | None:
        """Return when the last spent cached window resets, or None if none is spent."""
        current = _utc(now or datetime.now(UTC))
        ends = [
            window.resets_at
            for window in (self.snapshot.windows if self.snapshot else ())
            if window.used_percent >= 100 and window.resets_at > current
        ]
        return max(ends, default=None)


def usage_freshness(snapshot: UsageSnapshot | None, now: datetime) -> str:
    if snapshot is None:
        return "usage unknown"
    return "now" if now - snapshot.captured_at <= FRESH_FOR else "stale"


def normalize_usage(provider: str, value: object, captured_at: datetime) -> UsageSnapshot:
    if not isinstance(value, Mapping):
        raise TypeError("invalid usage response")
    if provider == "anthropic":
        windows = tuple(
            _anthropic_window(value, source, kind, minutes)
            for source, kind, minutes in (
                ("five_hour", "five_hour", 300),
                ("seven_day", "seven_day", 10_080),
            )
            if value.get(source) is not None
        )
        model_windows = tuple(
            window
            for source in _ANTHROPIC_MODEL_WINDOWS
            if (window := _optional_anthropic_window(value, source)) is not None
        )
    elif provider == "codex":
        rate_limit = value.get("rate_limit")
        if not isinstance(rate_limit, Mapping):
            raise ValueError("invalid usage response")
        windows = (_codex_window(rate_limit, "primary_window", "primary"),)
        model_windows = ()
    else:
        raise ValueError("unknown usage provider")
    if not windows:
        raise ValueError("invalid usage response")
    return UsageSnapshot(_utc(captured_at), "usage_endpoint", windows, model_windows)


_ANTHROPIC_MODEL_WINDOWS = ("seven_day_opus", "seven_day_sonnet")


def _optional_anthropic_window(value: Mapping[str, object], source: str) -> UsageWindow | None:
    """A per-model window is extra detail: a malformed one is unknown, not a failed refresh."""

    if value.get(source) is None:
        return None
    try:
        return _anthropic_window(value, source, source, 10_080)
    except (TypeError, ValueError):
        return None


def _percent(value: object) -> float:
    if type(value) not in {int, float}:
        raise ValueError("invalid usage response")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 100:
        raise ValueError("invalid usage response")
    return result


def _iso_datetime(value: object) -> datetime:
    if not isinstance(value, str):
        raise TypeError("invalid usage response")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid usage response") from exc
    if parsed.tzinfo is None:
        raise ValueError("invalid usage response")
    return parsed.astimezone(UTC)


def _anthropic_window(
    value: Mapping[str, object], source: str, kind: str, minutes: int
) -> UsageWindow:
    window = value.get(source)
    if not isinstance(window, Mapping):
        raise TypeError("invalid usage response")
    return UsageWindow(
        kind,
        _percent(window.get("utilization")),
        minutes,
        _iso_datetime(window.get("resets_at")),
    )


def _codex_window(
    rate_limit: Mapping[str, object], source: str, kind: str
) -> UsageWindow:
    window = rate_limit.get(source)
    if not isinstance(window, Mapping):
        raise TypeError("invalid usage response")
    seconds = window.get("limit_window_seconds")
    reset_after = window.get("reset_after_seconds")
    reset_at = window.get("reset_at")
    if (
        type(seconds) is not int
        or seconds <= 0
        or seconds % 60
        or type(reset_after) is not int
        or reset_after < 0
        or type(reset_at) is not int
        or reset_at < 0
    ):
        raise ValueError("invalid usage response")
    try:
        resets_at = datetime.fromtimestamp(reset_at, UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError("invalid usage response") from exc
    return UsageWindow(
        kind,
        _percent(window.get("used_percent")),
        seconds // 60,
        resets_at,
    )


def read_usage(store: AccountStore, account: AccountId, *, now: datetime | None = None) -> UsageState:
    now = _utc(now or datetime.now(UTC))
    try:
        raw = store._read_usage_bytes(account)
        if raw is None:
            return UsageState(None, "usage unknown")
        value = json.loads(raw)
        if not isinstance(value, Mapping) or value.get("version") != 1:
            raise ValueError
        snapshot = _snapshot_from_json(value) if value.get("captured_at") else None
        attempt = (
            _iso_datetime(value["last_started_at"])
            if value.get("last_started_at") is not None
            else None
        )
        if value.get("last_finished_at") is not None:
            _iso_datetime(value["last_finished_at"])
        outcome = value.get("outcome")
        if outcome is not None and outcome not in {"in_flight", "succeeded", "failed"}:
            raise ValueError
        error = value.get("last_error")
        if error is not None and error not in {
            _AUTH_ERROR,
            _RATE_LIMITED_ERROR,
            "invalid usage response; retry later",
            _NETWORK_ERROR,
            "provider error; retry later",
            "refresh canceled; retry",
            "internal refresh error; retry or restart zeta",
        }:
            raise ValueError
        if (
            outcome == "in_flight"
            and attempt is not None
            and now - attempt > timedelta(
                seconds=REQUEST_TIMEOUT_SECONDS + IN_FLIGHT_GRACE_SECONDS
            )
        ):
            error = _NETWORK_ERROR
        return UsageState(snapshot, usage_freshness(snapshot, now), error, attempt)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return UsageState(None, "usage unknown", "invalid usage response")


@asynccontextmanager
async def _refresh_guard(
    store: AccountStore, account: AccountId
) -> AsyncIterator[None]:
    stack = ExitStack()
    try:
        await asyncio.to_thread(stack.enter_context, store.usage_guard(account))
        yield
    finally:
        await asyncio.shield(asyncio.to_thread(stack.close))


class AccountUsage:
    """Refresh stale accounts sequentially and preserve safe durable state."""

    def __init__(
        self,
        store: AccountStore,
        *,
        clock: Callable[[], datetime] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.store = store
        self._clock = clock or (lambda: datetime.now(UTC))
        self._transport = transport

    async def refresh_stale(self, *, background: bool = False) -> dict[AccountId, UsageState]:
        """Refresh every stale account; ``background`` skips rejected logins and backs off after 429."""
        from .store import AccountCredentialLockTimeoutError

        results: dict[AccountId, UsageState] = {}
        timeout = httpx.Timeout(REQUEST_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(
            timeout=timeout,
            transport=self._transport,
            follow_redirects=False,
        ) as client:
            for account in await asyncio.to_thread(self.store.list):
                if account.provider == "openai":
                    continue
                now = _utc(self._clock())
                state = read_usage(self.store, account, now=now)
                if state.freshness == "now":
                    continue
                try:
                    result = await self._refresh_one(account, state, now, client, background)
                except AccountCredentialLockTimeoutError:
                    result = UsageState(
                        state.snapshot,
                        state.freshness,
                        "account busy; retry after the other account operation finishes",
                        now,
                    )
                except CredentialReadError as exc:  # its usage lock could not be opened
                    if exc.errno in (errno.EMFILE, errno.ENFILE):
                        raise
                    result = UsageState(
                        state.snapshot, state.freshness, _UNREADABLE_ERROR, now
                    )
                if result is not None:
                    results[account] = result
        return results

    async def _refresh_one(
        self,
        account: AccountId,
        state: UsageState,
        now: datetime,
        client: httpx.AsyncClient,
        background: bool,
    ) -> UsageState | None:
        from .store import AccountCredentialLockTimeoutError

        async with _refresh_guard(self.store, account):
            state = read_usage(self.store, account, now=now)
            cooldown = (
                BACKGROUND_RATE_LIMIT_COOLDOWN
                if background and state.error == _RATE_LIMITED_ERROR
                else REFRESH_COOLDOWN
            )
            if (
                state.freshness == "now"
                or (background and state.error == _AUTH_ERROR)
                or (state.last_attempt_at is not None and now - state.last_attempt_at < cooldown)
            ):
                return None
            error: str | None = None
            try:
                self._write(account, state.snapshot, now, None, "in_flight")
                response = await asyncio.wait_for(
                    self._request(account, client), REQUEST_TIMEOUT_SECONDS
                )
                if response.status_code in {401, 403}:
                    error = _AUTH_ERROR
                elif response.status_code == 429:
                    error = _RATE_LIMITED_ERROR
                elif response.status_code != 200:
                    error = "provider error; retry later"
                else:
                    snapshot = normalize_usage(account.provider, response.json(), now)
                    self._write(account, snapshot, now, None, "succeeded", finished=now)
                    return UsageState(snapshot, "now", None, now)
            except asyncio.CancelledError:
                self._write_failed(account, state, now, "refresh canceled; retry")
                raise
            except (httpx.HTTPError, TimeoutError):
                error = _NETWORK_ERROR
            except AccountCredentialLockTimeoutError:
                raise
            except CredentialReadError as exc:
                if exc.errno in (errno.EMFILE, errno.ENFILE):
                    raise  # nothing was read; the next account would fail the same way
                error = _UNREADABLE_ERROR
            except RuntimeError as exc:
                error = _token_failure_label(exc)
            except (TypeError, ValueError, json.JSONDecodeError):
                error = "invalid usage response; retry later"
            self._write_failed(account, state, now, error)
            return UsageState(state.snapshot, usage_freshness(state.snapshot, now), error, now)

    async def _request(
        self, account: AccountId, client: httpx.AsyncClient
    ) -> httpx.Response:
        from ..codex import CodexCredentialDriver
        from ..providers.anthropic import AnthropicCredentialDriver
        from .store import AccountCredentials, credential_wait_timeout_seconds

        driver = (
            AnthropicCredentialDriver()
            if account.provider == "anthropic"
            else CodexCredentialDriver()
        )
        credentials = AccountCredentials(self.store, account, driver)
        token = await credentials.access_token(
            client, lock_timeout=credential_wait_timeout_seconds()
        )
        headers = credentials.auth_headers(token)
        headers["accept"] = "application/json"
        if account.provider == "anthropic":
            headers.update(
                {
                    "anthropic-beta": credentials.beta_header(),
                    "user-agent": "claude-code",
                }
            )
            endpoint = "https://api.anthropic.com/api/oauth/usage"
        else:
            headers["user-agent"] = "codex-cli"
            endpoint = "https://chatgpt.com/backend-api/wham/usage"
        return await client.get(endpoint, headers=headers)

    def _write_failed(
        self, account: AccountId, state: UsageState, now: datetime, error: str | None
    ) -> None:
        try:
            self._write(account, state.snapshot, now, error, "failed", finished=now)
        except CredentialReadError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                raise
            # the account directory is unreadable, so it cannot hold the failed row

    def _write(
        self,
        account: AccountId,
        snapshot: UsageSnapshot | None,
        attempt: datetime,
        error: str | None,
        outcome: str,
        *,
        finished: datetime | None = None,
    ) -> None:
        value: dict[str, Any] = {
            "version": 1,
            "captured_at": None,
            "source": None,
            "windows": [],
            "last_started_at": _iso(attempt),
            "last_finished_at": _iso(finished) if finished else None,
            "outcome": outcome,
            "last_error": error,
        }
        if snapshot is not None:
            value.update(_snapshot_json(snapshot))
            # Releases before ZETA-531 reject unknown window kinds but skip unknown
            # top-level keys, so per-model windows live in their own key. Its own
            # captured_at lets a reader drop it after an older release's refresh.
            value["model_windows"] = {
                "captured_at": value["captured_at"],
                "windows": value["model_windows"],
            }
        data = (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode()
        self.store._write_usage_bytes(account, data)



class UsageRefresher:
    """Keep one home's usage cache fresh while a TUI or serve root runs.

    One background run at a time, off the event loop; ``refresh_stale``'s file
    lock and freshness window bound the request rate across processes.
    """

    def __init__(self, store: AccountStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._stopped = False
        self._task: asyncio.Task[None] | None = None
        self._run: asyncio.Future[None] | None = None
        self._inner: tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]] | None = None

    def start(self) -> None:
        """Start the periodic refresh once; later calls and calls after stop do nothing."""
        if self._task is None and not self._stopped:
            self._task = asyncio.get_running_loop().create_task(self._periodic(), name="usage refresher")

    def stop(self) -> None:
        """Cancel the periodic task and any refresh in flight without waiting."""
        with self._lock:
            self._stopped = True
            if self._inner is not None:
                loop, task = self._inner
                loop.call_soon_threadsafe(task.cancel)
        if self._task is not None:
            self._task.cancel()

    async def join(self) -> None:
        """Wait a bounded time for the refresh thread; a stuck lock wait ends on its own timeout."""
        pending = {future for future in (self._task, self._run) if future is not None}
        if pending:
            await asyncio.wait(pending, timeout=BACKGROUND_STOP_WAIT_SECONDS)

    async def _periodic(self) -> None:
        while True:
            # wait first: startup sends no request, and short runs (-p, tests) send none
            await asyncio.sleep(BACKGROUND_REFRESH_SECONDS)
            self._run = run = asyncio.ensure_future(asyncio.to_thread(asyncio.run, self._refresh()))
            run.add_done_callback(_consume_result)
            try:
                await asyncio.shield(run)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed run must not end the refresher
                # the type only: an exception message can carry response text
                logger.warning("background usage refresh failed: %s", type(exc).__name__)

    async def _refresh(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._inner = (asyncio.get_running_loop(), asyncio.current_task())  # type: ignore[assignment]
        try:
            await AccountUsage(self._store).refresh_stale(background=True)
        finally:
            with self._lock:
                self._inner = None


def _consume_result(future: asyncio.Future[None]) -> None:
    # the periodic task may be cancelled first; nothing else reads this result
    if not future.cancelled():
        future.exception()

def _token_failure_label(exc: RuntimeError) -> str:
    """Name a failed access-token step; only a rejected login says log in again."""
    from ..codex import CodexAuthError, CodexHTTPError
    from ..providers.anthropic_errors import AnthropicAuthError, AnthropicHTTPError

    if isinstance(exc, (CodexHTTPError, AnthropicHTTPError)):
        # the token endpoint was unreachable or answered 429/5xx/another 4xx;
        # 401 and recognized 400 refresh rejections raise login-required errors instead
        if exc.status_code is None:
            return _NETWORK_ERROR
        return _RATE_LIMITED_ERROR if exc.status_code == 429 else "provider error; retry later"
    if isinstance(exc, (CodexAuthError, AnthropicAuthError)):
        return _AUTH_ERROR
    return "internal refresh error; retry or restart zeta"


def clear_auth_error(store: AccountStore, account: AccountId) -> None:
    """Drop a rejected-login label once a new login is saved; keep other failures.

    Network, rate-limit, and provider failures do not depend on the login, so a
    new login does not fix them and their labels stay until the next refresh.
    """

    with store.usage_guard(account):
        raw = store._read_usage_bytes(account)
        if raw is None:
            return
        try:
            value = json.loads(raw)
        except ValueError:  # includes bad UTF-8; read_usage already shows it as invalid
            return
        if not isinstance(value, dict) or value.get("last_error") != _AUTH_ERROR:
            return
        value["last_error"] = None
        data = (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode()
        store._write_usage_bytes(account, data)


def record_usage_snapshot(
    store: AccountStore, account: AccountId, snapshot: UsageSnapshot, captured_at: datetime
) -> None:
    """Persist normalized provider usage under the account lock."""

    with store.usage_guard(account):
        AccountUsage(store)._write(account, snapshot, captured_at, None, "succeeded", finished=captured_at)


def format_usage_lines(state: UsageState) -> tuple[str, ...]:
    if state.known_exhausted() and state.snapshot is not None:
        spent = max(
            (window for window in state.snapshot.windows if window.used_percent >= 100),
            key=lambda window: window.resets_at,
        )
        return (f"limit reached · {_reset_text(spent)}",)
    if state.snapshot is None:
        lines = ["usage unknown"]
    else:
        now = datetime.now().astimezone()
        lines = []
        for window in (*state.snapshot.windows, *state.snapshot.model_windows):
            percent = f"{window.used_percent:g}%"
            lines.append(f"{_window_label(window)} {percent} · {_reset_text(window, now=now)}")
        lines.append(state.freshness)
    if state.error:
        lines.append(f"refresh failed: {state.error}")
    return tuple(lines)


def _reset_text(window: UsageWindow, *, now: datetime | None = None) -> str:
    """Say "resets <time>", or that the provider gave none: a probe time is not a reset."""
    if not window.reset_known:
        return "no reset time from the provider"
    current = now or datetime.now().astimezone()
    reset = window.resets_at.astimezone()
    return "resets " + (
        reset.strftime("%H:%M")
        if reset.date() == current.date()
        else reset.strftime("%b %d %H:%M").lower()
    )


def _window_label(window: UsageWindow) -> str:
    if window.kind in _ANTHROPIC_MODEL_WINDOWS:
        return f"7d {window.kind.removeprefix('seven_day_')}"
    if window.window_minutes % (24 * 60) == 0:
        return f"{window.window_minutes // (24 * 60)}d"
    if window.window_minutes % 60 == 0:
        return f"{window.window_minutes // 60}h"
    return f"{window.window_minutes}m"


def usage_json(state: UsageState) -> dict[str, object]:
    return {
        "freshness": state.freshness,
        "error": state.error,
        "snapshot": _snapshot_json(state.snapshot) if state.snapshot else None,
    }


def _snapshot_json(snapshot: UsageSnapshot) -> dict[str, object]:
    return {
        "version": 1,
        "captured_at": _iso(snapshot.captured_at),
        "source": snapshot.source,
        "windows": _windows_json(snapshot.windows),
        "model_windows": _windows_json(snapshot.model_windows),
    }


def _windows_json(windows: tuple[UsageWindow, ...]) -> list[dict[str, object]]:
    # `reset_known` is written only as false; absent means the reset is the provider's
    return [
        {
            "kind": window.kind,
            "used_percent": window.used_percent,
            "window_minutes": window.window_minutes,
            "resets_at": _iso(window.resets_at),
            **({} if window.reset_known else {"reset_known": False}),
        }
        for window in windows
    ]


def _snapshot_from_json(value: Mapping[str, object]) -> UsageSnapshot:
    source = value.get("source")
    windows = value.get("windows")
    if source not in {"usage_endpoint", "provider_error"} or not isinstance(windows, list) or not windows:
        raise ValueError
    captured_at = _iso_datetime(value.get("captured_at"))
    return UsageSnapshot(
        captured_at,
        source,
        _windows_from_json(windows, {"five_hour", "seven_day", "primary"}),
        _model_windows_from_json(value.get("model_windows"), captured_at),
    )


def _windows_from_json(windows: list[object], kinds: set[str]) -> tuple[UsageWindow, ...]:
    parsed: list[UsageWindow] = []
    for raw in windows:
        if not isinstance(raw, Mapping):
            raise TypeError
        kind = raw.get("kind")
        minutes = raw.get("window_minutes")
        if kind not in kinds:
            raise ValueError
        if type(minutes) is not int or minutes <= 0:
            raise ValueError
        parsed.append(
            UsageWindow(
                kind,
                _percent(raw.get("used_percent")),
                minutes,
                _iso_datetime(raw.get("resets_at")),
                raw.get("reset_known") is not False,
            )
        )
    return tuple(parsed)


def _model_windows_from_json(value: object, captured_at: datetime) -> tuple[UsageWindow, ...]:
    """Per-model windows count only when written with the current snapshot.

    An older release refreshes `windows` and `captured_at` but keeps this key as it
    was, so a different `captured_at` means the per-model windows are stale.
    """

    if not isinstance(value, Mapping):
        return ()
    try:
        if _iso_datetime(value.get("captured_at")) != captured_at:
            return ()
        windows = value.get("windows")
        if not isinstance(windows, list):
            return ()
        return _windows_from_json(windows, set(_ANTHROPIC_MODEL_WINDOWS))
    except (TypeError, ValueError):
        return ()


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return value.astimezone(UTC)


def _iso(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")
