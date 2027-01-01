from __future__ import annotations

import asyncio
import base64
import json
import math
import multiprocessing
import os
import threading
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import SPAWN_DEADLINE_SECONDS, wait_ready
from zeta.accounts import (
    AccountCredentialLockTimeoutError,
    AccountCredentials,
    AccountId,
    AccountStore,
)
from zeta.accounts import usage as usage_module
from zeta.accounts.usage import (
    AccountUsage,
    UsageSnapshot,
    UsageWindow,
    format_usage_lines,
    normalize_usage,
    read_usage,
    usage_freshness,
    usage_json,
)
from zeta.oauth import OAuthTokens
from zeta.providers.anthropic_errors import AnthropicAuthError

FIXTURES = Path(__file__).parent / "fixtures" / "usage"
NOW = datetime(2026, 10, 22, 16, 0, tzinfo=UTC)


def _fixture(name: str) -> object:
    return json.loads((FIXTURES / name).read_text())["response"]


def _tokens() -> OAuthTokens:
    payload = base64.urlsafe_b64encode(
        json.dumps(
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": "account-test"
                }
            }
        ).encode()
    ).decode().rstrip("=")
    return OAuthTokens(f"e30.{payload}.signature", "refresh", 9_999_999_999)


def _seed(store: AccountStore, *accounts: AccountId) -> None:
    for account in accounts:
        named_account_credentials(store.home, account.provider, account.name).save(_tokens())


_SAVED_DURING_REQUEST = OAuthTokens("saved-during-request", "refresh", 9_999_999_999)


def _save_account_token(
    home: str,
    account: AccountId,
    result: multiprocessing.queues.Queue,
    ready: multiprocessing.synchronize.Event,
) -> None:
    from zeta.accounts import AccountCredentials

    publish = AccountCredentials._publish

    def report_publish(self: AccountCredentials, *args: object) -> None:
        publish(self, *args)
        result.put("published")

    AccountCredentials._publish = report_publish  # type: ignore[method-assign]
    ready.set()
    try:
        named_account_credentials(home, account.provider, account.name).save(
            _SAVED_DURING_REQUEST, lock_timeout=0.1
        )
        result.put("saved")
    except Exception as exc:  # noqa: BLE001 - return child failure to the parent
        result.put((type(exc).__name__, str(exc)))


def test_anthropic_fixture_normalizes_five_hour_and_seven_day() -> None:
    snapshot = normalize_usage("anthropic", _fixture("anthropic_oauth_usage.json"), NOW)

    assert snapshot == UsageSnapshot(
        captured_at=NOW,
        source="usage_endpoint",
        windows=(
            UsageWindow(
                "five_hour",
                3.0,
                300,
                datetime(2026, 10, 22, 18, 49, 59, 770796, tzinfo=UTC),
            ),
            UsageWindow(
                "seven_day",
                21.0,
                10_080,
                datetime(2026, 10, 28, 14, 59, 59, 770826, tzinfo=UTC),
            ),
        ),
    )


def _per_model_usage() -> dict[str, object]:
    """The recorded usage reply with the per-model weekly windows filled in.

    The recorded fixture has `seven_day_opus` and `seven_day_sonnet` null; a
    filled window has the same shape as `seven_day` in the same reply.
    """

    payload = _fixture("anthropic_oauth_usage.json")
    assert isinstance(payload, dict)
    seven_day = payload["seven_day"]
    payload["seven_day_opus"] = {**seven_day, "utilization": 100.0}
    payload["seven_day_sonnet"] = {**seven_day, "utilization": 7.0}
    return payload


def test_per_model_weekly_windows_reach_status_serve_and_tui(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    usage = AccountUsage(
        store,
        clock=lambda: NOW,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=_per_model_usage())
        ),
    )
    asyncio.run(usage.refresh_stale())
    state = read_usage(store, account, now=NOW)

    snapshot = usage_json(state)["snapshot"]
    assert isinstance(snapshot, dict)
    reset = "2026-10-28T14:59:59.770826Z"
    assert snapshot.get("model_windows") == [
        {"kind": "seven_day_opus", "used_percent": 100.0, "window_minutes": 10_080, "resets_at": reset},
        {"kind": "seven_day_sonnet", "used_percent": 7.0, "window_minutes": 10_080, "resets_at": reset},
    ], "per-model weekly windows from the usage endpoint reach the snapshot"
    assert [window["kind"] for window in snapshot["windows"]] == ["five_hour", "seven_day"]
    lines = format_usage_lines(state)
    assert any(line.startswith("7d opus 100% · resets ") for line in lines), lines
    # one spent model window does not make the whole account exhausted
    assert not state.known_exhausted(NOW)

    # releases before ZETA-531 reject unknown kinds in `windows` but skip unknown
    # top-level keys, so the stored `windows` keep only the kinds they accept
    record = _usage_record(store, account)
    assert {window["kind"] for window in record["windows"]} == {"five_hour", "seven_day"}
    # an older release's refresh rewrites `windows` and `captured_at` and keeps the
    # per-model key as it was: the stale per-model windows are then dropped
    later = NOW + timedelta(minutes=20)
    record["captured_at"] = later.isoformat()
    store._write_usage_bytes(account, json.dumps(record).encode())
    stale = read_usage(store, account, now=later)
    assert stale.snapshot is not None
    assert stale.snapshot.model_windows == ()
    assert [window.kind for window in stale.snapshot.windows] == ["five_hour", "seven_day"]


def test_malformed_per_model_window_is_unknown_not_a_failed_refresh() -> None:
    payload = _per_model_usage()
    payload["seven_day_opus"] = {"utilization": "full", "resets_at": None}
    snapshot = normalize_usage("anthropic", payload, NOW)
    assert [window.kind for window in snapshot.model_windows] == ["seven_day_sonnet"]
    assert [window.kind for window in snapshot.windows] == ["five_hour", "seven_day"]


def test_codex_fixture_normalizes_primary() -> None:
    snapshot = normalize_usage("codex", _fixture("codex_wham_usage.json"), NOW)

    assert snapshot.windows == (
        UsageWindow(
            "primary",
            6.0,
            10_080,
            datetime.fromtimestamp(1_793_251_485, UTC),
        ),
    )


def test_rejects_out_of_range_nonfinite_and_unknown_values() -> None:
    base = {
        "five_hour": {"utilization": 10, "resets_at": "2026-10-22T18:00:00Z"},
        "seven_day": {"utilization": 20, "resets_at": "2026-10-29T18:00:00Z"},
    }
    invalid = [
        {**base, "five_hour": {**base["five_hour"], "utilization": -1}},
        {**base, "five_hour": {**base["five_hour"], "utilization": 101}},
        {**base, "five_hour": {**base["five_hour"], "utilization": math.nan}},
        {**base, "five_hour": {"resets_at": "2026-10-22T18:00:00Z"}},
        {**base, "five_hour": {**base["five_hour"], "resets_at": "unknown"}},
    ]
    for value in invalid:
        with pytest.raises(ValueError):
            normalize_usage("anthropic", value, NOW)
    with pytest.raises(ValueError):
        normalize_usage("other", base, NOW)


def test_usage_write_after_logout_does_not_recreate_account_directory(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("codex", "work")
    _seed(store, account)
    with store.usage_guard(account):
        AccountUsage(store)._write(account, None, NOW, None, "in_flight")

    store.logout(account, sessions_root=tmp_path / "sessions")
    # a usage refresh that started before the logout finishes after it
    with store.usage_guard(account):
        AccountUsage(store)._write(account, None, NOW, None, "succeeded", finished=NOW)

    assert not (tmp_path / "accounts" / account.provider / account.name).exists()
    assert store.list() == []


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(401), "authentication failed; log in again"),
        (httpx.Response(429), "rate limited; retry later"),
        (httpx.Response(200, json={"changed": True}), "invalid usage response; retry later"),
    ],
)
def test_failed_refresh_keeps_previous_snapshot_and_reports_safe_error(
    tmp_path: Path, response: httpx.Response, expected: str
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    good = _fixture("anthropic_oauth_usage.json")
    replies = iter((httpx.Response(200, json=good), response))
    usage = AccountUsage(
        store,
        clock=lambda: NOW,
        transport=httpx.MockTransport(lambda request: next(replies)),
    )
    assert asyncio.run(usage.refresh_stale())[account].error is None

    later = NOW + timedelta(minutes=16)
    usage = AccountUsage(
        store,
        clock=lambda: later,
        transport=httpx.MockTransport(lambda request: next(replies)),
    )
    result = asyncio.run(usage.refresh_stale())[account]

    assert result.error == expected
    assert format_usage_lines(result)[-1] == f"refresh failed: {expected}"
    assert usage_json(result)["error"] == expected
    assert result.snapshot is not None
    assert result.snapshot.captured_at == NOW
    assert expected in store.list_display()[0].usage.error
    assert asyncio.run(usage.refresh_stale()) == {}


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (AnthropicAuthError("expired"), "authentication failed; log in again"),
        (httpx.ConnectError("offline"), "network error; check your connection and retry"),
        (RuntimeError("internal canary"), "internal refresh error; retry or restart zeta"),
    ],
)
def test_refresh_exception_labels_are_safe_and_actionable_on_tui_and_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, expected: str
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    usage = AccountUsage(store, clock=lambda: NOW)

    async def fail_request(*args: object) -> httpx.Response:
        raise failure

    monkeypatch.setattr(usage, "_request", fail_request)
    state = asyncio.run(usage.refresh_stale())[account]

    assert state.error == expected
    assert format_usage_lines(state)[-1] == f"refresh failed: {expected}"
    assert usage_json(state)["error"] == expected


def test_successful_refresh_clears_previous_failure_label(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    replies = iter(
        (
            httpx.Response(429),
            httpx.Response(200, json=_fixture("anthropic_oauth_usage.json")),
        )
    )

    failed = asyncio.run(
        AccountUsage(
            store,
            clock=lambda: NOW,
            transport=httpx.MockTransport(lambda request: next(replies)),
        ).refresh_stale()
    )[account]
    succeeded = asyncio.run(
        AccountUsage(
            store,
            clock=lambda: NOW + timedelta(minutes=2),
            transport=httpx.MockTransport(lambda request: next(replies)),
        ).refresh_stale()
    )[account]

    assert failed.error == "rate limited; retry later"
    assert succeeded.error is None
    assert read_usage(store, account, now=NOW + timedelta(minutes=2)).error is None


def test_refresh_is_sequential_one_request_per_account_and_respects_cooldown(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    accounts = (AccountId("anthropic", "a"), AccountId("codex", "b"))
    _seed(store, *accounts)
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        payload = (
            _fixture("anthropic_oauth_usage.json")
            if "anthropic" in request.url.host
            else _fixture("codex_wham_usage.json")
        )
        return httpx.Response(200, json=payload)

    usage = AccountUsage(
        store,
        clock=lambda: NOW,
        transport=httpx.MockTransport(handler),
    )
    first = asyncio.run(usage.refresh_stale())
    second = asyncio.run(usage.refresh_stale())

    assert list(first) == list(accounts)
    assert second == {}
    assert requested == [
        "https://api.anthropic.com/api/oauth/usage",
        "https://chatgpt.com/backend-api/wham/usage",
    ]


@pytest.mark.asyncio
async def test_usage_request_does_not_hold_lifecycle_lock(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("codex", "work")
    _seed(store, account)
    request_started = asyncio.Event()
    release_request = asyncio.Event()

    async def handler(_request: httpx.Request) -> httpx.Response:
        request_started.set()
        await await_or_fail(
            release_request.wait(), what="release gated usage request"
        )
        return httpx.Response(200, json=_fixture("codex_wham_usage.json"))

    usage = AccountUsage(
        store,
        clock=lambda: NOW,
        transport=httpx.MockTransport(handler),
    )
    refresh_task = asyncio.create_task(usage.refresh_stale())
    context = multiprocessing.get_context("spawn")
    result = context.Queue()
    saver_ready = context.Event()
    saver = context.Process(
        target=_save_account_token,
        args=(str(tmp_path), account, result, saver_ready),
    )
    try:
        await await_or_fail(request_started.wait(), what="usage request to start")
        saver.start()
        await await_or_fail(
            asyncio.to_thread(wait_ready, saver_ready, what="token saver process"),
            timeout=SPAWN_DEADLINE_SECONDS + 5,
            what="token saver process to start",
        )
        published = await await_or_fail(
            asyncio.to_thread(result.get, True, 10),
            what="token publish during usage request",
        )
        assert published == "published"
        credentials = named_account_credentials(tmp_path, account.provider, account.name)
        assert await await_or_fail(
            asyncio.to_thread(credentials.read), what="read published token"
        ) == _SAVED_DURING_REQUEST
        # the save then waits on usage.lock to clear a stale login error
        release_request.set()
        saved = await await_or_fail(
            asyncio.to_thread(result.get, True, 10),
            what="token save after the usage request ended",
        )
        assert saved == "saved"
    finally:
        release_request.set()
        await await_or_fail(refresh_task, what="usage refresh cleanup")
        if saver.pid is not None and saver.is_alive():
            saver.kill()
        if saver.pid is not None:
            saver.join(timeout=5)
            saver.close()
        result.close()
        result.join_thread()


@pytest.mark.asyncio
async def test_refresh_has_total_deadline_and_releases_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    monkeypatch.setattr("zeta.accounts.usage.REQUEST_TIMEOUT_SECONDS", 0.05)

    response_started = asyncio.Event()
    real_wait_for = asyncio.wait_for

    async def budget_after_response(request, timeout):
        # Start the 50 ms total budget once the body drips, not while locks and tokens load.
        request = asyncio.ensure_future(request)
        started = asyncio.ensure_future(asyncio.wait_for(response_started.wait(), 10))
        try:
            await asyncio.wait(
                {request, started}, timeout=10, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            started.cancel()
        return await real_wait_for(request, timeout)

    monkeypatch.setattr(
        usage_module,
        "asyncio",
        SimpleNamespace(**(vars(asyncio) | {"wait_for": budget_after_response})),
    )

    class Drip(httpx.AsyncByteStream):
        async def __aiter__(self):
            response_started.set()
            yield b"x"
            await asyncio.wait_for(asyncio.Event().wait(), 10)

        async def aclose(self) -> None:
            pass

    usage = AccountUsage(
        store,
        clock=lambda: NOW,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Drip())
        ),
    )
    result = (await await_or_fail(usage.refresh_stale(), what="usage refresh"))[account]

    assert response_started.is_set()
    assert result.error == "network error; check your connection and retry"

    def acquire_all_locks() -> None:
        with store.lifecycle_guard(account), store.usage_guard(account):
            pass

    await asyncio.to_thread(acquire_all_locks)


def test_lock_failure_keeps_account_and_reports_when_to_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)

    @contextmanager
    def locked(*args: object, **kwargs: object):
        raise AccountCredentialLockTimeoutError(account)
        yield

    monkeypatch.setattr(store, "lifecycle_guard", locked)
    state = asyncio.run(AccountUsage(store, clock=lambda: NOW).refresh_stale())[account]

    assert store.list() == [account]
    assert state.error == "account busy; retry after the other account operation finishes"


def test_canceled_refresh_keeps_account_and_records_retry_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    started = asyncio.Event()

    async def block_request(*args: object) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    usage = AccountUsage(store, clock=lambda: NOW)
    monkeypatch.setattr(usage, "_request", block_request)

    async def cancel_refresh() -> None:
        task = asyncio.create_task(usage.refresh_stale())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_refresh())

    assert store.list() == [account]
    assert read_usage(store, account, now=NOW).error == "refresh canceled; retry"


def test_a_cancel_during_the_success_write_keeps_the_fresh_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    usage = AccountUsage(store, clock=lambda: NOW)

    async def succeed(*args: object) -> httpx.Response:
        return httpx.Response(200, json=_fixture("anthropic_oauth_usage.json"))

    # test-contract: seam the provider answers at once
    monkeypatch.setattr(usage, "_request", succeed)
    writing, release = threading.Event(), threading.Event()
    write = usage._write

    def parked_write(*args: object, **kwargs: object) -> None:
        if args[4] == "succeeded":
            writing.set()
            release.wait(hang_guard())
        write(*args, **kwargs)

    # test-contract: seam hold the success write on its thread while the refresh is canceled
    monkeypatch.setattr(usage, "_write", parked_write)

    async def cancel_during_write() -> None:
        task = asyncio.create_task(usage.refresh_stale())
        try:
            assert await asyncio.to_thread(writing.wait, hang_guard()), "the success write never started"
            task.cancel()  # cancels the shielded wait at once; the write is still parked
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="the canceled refresh")

    asyncio.run(cancel_during_write())

    state = read_usage(store, account, now=NOW)
    assert state.error is None, f"a cancel after the fetch must not overwrite the fresh row: {state.error!r}"
    assert state.snapshot is not None


def _write_in_flight(store: AccountStore, account: AccountId, started: datetime) -> None:
    store._write_usage_bytes(
        account,
        (
            json.dumps(
                {
                    "version": 1,
                    "captured_at": NOW.isoformat(),
                    "source": "usage_endpoint",
                    "windows": [
                        {
                            "kind": "five_hour",
                            "used_percent": 1,
                            "window_minutes": 300,
                            "resets_at": "2026-10-22T18:00:00Z",
                        }
                    ],
                    "last_started_at": started.isoformat(),
                    "last_finished_at": None,
                    "outcome": "in_flight",
                    "last_error": None,
                }
            )
            + "\n"
        ).encode(),
    )


def test_abandoned_in_flight_attempt_shows_safe_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    monkeypatch.setattr("zeta.accounts.usage.REQUEST_TIMEOUT_SECONDS", 0.05)
    _write_in_flight(store, account, NOW - timedelta(seconds=2))

    state = read_usage(store, account, now=NOW)
    assert state.error == "network error; check your connection and retry"


def test_active_in_flight_attempt_is_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    monkeypatch.setattr("zeta.accounts.usage.REQUEST_TIMEOUT_SECONDS", 15)
    _write_in_flight(store, account, NOW)

    state = read_usage(store, account, now=NOW)
    assert state.error is None


def test_freshness_now_stale_unknown() -> None:
    snapshot = UsageSnapshot(NOW, "usage_endpoint", ())
    assert usage_freshness(snapshot, NOW + timedelta(minutes=15)) == "now"
    assert usage_freshness(snapshot, NOW + timedelta(minutes=15, seconds=1)) == "stale"
    assert usage_freshness(None, NOW) == "usage unknown"


def test_usage_write_is_atomic_and_display_read_is_lock_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    replacements: list[tuple[object, object]] = []
    original_replace = os.replace

    def replace(source: object, target: object, **kwargs: object) -> None:
        replacements.append((source, target))
        original_replace(source, target, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    usage = AccountUsage(
        store,
        clock=lambda: NOW,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json=_fixture("anthropic_oauth_usage.json")
            )
        ),
    )
    asyncio.run(usage.refresh_stale())
    usage_path = tmp_path / "accounts" / "anthropic" / "work" / "usage.json"
    assert usage_path.stat().st_mode & 0o777 == 0o600
    assert any(target == "usage.json" for _, target in replacements)

    monkeypatch.setattr(
        AccountStore,
        "usage_guard",
        lambda *args, **kwargs: pytest.fail("display read took usage lock"),
    )
    display = store.list_display()[0]
    assert display.usage.snapshot is not None


_AUTH_FAILED = "authentication failed; log in again"


def _record_failure(store: AccountStore, account: AccountId, reply: object) -> str | None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, httpx.Response)
        return reply

    usage = AccountUsage(store, clock=lambda: NOW, transport=httpx.MockTransport(handler))
    return asyncio.run(usage.refresh_stale())[account].error


def _usage_record(store: AccountStore, account: AccountId) -> dict[str, object]:
    raw = store._read_usage_bytes(account)
    assert raw is not None
    return json.loads(raw)


def test_new_login_clears_only_that_accounts_auth_error(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    account, other = AccountId("anthropic", "work"), AccountId("anthropic", "home")
    _seed(store, account, other)
    assert _record_failure(store, account, httpx.Response(401)) == _AUTH_FAILED
    assert read_usage(store, other, now=NOW).error == _AUTH_FAILED
    before = _usage_record(store, account)

    named_account_credentials(store.home, "anthropic", "work").save(_tokens())

    rows = {item.account: item.usage for item in store.list_display()}
    assert rows[account].error is None, "a new login must clear the rejected-login label"
    assert _usage_record(store, account) == {**before, "last_error": None}
    assert rows[other].error == _AUTH_FAILED


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (httpx.ConnectError("offline"), "network error; check your connection and retry"),
        (httpx.Response(429), "rate limited; retry later"),
        (httpx.Response(503), "provider error; retry later"),
    ],
)
def test_new_login_keeps_failures_that_do_not_depend_on_the_login(
    tmp_path: Path, reply: object, expected: str
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("codex", "work")
    _seed(store, account)
    assert _record_failure(store, account, reply) == expected
    before = _usage_record(store, account)

    named_account_credentials(store.home, "codex", "work").save(_tokens())

    assert _usage_record(store, account) == before
    assert read_usage(store, account, now=NOW).error == expected


@pytest.mark.asyncio
async def test_login_during_a_usage_refresh_waits_and_clears_the_old_login_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    requested, release = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        requested.set()
        await await_or_fail(release.wait(), what="release gated usage request")
        return httpx.Response(401)  # the old login's token was rejected

    usage = AccountUsage(store, clock=lambda: NOW, transport=httpx.MockTransport(handler))
    refresh = asyncio.create_task(usage.refresh_stale())
    credentials = named_account_credentials(store.home, "anthropic", "work")
    new_tokens = OAuthTokens("new-access", "new-refresh", 9_999_999_999)
    published = threading.Event()
    publish = AccountCredentials._publish

    def report_publish(self: AccountCredentials, *args: object) -> None:
        publish(self, *args)
        published.set()

    # test-contract: seam the publish step is the only signal that the login passed its credential locks
    monkeypatch.setattr(AccountCredentials, "_publish", report_publish)
    login: asyncio.Task[None] | None = None
    try:
        await await_or_fail(requested.wait(), what="usage request to start")
        login = asyncio.create_task(asyncio.to_thread(credentials.save, new_tokens))
        assert await await_or_fail(
            asyncio.to_thread(published.wait, 10), what="login to publish its tokens"
        )
        assert not login.done(), "the login must wait for the in-flight usage refresh"
        release.set()
        assert (await await_or_fail(refresh, what="usage refresh"))[account].error == _AUTH_FAILED
        await await_or_fail(login, what="login save")
    finally:
        release.set()
        for task in (refresh, login):
            if task is not None and not task.done():
                task.cancel()
    assert read_usage(store, account, now=NOW).error is None


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (httpx.ConnectError("offline"), "network error; check your connection and retry"),
        (httpx.Response(503), "provider error; retry later"),
        (httpx.Response(429), "rate limited; retry later"),
        (httpx.Response(401), _AUTH_FAILED),
        (httpx.Response(400, json={"error": "invalid_grant"}), _AUTH_FAILED),
    ],
)
@pytest.mark.parametrize("provider", ["anthropic", "codex"])
def test_token_refresh_failure_says_log_in_again_only_when_the_login_is_rejected(
    tmp_path: Path, provider: str, reply: object, expected: str
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId(provider, "work")
    expired = replace(_tokens(), expires_at=1)
    named_account_credentials(store.home, provider, "work").save(expired)

    assert _record_failure(store, account, reply) == expected
    assert read_usage(store, account, now=NOW).error == expected


def _refresh_at(
    store: AccountStore, now: datetime, reply: httpx.Response, *, background: bool
) -> dict[AccountId, object]:
    usage = AccountUsage(
        store, clock=lambda: now, transport=httpx.MockTransport(lambda request: reply)
    )
    return asyncio.run(usage.refresh_stale(background=background))


def test_background_refresh_skips_rejected_login_and_explicit_refresh_retries(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    later = NOW + timedelta(hours=1)
    good = httpx.Response(200, json=_fixture("anthropic_oauth_usage.json"))

    assert _refresh_at(store, NOW, httpx.Response(401), background=True)[account].error == (
        "authentication failed; log in again"
    )
    assert _refresh_at(store, later, good, background=True) == {}
    assert read_usage(store, account, now=later).error == "authentication failed; log in again"
    assert _refresh_at(store, later, good, background=False)[account].error is None


def test_background_refresh_backs_off_fifteen_minutes_after_rate_limit(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    _seed(store, account)
    good = httpx.Response(200, json=_fixture("anthropic_oauth_usage.json"))
    assert _refresh_at(store, NOW, httpx.Response(429), background=True)[account].error == (
        "rate limited; retry later"
    )

    assert _refresh_at(store, NOW + timedelta(minutes=14), good, background=True) == {}
    assert _refresh_at(store, NOW + timedelta(minutes=15), good, background=True)[account].error is None
    # an explicit refresh keeps the 60 s cooldown after a 429
    assert _refresh_at(store, NOW + timedelta(minutes=40), httpx.Response(429), background=False)
    assert _refresh_at(store, NOW + timedelta(minutes=41), good, background=False)[account].error is None


@pytest.mark.asyncio
async def test_root_starts_one_background_refresh_and_close_cancels_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.accounts.home import AccountHomes

    account = AccountId("anthropic", "work")
    _seed(AccountStore(tmp_path), account)
    requests: list[str] = []
    request_started = threading.Event()

    async def blocked(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        del self
        requests.append(str(request.url))
        if request.url.path == "/api/oauth/usage":
            request_started.set()
        # only the root's stop ends this request
        await await_or_fail(asyncio.Event().wait(), timeout=60, what="root stop to cancel the request")
        raise AssertionError("unreachable")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked)
    monkeypatch.setattr(usage_module, "BACKGROUND_REFRESH_SECONDS", 0)
    homes = AccountHomes()
    home = await asyncio.to_thread(homes.open, tmp_path)
    closed = False
    try:
        home.start_refresh()
        home.start_refresh()
        assert await await_or_fail(
            asyncio.to_thread(request_started.wait, hang_guard()), what="background usage request"
        )
        home.start_refresh()
        await await_or_fail(homes.close(), what="account homes close")
        closed = True
        # the listing refresher's own request runs at start too; usage sends exactly one
        assert [url for url in requests if "/v1/models" not in url] == ["https://api.anthropic.com/api/oauth/usage"]
        assert read_usage(home.store, account).error == "refresh canceled; retry"
        assert not [task for task in asyncio.all_tasks() if task.get_name() == "usage refresher"]
    finally:
        if not closed:
            await await_or_fail(homes.close(), what="account homes cleanup")
