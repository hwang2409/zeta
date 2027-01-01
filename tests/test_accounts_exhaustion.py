from __future__ import annotations

import asyncio
import base64
import faulthandler
import inspect
import json
import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import zeta.server.accounts as server_accounts
import zeta.tui.slash_handlers as tui_slash_handlers
from tests.support.branch_reads import branch_entries, branch_messages
from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta.accounts import (
    AccountId,
    AccountStore,
    AccountUsage,
    SessionAccountContext,
)
from zeta.accounts.availability import AccountDisplay
from zeta.accounts.exhaustion import (
    SubscriptionLimit,
    classify_subscription_limit,
)
from zeta.accounts.home import AccountHome
from zeta.accounts.status import recovery_alternatives
from zeta.accounts.usage import (
    UsageSnapshot,
    UsageState,
    UsageWindow,
    format_usage_lines,
    read_usage,
    record_usage_snapshot,
)
from zeta.core.session import SessionError, SessionManager
from zeta.core.store import ConversationStore
from zeta.oauth import OAuthTokens
from zeta.protocol.types import MessageOrigin, MessageRole, StreamEventType, TextContent
from zeta.providers.codex import CodexBackend
from zeta.providers.completion import CompletionRetryBudget
from zeta.runtime._async_close import CloseFailureReporter, CloseOutcome
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.tui import TUIApp

FIXTURE = (
    Path(__file__).parent
    / "fixtures/usage/codex_responses_429_usage_limit_reached.json"
)
NOW = datetime(2026, 10, 22, 16, 0, tzinfo=UTC)
ACCOUNT = AccountId("codex", "pro")
SATURATED_RACE_TIMEOUT_SECONDS = 10


def _failure(status: int, body: object) -> SimpleNamespace:
    return SimpleNamespace(status_code=status, response_body=json.dumps(body).encode())


def _state(
    percent: float, *, age: timedelta = timedelta(), provider: str = "codex"
) -> UsageState:
    kind = "primary" if provider == "codex" else "five_hour"
    return UsageState(
        UsageSnapshot(
            NOW - age,
            "usage_endpoint",
            (UsageWindow(kind, percent, 10_080, NOW + timedelta(days=1)),),
        ),
        "now" if age <= timedelta(minutes=15) else "stale",
    )


def test_codex_usage_limit_reached_fixture_is_classified() -> None:
    payload = json.loads(FIXTURE.read_text())
    result = classify_subscription_limit(
        "codex", ACCOUNT, _failure(429, {"error": payload["error"]})
    )
    assert result == SubscriptionLimit(
        ACCOUNT, datetime.fromtimestamp(1793082708, UTC), 10080
    )


def test_unknown_429_and_changed_schema_are_not_exhaustion() -> None:
    assert (
        classify_subscription_limit(
            "codex", ACCOUNT, _failure(429, {"error": {"type": "other"}})
        )
        is None
    )
    assert (
        classify_subscription_limit(
            "codex",
            ACCOUNT,
            _failure(
                429,
                {
                    "error": {
                        "type": "usage_limit_reached",
                        "resets_at": "soon",
                        "limit_window_minutes": 10080,
                    }
                },
            ),
        )
        is None
    )
    assert (
        classify_subscription_limit(
            "codex",
            ACCOUNT,
            _failure(
                500,
                {
                    "error": {
                        "type": "usage_limit_reached",
                        "resets_at": 1793082708,
                        "limit_window_minutes": 10080,
                    }
                },
            ),
        )
        is None
    )


def test_anthropic_429_with_codex_shape_is_not_exhaustion() -> None:
    assert (
        classify_subscription_limit(
            "anthropic",
            AccountId("anthropic", "pro"),
            _failure(
                429,
                {
                    "error": {
                        "type": "usage_limit_reached",
                        "resets_at": 1793082708,
                        "limit_window_minutes": 10080,
                    }
                },
            ),
        )
        is None
    )


def test_classified_limit_holds_without_spending_attempts() -> None:
    exhausted = _failure(429, json.loads(FIXTURE.read_text()))
    exhausted.subscription_limit = classify_subscription_limit(
        "codex", ACCOUNT, exhausted
    )
    budget = CompletionRetryBudget()
    budget.start_attempt("completion", 0.0)
    plan = budget.plan(exhausted, 0.0)
    assert plan is not None and plan.is_rate_limit_hold
    assert plan.subscription_limit is exhausted.subscription_limit
    # the fixture reset already passed; the probe floor keeps a re-probe from spinning
    assert plan.delay == 60.0
    assert budget.attempts == 1
    assert budget.plan(SimpleNamespace(status_code=429), 0.0) is not None


def test_limit_marks_account_known_exhausted_until_reset(tmp_path: Path) -> None:
    named_account_credentials(tmp_path, "codex", "pro").save(
        OAuthTokens("access", "refresh", 9_999_999_999)
    )
    store = AccountStore(tmp_path)
    limit = SubscriptionLimit(ACCOUNT, NOW + timedelta(hours=1), 10080)
    state = limit.usage_state(NOW)
    assert state.snapshot is not None
    record_usage_snapshot(store, ACCOUNT, state.snapshot, NOW)

    persisted = read_usage(store, ACCOUNT, now=NOW)
    assert persisted.known_exhausted(NOW)
    assert format_usage_lines(persisted)[0].startswith("7d 100% · resets ")
    assert not persisted.known_exhausted(NOW + timedelta(hours=1, seconds=1))


def _displays(*states: tuple[AccountId, UsageState]) -> list[AccountDisplay]:
    return [AccountDisplay(account, account.name, usage=state) for account, state in states]


def test_offers_switch_only_with_exactly_one_fresh_unexhausted_alternative() -> None:
    a, b, c = AccountId("codex", "a"), AccountId("codex", "b"), AccountId("codex", "c")
    assert recovery_alternatives(a, _displays((a, _state(100)), (b, _state(20))), NOW) == (b,)
    assert recovery_alternatives(a, _displays((a, _state(100))), NOW) == ()
    assert (
        recovery_alternatives(a, _displays((a, _state(100)), (b, _state(20)), (c, _state(30))), NOW)
        == ()
    )
    assert (
        recovery_alternatives(
            a, _displays((a, _state(100)), (b, _state(20, age=timedelta(minutes=16)))), NOW
        )
        == ()
    )
    assert recovery_alternatives(a, _displays((a, _state(100)), (b, _state(100))), NOW) == ()


def test_switch_never_replays_failed_request() -> None:
    # Recovery returns a selection only; the caller must wait for new user input.
    other = AccountId("codex", "other")
    assert recovery_alternatives(
        ACCOUNT, _displays((ACCOUNT, _state(100)), (other, _state(1))), NOW
    ) == (other,)


def test_child_limit_failure_never_switches_parent() -> None:
    limit = SubscriptionLimit(ACCOUNT, NOW + timedelta(hours=1), 10080)
    assert (
        limit.recovery_event(frozen=True, alternatives=(AccountId("codex", "other"),))[
            "action"
        ]
        == "none"
    )


def _codex_token(account_id: str) -> str:
    def encode(value: object) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")

    return ".".join(
        (
            encode({"alg": "none"}),
            encode(
                {
                    "exp": 4_000_000_000,
                    "https://api.openai.com/auth": {"chatgpt_account_id": account_id},
                }
            ),
            encode({"signature": "fixture"}),
        )
    )


def _account_context(
    tmp_path: Path, *, home: Path | None = None,
) -> tuple[SessionAccountContext, object, AccountId, AccountId]:
    tmp_path.mkdir(mode=0o700, exist_ok=True)
    home = home if home is not None else tmp_path / "home"
    advance(home, expected_epoch=0)
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        named_account_credentials(home, account.provider, account.name).save(
            OAuthTokens(_codex_token(account.name), "refresh", 4_000_000_000)
        )
    store = AccountStore(home)
    store.set_default(first)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="gpt-5.6-luna", cwd=tmp_path)
    context = SessionAccountContext.load(home, manager, opened.metadata)
    context.resolve("codex")  # composition pins the active account right after load
    return context, opened, first, second


def _switch_loop(backend: object) -> SimpleNamespace:
    loop = SimpleNamespace(backend=backend)
    loop.current_backend_state = lambda: loop.backend
    loop.prepare_backend_state = lambda prepared: prepared
    loop.apply_backend_state = lambda prepared: setattr(loop, "backend", prepared)
    loop.set_backend = lambda prepared: setattr(loop, "backend", prepared)
    return loop


def _assert_switch_state(
    context: SessionAccountContext,
    account: AccountId,
    backend: object,
    loop: SimpleNamespace,
    *,
    sequence: int,
    boundary: int = 0,
) -> None:
    assert context.manager is not None
    persisted = context.manager.read_metadata(context.metadata.session_id)
    assert persisted.selected_accounts == {"codex": str(account)}
    assert persisted.account_switch_sequences == (
        {"codex": sequence} if sequence else {}
    )
    assert persisted.native_context_boundaries == {"codex": boundary}
    assert context.metadata.to_dict() == persisted.to_dict()
    assert context.snapshot()["codex"] == account
    assert context.switch_sequence == sequence
    assert context.active_provider == "codex"
    assert loop.backend is backend


@pytest.mark.asyncio
async def test_switch_cancelled_during_prepare_changes_nothing(
    tmp_path: Path,
) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    first_backend = object()
    loop = _switch_loop(first_backend)

    def build_backend(_account: AccountId) -> object:
        entered.set()
        assert release.wait(5)
        finished.set()
        return object()

    task = asyncio.create_task(
        context.switch_active(
            loop,
            second,
            boundary=0,
            provider="codex",
            build_backend=build_backend,
        )
    )
    assert await asyncio.to_thread(entered.wait, 1)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert await asyncio.to_thread(finished.wait, 1)

    _assert_switch_state(context, first, first_backend, loop, sequence=0)
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_apply_is_infallible_no_split_when_backend_build_fails(
    tmp_path: Path,
) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    first_backend = object()
    loop = _switch_loop(first_backend)

    second_backend = object()
    loop.prepare_backend_state = lambda _backend: (_ for _ in ()).throw(
        RuntimeError("build failed")
    )

    with pytest.raises(RuntimeError, match="build failed"):
        await context.switch_active(
            loop,
            second,
            boundary=3,
            provider="codex",
            build_backend=lambda _account: second_backend,
        )

    _assert_switch_state(context, first, first_backend, loop, sequence=0)
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_commit_sees_concurrent_writer_converges_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    third = AccountId("codex", "third")
    await asyncio.to_thread(
        named_account_credentials(context.home, third.provider, third.name).save,
        OAuthTokens(_codex_token(third.name), "refresh", 4_000_000_000),
    )
    first_backend = object()
    second_backend = object()
    third_backend = object()
    backends = {second: second_backend, third: third_backend}
    loop = _switch_loop(first_backend)
    assert context.manager is not None
    commit = SessionAccountContext._commit_and_apply

    async def concurrent_commit(self, *args: object, **kwargs: object):
        external = await asyncio.to_thread(
            context.manager.read_metadata, context.metadata.session_id
        )
        await asyncio.to_thread(
            context.manager.record_account_selection,
            external,
            second,
            boundary=7,
            switched=True,
        )
        # test-contract: seam force persistence failure after competing commit
        monkeypatch.setattr(
            context.manager,
            "_write_unlocked",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("persist failed")),
        )
        return await commit(self, *args, **kwargs)

    monkeypatch.setattr(SessionAccountContext, "_commit_and_apply", concurrent_commit)
    await context.switch_active(
        loop,
        third,
        boundary=9,
        provider="codex",
        build_backend=backends.__getitem__,
    )

    persisted = context.manager.read_metadata(context.metadata.session_id)
    assert (
        context.account_state_unknown
        or context.metadata.to_dict() == persisted.to_dict()
    )
    if not context.account_state_unknown:
        assert context.snapshot()["codex"] == second
        assert loop.backend is second_backend
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_persist_failure_keeps_old_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    first_backend = object()
    second_backend = object()
    loop = _switch_loop(first_backend)

    assert context.manager is not None
    monkeypatch.setattr(
        context.manager,
        "_write_unlocked",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("persist failed")),
    )
    await context.switch_active(
        loop,
        second,
        boundary=3,
        provider="codex",
        build_backend=lambda _account: second_backend,
    )

    _assert_switch_state(context, first, first_backend, loop, sequence=0)
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_persist_raises_reread_new_applies_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    first_backend = object()
    second_backend = object()
    loop = _switch_loop(first_backend)
    assert context.manager is not None
    persist = context.manager._write_unlocked

    def publish_then_fail(*args: object, **kwargs: object) -> None:
        persist(*args, **kwargs)
        raise OSError("published then failed")

    monkeypatch.setattr(context.manager, "_write_unlocked", publish_then_fail)
    await context.switch_active(
        loop,
        second,
        boundary=3,
        provider="codex",
        build_backend=lambda _account: second_backend,
    )

    _assert_switch_state(context, second, second_backend, loop, sequence=1, boundary=3)
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_persist_raises_reread_fails_marks_unknown_and_blocks_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    first_backend = FakeBackend([])
    second_backend = FakeBackend([])
    loop = AgentLoop(first_backend, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = context.manager
    loop.session_metadata = context.metadata
    loop.account_context = context
    assert context.manager is not None

    monkeypatch.setattr(
        context.manager,
        "_write_unlocked",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("persist failed")),
    )
    read = context.manager._read
    reads = 0

    def fail_reread(*args: object, **kwargs: object):
        nonlocal reads
        reads += 1
        if reads >= 2:
            raise OSError("reread failed")
        return read(*args, **kwargs)

    monkeypatch.setattr(context.manager, "_read", fail_reread)
    await context.switch_active(
        loop,
        second,
        boundary=3,
        provider="codex",
        build_backend=lambda _account: second_backend,
    )

    assert context.account_state_unknown
    events = [
        event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)
    ]
    assert any(event.type is StreamEventType.ACCOUNT_STATE_UNKNOWN for event in events)
    error = next(event for event in events if event.type is StreamEventType.ERROR)
    assert error.error is not None and "/accounts" in error.error.message
    assert first_backend.calls == []
    assert second_backend.calls == []
    assert loop.backend is first_backend
    assert context.snapshot()["codex"] == first
    opened.store.close()


@pytest.mark.asyncio
async def test_unknown_account_state_rederives_from_disk_on_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    first_backend = FakeBackend([])
    second_backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])
    loop = AgentLoop(first_backend, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = context.manager
    loop.session_metadata = context.metadata
    loop.account_context = context
    assert context.manager is not None
    persist = context.manager._write_unlocked
    read = context.manager._read
    reads = 0

    def publish_then_fail(*args: object, **kwargs: object) -> None:
        persist(*args, **kwargs)
        raise OSError("published then failed")

    def fail_once(*args: object, **kwargs: object):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise OSError("reread failed")
        return read(*args, **kwargs)

    monkeypatch.setattr(context.manager, "_write_unlocked", publish_then_fail)
    monkeypatch.setattr(context.manager, "_read", fail_once)
    await context.switch_active(
        loop,
        second,
        boundary=3,
        provider="codex",
        build_backend=lambda _account: second_backend,
    )
    assert context.account_state_unknown

    events = [
        event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)
    ]

    assert any(event.type is StreamEventType.ACCOUNT_STATE_UNKNOWN for event in events)
    assert len(second_backend.calls) == 1
    assert not context.account_state_unknown
    _assert_switch_state(context, second, second_backend, loop, sequence=1, boundary=3)
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_cancel_during_commit_releases_lock_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    entered = threading.Event()
    release = threading.Event()
    first_backend = object()
    second_backend = object()
    loop = _switch_loop(first_backend)
    assert context.manager is not None
    persist = context.manager._write_unlocked

    def blocked_persist(*args: object, **kwargs: object) -> None:
        entered.set()
        assert release.wait(5)
        persist(*args, **kwargs)

    monkeypatch.setattr(context.manager, "_write_unlocked", blocked_persist)
    task = asyncio.create_task(
        context.switch_active(
            loop,
            second,
            boundary=0,
            provider="codex",
            build_backend=lambda _account: second_backend,
        )
    )
    assert await asyncio.to_thread(entered.wait, 1)
    assert loop.backend is first_backend
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)

    assert context.account_state_unknown
    assert loop.backend is first_backend
    persisted = await asyncio.to_thread(
        context.manager.read_metadata,
        context.metadata.session_id,
        lock_timeout=0.2,
    )
    assert persisted.selected_accounts == {"codex": str(second)}
    opened.store.close()


@pytest.mark.asyncio
async def test_switch_cancel_during_apply_handoff_releases_lock_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    entered = threading.Event()
    release = threading.Event()
    original_handoff = SessionAccountContext._apply_on_loop

    def blocked_handoff(*args: object, **kwargs: object) -> bool:
        entered.set()
        assert release.wait(5)
        return original_handoff(*args, **kwargs)  # type: ignore[arg-type]

    # test-contract: seam force cancellation at the loop-apply boundary
    monkeypatch.setattr(
        SessionAccountContext, "_apply_on_loop", staticmethod(blocked_handoff)
    )
    loop = _switch_loop(object())
    task = asyncio.create_task(
        context.switch_active(
            loop,
            second,
            boundary=3,
            provider="codex",
            build_backend=lambda _account: object(),
        )
    )
    assert await asyncio.to_thread(entered.wait, 1)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)

    assert context.account_state_unknown
    assert context.manager is not None
    await asyncio.to_thread(
        context.manager.read_metadata,
        context.metadata.session_id,
        lock_timeout=0.2,
    )
    opened.store.close()


def _saturated_switch_rename_race(home_value: str, results: object) -> None:
    faulthandler.dump_traceback_later(SATURATED_RACE_TIMEOUT_SECONDS, exit=True)
    results.send(("ready", time.monotonic()))

    async def run() -> None:
        home = Path(home_value)
        context, opened, _first, second = await asyncio.to_thread(
            _account_context, home
        )
        assert context.manager is not None
        event_loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=4)
        rename_futures: list[object] = []
        writers_started = threading.Event()
        writer_count_lock = threading.Lock()
        writer_count = 0
        writer_manager = SessionManager(context.home)

        def rename(index: int) -> object:
            nonlocal writer_count
            with writer_count_lock:
                writer_count += 1
                if writer_count == 4:
                    writers_started.set()
            return writer_manager.rename(context.metadata.session_id, f"rename {index}")

        def queue_renames() -> None:
            event_loop.set_default_executor(executor)
            for index in range(4):
                rename_futures.append(executor.submit(rename, index))

        original_commit = SessionAccountContext._commit_locked

        def commit_then_queue_renames(
            self: SessionAccountContext, *args: object
        ) -> object:
            metadata = original_commit(self, *args)  # type: ignore[arg-type]
            with context.manager._metadata_lock(
                context.metadata.session_id, blocking=False
            ) as directory_fd:
                assert directory_fd is None
            event_loop.call_soon_threadsafe(queue_renames)
            if not writers_started.wait(timeout=10):
                raise AssertionError(
                    "metadata writers did not queue behind the held lock"
                )
            return metadata

        SessionAccountContext._commit_locked = commit_then_queue_renames  # type: ignore[method-assign]
        try:
            await context.switch_active(
                _switch_loop(object()),
                second,
                boundary=3,
                provider="codex",
                build_backend=lambda _account: object(),
            )
            assert len(rename_futures) == 4
            await asyncio.gather(
                *(asyncio.wrap_future(future) for future in rename_futures),
                return_exceptions=True,
            )
        finally:
            SessionAccountContext._commit_locked = original_commit  # type: ignore[method-assign]
            opened.store.close()

    try:
        asyncio.run(run())
    except BaseException as exc:  # noqa: BLE001 - report child failure to parent
        results.send(("result", repr(exc)))
    else:
        results.send(("result", None))
    finally:
        faulthandler.cancel_dump_traceback_later()
        results.close()


def test_switch_releases_lock_with_saturated_metadata_writers(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    results, child_end = context.Pipe(duplex=False)
    process = context.Process(
        target=_saturated_switch_rename_race,
        args=(str(tmp_path / "saturated-race"), child_end),
    )
    started = time.monotonic()
    process.start()
    child_end.close()
    try:
        if not results.poll(60):
            pytest.fail("child did not finish imports within 60 s")
        event, _child_ready = results.recv()
        assert event == "ready"
        startup_seconds = time.monotonic() - started
        process.join(timeout=SATURATED_RACE_TIMEOUT_SECONDS + 1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            pytest.fail(
                f"account switch exceeded its {SATURATED_RACE_TIMEOUT_SECONDS} s "
                "deadline after "
                f"{startup_seconds:.3f} s of child startup"
            )
        assert process.exitcode == 0
        assert results.poll(10)
        event, error = results.recv()
        assert event == "result"
        assert error is None, error
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        results.close()
        process.close()


@pytest.mark.asyncio
async def test_overlapping_writer_cannot_change_disk_between_commit_and_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    third = AccountId("codex", "third")
    await asyncio.to_thread(
        named_account_credentials(context.home, third.provider, third.name).save,
        OAuthTokens(_codex_token(third.name), "refresh", 4_000_000_000),
    )
    assert context.manager is not None
    other_manager = SessionManager(context.home)
    other_metadata = await asyncio.to_thread(
        other_manager.read_metadata, context.metadata.session_id
    )
    writer_started = threading.Event()
    writer_finished = threading.Event()

    def write_third() -> None:
        writer_started.set()
        other_manager.record_account_selection(
            other_metadata, third, boundary=9, switched=True
        )
        writer_finished.set()

    original_apply = SessionAccountContext._apply

    def apply_while_writer_waits(
        self: SessionAccountContext, *args: object, **kwargs: object
    ) -> None:
        writer = threading.Thread(target=write_third)
        writer.start()
        assert writer_started.wait(1)
        assert not writer_finished.wait(0.1)
        original_apply(self, *args, **kwargs)

    monkeypatch.setattr(SessionAccountContext, "_apply", apply_while_writer_waits)
    await context.switch_active(
        _switch_loop(object()),
        second,
        boundary=3,
        provider="codex",
        build_backend=lambda _account: object(),
    )
    assert await asyncio.to_thread(writer_finished.wait, 1)
    opened.store.close()


@pytest.mark.asyncio
async def test_unknown_recovery_holds_lock_through_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    assert context.manager is not None
    other_manager = SessionManager(context.home)
    other_metadata = await asyncio.to_thread(
        other_manager.read_metadata, context.metadata.session_id
    )
    writer_started = threading.Event()
    writer_finished = threading.Event()

    def write_second() -> None:
        writer_started.set()
        other_manager.record_account_selection(
            other_metadata, second, boundary=5, switched=True
        )
        writer_finished.set()

    original_apply = SessionAccountContext._apply

    def apply_while_writer_waits(
        self: SessionAccountContext, *args: object, **kwargs: object
    ) -> None:
        writer = threading.Thread(target=write_second)
        writer.start()
        assert writer_started.wait(1)
        assert not writer_finished.wait(0.1)
        original_apply(self, *args, **kwargs)

    context._mark_unknown(lambda _metadata: object())
    monkeypatch.setattr(SessionAccountContext, "_apply", apply_while_writer_waits)
    await context.ensure_account_state(_switch_loop(object()))
    assert await asyncio.to_thread(writer_finished.wait, 1)
    opened.store.close()


@pytest.mark.asyncio
async def test_unknown_recovery_closes_retired_backend_before_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class OwnedFakeBackend(FakeBackend):
        provider = "ollama"
        model = "qwen3:4b"
        connection_setup_count = 0
        retired = False

        def retire(self) -> None:
            self.retired = True

        async def aclose(
            self, *, report_failure: CloseFailureReporter | None = None
        ) -> CloseOutcome:
            return CloseOutcome(())

    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="ollama", model="qwen3:4b", cwd=tmp_path
    )
    try:
        context = SessionAccountContext(home, AccountStore(home), manager, opened.metadata)
        first, second = OwnedFakeBackend([]), OwnedFakeBackend([])
        loop = AgentLoop(first, opened.store, skill_catalog=SkillCatalog.empty())
        close_backend = loop.close_backend
        completed_closes: list[tuple[object, str]] = []

        async def record_close(backend: OwnedFakeBackend, *, stage: str) -> None:
            await close_backend(backend, stage=stage)
            completed_closes.append((backend, stage))

        try:
            monkeypatch.setattr(loop, "close_backend", record_close)
            assert loop._backend_owners == [first]
            context._mark_unknown(lambda _metadata: second)

            await context.ensure_account_state(loop)

            assert not context.account_state_unknown
            assert loop.backend is second
            assert first.retired
            assert completed_closes == [(first, "replacement")]
            assert loop._backend_owners == [second]
        finally:
            await loop.close()
    finally:
        opened.store.close()


@pytest.mark.asyncio
async def test_cancel_after_commit_returns_releases_metadata_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    other = SessionManager(context.home)
    reader_errors: list[BaseException] = []
    original_apply = SessionAccountContext._apply
    switching_task = asyncio.current_task()
    assert switching_task is not None

    def apply_then_cancel(
        self: SessionAccountContext, *args: object, **kwargs: object
    ) -> None:
        def read_while_apply_is_pending() -> None:
            try:
                other.read_metadata(context.metadata.session_id, lock_timeout=0.05)
            except BaseException as exc:  # noqa: BLE001 - captured across thread
                reader_errors.append(exc)

        reader = threading.Thread(target=read_while_apply_is_pending)
        reader.start()
        reader.join(1)
        assert not reader.is_alive()
        assert isinstance(reader_errors[0], SessionError)
        original_apply(self, *args, **kwargs)
        switching_task.cancel()

    monkeypatch.setattr(SessionAccountContext, "_apply", apply_then_cancel)
    with pytest.raises(asyncio.CancelledError):
        await context.switch_active(
            _switch_loop(object()),
            second,
            boundary=3,
            provider="codex",
            build_backend=lambda _account: object(),
        )

    await asyncio.to_thread(
        other.read_metadata,
        context.metadata.session_id,
        lock_timeout=0.2,
    )
    assert context.account_state_unknown
    opened.store.close()


@pytest.mark.asyncio
async def test_overlapping_switches_are_serialized(tmp_path: Path) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    first_entered = threading.Event()
    second_entered = threading.Event()
    release_first = threading.Event()
    loop = _switch_loop(object())
    backends = {first: object(), second: object()}

    def build_backend(account: AccountId) -> object:
        if account == first:
            first_entered.set()
            assert release_first.wait(5)
        else:
            second_entered.set()
        return backends[account]

    first_task = asyncio.create_task(
        context.switch_active(
            loop,
            first,
            boundary=1,
            provider="codex",
            build_backend=build_backend,
        )
    )
    assert await asyncio.to_thread(first_entered.wait, 1)
    second_task = asyncio.create_task(
        context.switch_active(
            loop,
            second,
            boundary=2,
            provider="codex",
            build_backend=build_backend,
        )
    )
    await asyncio.to_thread(second_entered.wait, 0.1)
    release_first.set()
    await asyncio.wait_for(asyncio.gather(first_task, second_task), 5)

    persisted = context.manager.read_metadata(context.metadata.session_id)
    assert persisted.selected_accounts == {"codex": str(second)}
    assert persisted.account_switch_sequences == {"codex": 2}
    assert context.metadata.selected_accounts == persisted.selected_accounts
    assert context.snapshot()["codex"] == second
    assert context.switch_sequence == 2
    assert context.active_provider == "codex"
    assert loop.backend is backends[second]
    opened.store.close()


@pytest.mark.asyncio
async def test_account_switch_never_replays_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)

    def fail_branch_read(_store: ConversationStore) -> list[object]:
        raise AssertionError("account switching must not read the transcript")

    monkeypatch.setattr(ConversationStore, "branch_refs", fail_branch_read)
    monkeypatch.setattr(
        tui_slash_handlers,
        "build_backend",
        lambda *_args, **_kwargs: (SimpleNamespace(model="offline"), "codex"),
    )
    loop = SimpleNamespace(
        account_context=context,
        backend=SimpleNamespace(model="offline"),
        context_assembler=SimpleNamespace(token_budget=100_000),
        store=opened.store,
    )
    loop.current_backend_state = lambda: loop.backend
    loop.prepare_backend_state = lambda backend: backend
    loop.apply_backend_state = lambda backend: setattr(loop, "backend", backend)
    app = SimpleNamespace(
        _accounts_picker=SimpleNamespace(highlighted=second),
        _account_switch_task=None,
        loop=loop,
        provider="codex",
        model="offline",
        _dismiss_accounts_picker=lambda: None,
        _print_system=lambda _message: None,
    )

    task = TUIApp.accounts_picker_select(app)
    assert task is not None
    await asyncio.wait_for(task, 10)

    response = await asyncio.wait_for(
        server_accounts.switch(
            SimpleNamespace(
                loop=loop,
                metadata=context.metadata,
                _build_backend=lambda *_args, **_kwargs: (
                    SimpleNamespace(model="offline"), "codex"
                ),
            ),
            first,
        ),
        10,
    )
    assert response == {
        "account": str(first),
        "replay": False,
        "account_state": "ready",
    }
    assert context.snapshot()["codex"] == first
    opened.store.close()


@pytest.mark.asyncio
async def test_codex_limit_end_to_end_emits_account_limit_once_and_holds(
    tmp_path: Path,
) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    now = datetime.now(UTC)
    snapshot = UsageSnapshot(
        now,
        "usage_endpoint",
        (UsageWindow("primary", 25, 10_080, now + timedelta(days=1)),),
    )
    await asyncio.to_thread(
        AccountUsage(context.store)._write, second, snapshot, now, None, "succeeded", finished=now
    )
    payload = json.loads(FIXTURE.read_text())
    payload.pop("_fixture")
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(429, json=payload, request=request)

    holding = asyncio.Event()

    async def hold_forever(_delay: float) -> None:
        holding.set()
        # only the test's cancel ends this wait
        await asyncio.wait_for(asyncio.Event().wait(), 3600)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = CodexBackend(
        client=client,
        token_store=named_account_credentials(context.home, "codex", "first"),
        base_url="https://test.invalid/codex/responses",
    )
    backend._completion_wait = hold_forever
    loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = context.manager
    loop.session_metadata = context.metadata
    loop.account_context = context
    events: list = []

    async def collect() -> None:
        async for event in loop.run_turn("hello", origin=MessageOrigin.USER):
            events.append(event)

    turn = asyncio.ensure_future(collect())
    try:
        await asyncio.wait_for(holding.wait(), 10)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn, 10)
        assert requests == 1
        assert not any(
            isinstance(block, TextContent) and block.text
            for message in branch_messages(opened.store)
            if message.role is MessageRole.ASSISTANT
            for block in message.content
        )
        types = [event.type for event in events]
        assert types.count(StreamEventType.ACCOUNT_LIMIT) == 1
        assert StreamEventType.ERROR not in types
        limit_event = next(
            event for event in events if event.type is StreamEventType.ACCOUNT_LIMIT
        )
        assert limit_event.data["alternative"] == str(second)
        assert limit_event.data["action"] == "switch"
        persisted = read_usage(context.store, first)
        assert persisted.snapshot is not None
        assert persisted.snapshot.windows == (
            UsageWindow(
                "primary",
                100.0,
                payload["error"]["limit_window_minutes"],
                datetime.fromtimestamp(payload["error"]["resets_at"], UTC),
            ),
        )

        boundary = branch_entries(opened.store)[-1].seq
        await context.switch_active(
            loop,
            second,
            boundary=boundary,
            provider="codex",
            build_backend=lambda _account: loop.backend,
        )
        assert requests == 1
        assert await asyncio.to_thread(context.resolve, "codex") == second
    finally:
        turn.cancel()
        await loop.close()
        await client.aclose()
        opened.store.close()


@pytest.mark.asyncio
async def test_limit_recovery_does_not_block_event_loop_while_usage_lock_held(
    tmp_path: Path,
) -> None:
    context, opened, first, _second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    entered = threading.Event()
    release = threading.Event()

    def hold_usage_lock() -> None:
        with context.store.usage_guard(first):
            entered.set()
            assert release.wait(timeout=10)

    holder = threading.Thread(target=hold_usage_lock)
    holder.start()
    assert await asyncio.to_thread(entered.wait, 10)

    payload = json.loads(FIXTURE.read_text())
    failure = _failure(429, {"error": payload["error"]})

    async def recover() -> object:
        result = context.subscription_limit_event(failure)
        return await result if inspect.isawaitable(result) else result

    recovery = asyncio.create_task(recover())
    try:
        heartbeat = asyncio.Event()
        asyncio.get_running_loop().call_soon(heartbeat.set)
        await asyncio.wait_for(heartbeat.wait(), timeout=10)
        assert not recovery.done()

        release.set()
        result = await asyncio.wait_for(recovery, 10)
        assert result is not None
        persisted = read_usage(context.store, first)
        assert persisted.snapshot is not None
        assert persisted.snapshot.windows[0].used_percent == 100
    finally:
        release.set()
        holder.join(timeout=10)
        opened.store.close()


@pytest.mark.asyncio
async def test_switch_after_recency_refresh_applies(tmp_path: Path) -> None:
    """A live session refreshes recency on disk during turns; a later switch must still work."""
    context, opened, _first, second = await asyncio.to_thread(
        _account_context, tmp_path
    )
    first_backend = object()
    second_backend = object()
    loop = _switch_loop(first_backend)
    assert context.manager is not None
    assert await asyncio.to_thread(
        context.manager.refresh_recency, context.metadata.session_id
    )

    await context.switch_active(
        loop,
        second,
        boundary=4,
        provider="codex",
        build_backend=lambda _account: second_backend,
    )

    assert not context.account_state_unknown
    _assert_switch_state(context, second, second_backend, loop, sequence=1, boundary=4)
    opened.store.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_account_switch_at_receiver(tmp_path: Path) -> None:
    from dataclasses import replace

    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.reader import iter_operations
    from zeta.telemetry.recorder import ObservationRecorder
    from zeta.telemetry.redaction import canonicalize

    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')
        context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path, home=env.home)
        try:
            loop = _switch_loop(object())
            backend = object()
            recorder = ObservationRecorder.capture(env.home, opened.store.session_id)
            assert recorder is not None
            loop.capture_recorder = recorder
            assert await asyncio.to_thread(context.resolve, 'codex') == first
            await context.switch_active(loop, second, boundary=4, provider='codex', build_backend=lambda _a: backend)
            await asyncio.to_thread(_assert_switch_state, context, second, backend, loop, sequence=1, boundary=4)
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            row, = iter_operations(env.home, recorder.owner)
            assert row['terminal_kind'] == 'success'
            triggers = [r['scalar']['trigger'] for r in row['records'] if r['record_kind'] == 'decision']
            assert triggers == ['account_switch']
            dimensions = {r['scalar']['dimension']: r['scalar']['value'] for r in row['records'] if r['record_kind'] == 'version'}
            assert dimensions == {
                'provider': 'codex', 'model': opened.metadata.model,
                'account': canonicalize(str(second)).hash.removeprefix('v2:'),
            }
            next_backend = object()
            committed = await context.switch_model(
                loop, prepare=lambda metadata: replace(metadata, model='gpt-5.6-sol'),
                build_backend=lambda _: next_backend,
            )
            persisted = await asyncio.to_thread(context.manager.read_metadata, committed.session_id)
            assert persisted.model == committed.model == 'gpt-5.6-sol'
            assert loop.backend is next_backend
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            initial, switched = iter_operations(env.home, recorder.owner)
            assert initial == row and switched['terminal_kind'] == 'success'
            assert [r['subtype'] for r in switched['records'] if r['record_kind'] == 'decision'] == ['model_switch']
            assert {r['subtype']: r['scalar']['value'] for r in switched['records'] if r['record_kind'] == 'version'} == {
                'provider': persisted.provider, 'model': persisted.model,
                'account': canonicalize(str(await asyncio.to_thread(context.resolve, persisted.provider))).hash.removeprefix('v2:'),
            }
        finally:
            opened.store.close()
            context.manager._release_storage_lease()


@pytest.mark.platform
@pytest.mark.parametrize('selection', ['reuse', 'commit', 'unpinned'])
def test_account_resolve_at_receiver(tmp_path, selection):
    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.reader import iter_operations
    from zeta.telemetry.recorder import ObservationRecorder
    from zeta.telemetry.redaction import canonicalize

    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')
        advance(env.home, expected_epoch=0)
        account = AccountId('codex', 'selected' if selection != 'unpinned' else 'default')
        if selection != 'unpinned':
            named_account_credentials(env.home, account.provider, account.name).save(
                OAuthTokens(_codex_token(account.name), 'refresh', 4_000_000_000),
            )
            AccountStore(env.home).set_default(account)
        manager = SessionManager(env.home)
        try:
            opened = manager.create(provider='codex', model='gpt-5.6-luna', cwd=tmp_path)
            with opened.store:
                if selection == 'reuse':
                    manager.record_account_selection(opened.metadata, account, boundary=0)
                context = SessionAccountContext.load(env.home, manager, opened.metadata)
                recorder = ObservationRecorder.capture(env.home, opened.metadata.session_id)
                assert recorder is not None
                assert context.resolve('codex', recorder=recorder) == account
                metadata = manager.read_metadata(opened.metadata.session_id)
                assert metadata.selected_accounts == ({} if selection == 'unpinned' else {'codex': str(account)})
                _WRITER.submit(lambda: None).result(hang_guard())
                row, = iter_operations(env.home, recorder.owner)
                assert row['terminal_kind'] == 'success'
                detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'decision']
                assert detail['trigger'] == {'reuse': 'account_pin_reused', 'commit': 'account_pin_committed',
                                             'unpinned': 'account_unpinned'}[selection]
                versions = {r['subtype']: r['scalar']['value'] for r in row['records'] if r['record_kind'] == 'version'}
                assert versions == {'provider': account.provider, 'account': canonicalize(str(account)).hash.removeprefix('v2:')}
        finally:
            manager._release_storage_lease()


# ZETA-538: one provider login under two names shares one usage limit, and a
# plan-window poll cannot show that spent extra usage is back.
DUP_EMAIL = "same.person@example.test"
DUP_WORKSPACE = "Same Org"


def _identity_home(
    tmp_path: Path, accounts: dict[str, tuple[str, str] | None]
) -> tuple[Path, AccountHome]:
    """Named anthropic logins with ``(email, workspace)`` in oauth.json, and one shared runtime."""
    tmp_path.mkdir(mode=0o700, exist_ok=True)
    home = tmp_path / "home"
    advance(home, expected_epoch=0)
    for name, identity in accounts.items():
        email, workspace = identity or (None, None)
        named_account_credentials(home, "anthropic", name).save(
            OAuthTokens(f"token-{name}", "refresh", 4_000_000_000, email, workspace)
        )
    return home, AccountHome(AccountStore(home))


def _seed_fresh(store: AccountStore, name: str, percent: float) -> None:
    """A usage poll that just returned ``percent``: it replaces any earlier snapshot."""
    now = datetime.now(UTC)
    window = UsageWindow("five_hour", percent, 300, now + timedelta(hours=5))
    record_usage_snapshot(
        store, AccountId("anthropic", name), UsageSnapshot(now, "usage_endpoint", (window,)), now
    )


def _pinned(
    home: Path, runtime: AccountHome, tmp_path: Path, name: str
) -> tuple[SessionAccountContext, object]:
    """A root session pinned to ``anthropic:<name>`` on the shared runtime store."""
    runtime.store.set_default(AccountId("anthropic", name))
    manager = SessionManager(home)
    opened = manager.create(provider="anthropic", model="claude-opus-5-5", cwd=tmp_path)
    context = SessionAccountContext.load(home, manager, opened.metadata, account_runtime=runtime)
    assert context.resolve("claude") == AccountId("anthropic", name)
    return context, opened


def _reject_extra_usage(context: SessionAccountContext) -> dict[str, object]:
    """The real limit path for an extra-usage 400 on the context's pinned account."""
    from tests.test_anthropic_exhaustion import EXTRA_USAGE_400, _error

    event = context._subscription_limit_event(_error(EXTRA_USAGE_400))
    assert event is not None
    return event


def test_alternatives_exclude_same_identity_account(tmp_path: Path) -> None:
    same = (DUP_EMAIL, DUP_WORKSPACE)
    home, runtime = _identity_home(
        tmp_path, {"default": same, "default2": same, "other": ("other@example.test", "Other Org")}
    )
    for name in ("default", "default2", "other"):
        _seed_fresh(runtime.store, name, 10.0)
    context, opened = _pinned(home, runtime, tmp_path, "default2")
    try:
        event = _reject_extra_usage(context)
        assert event["alternative"] == "anthropic:other", (
            "anthropic:default signs in to the same provider account, so it fails the same way"
        )
        assert event["action"] == "switch"
    finally:
        opened.store.close()


def test_same_identity_account_alone_is_no_alternative(tmp_path: Path) -> None:
    same = (DUP_EMAIL, DUP_WORKSPACE)
    home, runtime = _identity_home(tmp_path / "alone", {"default": same, "default2": same})
    for name in ("default", "default2"):
        _seed_fresh(runtime.store, name, 10.0)
    context, opened = _pinned(home, runtime, tmp_path, "default2")
    try:
        event = _reject_extra_usage(context)
        assert (event["action"], event["alternative"]) == ("accounts", None)
    finally:
        opened.store.close()


def test_extra_usage_rejected_account_is_not_suggested_until_a_success(tmp_path: Path) -> None:
    home, runtime = _identity_home(
        tmp_path, {"default": ("a@example.test", "A Org"), "x": ("x@example.test", "X Org")}
    )
    first, first_opened = _pinned(home, runtime, tmp_path, "default")
    second, second_opened = _pinned(home, runtime, tmp_path, "x")
    try:
        _reject_extra_usage(first)
        # the 5-minute probe snapshot is gone: a plan-window poll says 49%
        _seed_fresh(runtime.store, "default", 49.0)
        assert not read_usage(runtime.store, AccountId("anthropic", "default")).known_exhausted()
        event = _reject_extra_usage(second)
        assert (event["action"], event["alternative"]) == ("accounts", None), (
            "a plan-window poll cannot show that extra usage is back"
        )
        first.clear_limit_hold(AccountId("anthropic", "default"))
        _seed_fresh(runtime.store, "default", 49.0)
        event = _reject_extra_usage(second)
        assert (event["action"], event["alternative"]) == ("switch", "anthropic:default")
    finally:
        first_opened.store.close()
        second_opened.store.close()


@pytest.mark.asyncio
async def test_successful_completion_clears_extra_usage_rejection(tmp_path: Path) -> None:
    from tests.test_anthropic import SSE
    from tests.test_rate_limit_hold import _collect
    from zeta.providers.anthropic import AnthropicBackend

    home, runtime = await asyncio.to_thread(
        _identity_home, tmp_path, {"default": ("a@example.test", "A Org"), "x": ("x@example.test", "X Org")}
    )
    first, first_opened = await asyncio.to_thread(_pinned, home, runtime, tmp_path, "default")
    second, second_opened = await asyncio.to_thread(_pinned, home, runtime, tmp_path, "x")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=SSE, request=request
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AnthropicBackend(
        client=client,
        token_store=named_account_credentials(home, "anthropic", "default"),
        base_url="https://test.invalid/v1/messages",
    )
    loop = AgentLoop(backend, first_opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = first.manager
    loop.session_metadata = first.metadata
    loop.account_context = first
    try:
        await asyncio.to_thread(_reject_extra_usage, first)
        await asyncio.to_thread(_seed_fresh, runtime.store, "default", 49.0)
        event = await asyncio.to_thread(_reject_extra_usage, second)
        assert event["alternative"] is None, "rejected for extra usage and no success since"

        events = await await_or_fail(
            _collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="turn on the rejected account"
        )
        assert StreamEventType.ERROR not in [item.type for item in events]
        await asyncio.to_thread(_seed_fresh, runtime.store, "default", 49.0)
        event = await asyncio.to_thread(_reject_extra_usage, second)
        assert event["alternative"] == "anthropic:default", (
            "a successful turn on the account clears its extra-usage rejection"
        )
    finally:
        await loop.close()
        await client.aclose()
        first_opened.store.close()
        second_opened.store.close()


@pytest.mark.asyncio
async def test_extra_usage_snapshot_without_reset_shows_no_reset_time(tmp_path: Path) -> None:
    """An extra-usage 400 has no provider reset: every usage.json reader says so, none says "resets"."""
    from io import StringIO

    from rich.console import Console

    from tests.support.serve_contract import validate_reply
    from zeta.runtime.loop.resource_notice import _read_account, format_resources
    from zeta.server.slash_commands import ServerSlashSession
    from zeta.tui.slash_handlers.accounts_picker import AccountsPicker

    def setup() -> tuple[SessionAccountContext, object]:
        home, runtime = _identity_home(tmp_path, {"default": None, "other": None})
        _seed_fresh(runtime.store, "other", 10.0)
        return _pinned(home, runtime, tmp_path, "default")

    context, opened = await asyncio.to_thread(setup)
    account = AccountId("anthropic", "default")
    try:
        await asyncio.to_thread(_reject_extra_usage, context)
        raw = await asyncio.to_thread(context.store._read_usage_bytes, account)
        (stored,) = json.loads(raw)["windows"]
        rows = (await server_accounts.list_accounts(SimpleNamespace(loop=SimpleNamespace(account_context=context))))
        validate_reply("account_list", {"session_id": "s"}, {"result": rows})
        (wire,) = next(row for row in rows["accounts"] if row["account"] == str(account))["usage"]["snapshot"]["windows"]
        usage = await asyncio.to_thread(read_usage, context.store, account)
        console = Console(record=True, width=120, file=StringIO())
        console.print(AccountsPicker((account,), {}, {}, usages={account: usage}).render())
        slash = await ServerSlashSession.slash_accounts(
            SimpleNamespace(_runtime=SimpleNamespace(loop=SimpleNamespace(account_context=context))), ""
        )
        now = datetime.now(UTC)
        nudge = format_resources(*await asyncio.to_thread(_read_account, context, now), None, now)
        assert nudge is not None
        shown = {
            "usage.json": stored.get("reset_known"),
            "account_list": wire.get("reset_known"),
            "/accounts": format_usage_lines(usage)[0],
            "tui picker": "no reset time from the provider" in console.export_text()
            and "resets" not in console.export_text(),
            "serve /accounts": "no reset time from the provider" in slash and "limit reached · resets" not in slash,
            "resource nudge": nudge[0],
        }
        assert shown == {
            "usage.json": False,
            "account_list": False,
            "/accounts": "limit reached · no reset time from the provider",
            "tui picker": True,
            "serve /accounts": True,
            "resource nudge": "account anthropic:default · 5m 100% · no reset time from the provider",
        }
    finally:
        opened.store.close()

