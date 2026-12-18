from __future__ import annotations

import asyncio
import base64
import fcntl
import hashlib
import inspect
import json
import multiprocessing
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from io import StringIO
from pathlib import Path
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from rich.console import Console
from rich.text import Text

import zeta.accounts.store as account_store
import zeta.cli.main as cli_main
import zeta.codex as codex_module
import zeta.oauth as oauth_module
import zeta.providers.anthropic as anthropic_module
import zeta.providers.login as provider_login_module
import zeta.server.login as server_login
from tests.support.account_homes import build_account_home, home_snapshot
from tests.support.account_processes import (
    crash_logout,
    hold_account_credential_lock,
    hold_provider_login_lock,
)
from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.login import isolated_logins, reject_provider_token_exchange
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import (
    child_handshake,
    join_spawned,
    reap_process,
    wait_ready,
)
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import (
    AccountCredentialLockTimeoutError,
    AccountError,
    AccountId,
    AccountLockBusyError,
    AccountLoopThreadLockError,
    AccountStore,
    SessionAccountContext,
)
from zeta.accounts.login import login_named_account
from zeta.agent.runner import resolve_child_backend
from zeta.core.login_flow import LoginPublicationError
from zeta.core.session import SessionManager, account_home
from zeta.core.store import ConversationStore
from zeta.oauth import (
    OAuthRefreshFailure,
    OAuthTokens,
    ProviderLoginRequiredError,
    classify_oauth_refresh_failure,
)
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    RedactedThinkingContent,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
)
from zeta.providers.codex import CodexBackend
from zeta.providers.completion import (
    MAX_ACCOUNT_LOCK_ATTEMPTS,
    MAX_ACCOUNT_LOCK_RETRY_SECONDS,
    owned_completion,
    retryable_provider_error,
)
from zeta.providers.factory import build_backend, credential_store
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import websearch
from zeta.tools.websearch import codex as websearch_codex
from zeta.tui import bootstrap as tui_bootstrap
from zeta.tui import models as tui_models
from zeta.tui.app import TUIApp
from zeta.tui.render import render_event

_SENTINEL = "token-text-must-not-escape"
_TURN_LOCK_TEST_REFRESH_TIMEOUT = 0.05


def _hold_lifecycle_lock(
    home: str,
    account: AccountId,
    ready: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    with AccountStore(home).lifecycle_guard(account):
        ready.set()
        release.wait()


@asynccontextmanager
async def _registry_lock_holder(home: Path) -> AsyncIterator[None]:
    child = """\
import os
import sys
from zeta.accounts import AccountStore

store = AccountStore(sys.argv[1])
with store._home() as home_fd, store._registry_guard(home_fd):
    with os.fdopen(int(os.environ['ZETA_TEST_READY_FD']), 'wb') as ready:
        ready.write(b'ZETA_TEST_READY\\n')
    sys.stdin.buffer.read()  # EOF releases the lock, even if the parent dies.
"""
    with (
        child_handshake() as handshake,
        TemporaryFile() as stderr,
        subprocess.Popen(  # noqa: ASYNC220 - the handshake and reap wait off-loop
            [sys.executable, "-c", child, str(home)],
            env={**os.environ, **handshake.child_env()},
            pass_fds=handshake.pass_fds,
            stdin=subprocess.PIPE,
            stderr=stderr,
        ) as holder,
    ):
        assert holder.stdin is not None
        startup_error = None
        try:
            try:
                await await_or_fail(
                    handshake.wait(process=holder),
                    timeout=40,
                    what="registry lock holder ready",
                )
            except AssertionError as error:
                startup_error = error
                raise
            yield
        finally:
            holder.stdin.close()
            exitcode = await asyncio.to_thread(reap_process, holder, timeout=10)
            if startup_error is not None:
                stderr.seek(0)
                startup_error.add_note(
                    f"registry lock holder exitcode: {exitcode}; stderr:\n"
                    f"{stderr.read().decode(errors='replace')}"
                )


def _refresh_account_token(
    home: str,
    account: AccountId,
    started: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
) -> None:
    # The holder must survive process scheduling while the waiter crosses its virtual bound.
    holder_guard = 60.0
    account_store.OAUTH_REFRESH_TIMEOUT_SECONDS = holder_guard
    credential = named_account_credentials(home, account.provider, account.name)

    async def refresh(*_args: object) -> OAuthTokens:
        started.set()
        if not await asyncio.to_thread(release.wait, timeout=holder_guard):
            raise TimeoutError("refresh holder was not released")
        return OAuthTokens("refreshed-access", "rotated-refresh", 9_999_999_999.0)

    credential.refresh = refresh  # type: ignore[method-assign]

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    try:
        result.put(("ok", asyncio.run(access())))
    except Exception as exc:  # noqa: BLE001 - return child failure to the parent
        result.put(("error", type(exc).__name__, str(exc)))


def _wait_for_refreshed_account_token(
    home: str,
    account: AccountId,
    started: multiprocessing.synchronize.Event,
    old_bound_crossed: multiprocessing.synchronize.Event,
    holder_release: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
) -> None:
    started.set()
    account_store.OAUTH_REFRESH_TIMEOUT_SECONDS = 5.0
    calls = 0

    def monotonic() -> float:
        nonlocal calls
        calls += 1
        if calls > 1:
            old_bound_crossed.set()
            return 5.0
        return 0.0

    def wait_for_holder(_seconds: float) -> None:
        if not holder_release.wait(timeout=10):
            raise TimeoutError("refresh holder was not released")

    account_store.time = SimpleNamespace(monotonic=monotonic, sleep=wait_for_holder)
    credential = named_account_credentials(home, account.provider, account.name)

    async def unexpected_refresh(*_args: object) -> OAuthTokens:
        raise AssertionError("waiter started a second token refresh")

    credential.refresh = unexpected_refresh  # type: ignore[method-assign]

    async def access() -> str:
        lock_timeout = account_store.credential_wait_timeout_seconds()
        assert lock_timeout == 10.0
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client, lock_timeout=lock_timeout)

    try:
        result.put(("ok", asyncio.run(access())))
    except Exception as exc:  # noqa: BLE001 - return child failure to the parent
        result.put(("error", type(exc).__name__, str(exc)))


def _access_turn_credentials(
    home: str,
    account: AccountId,
    method: str,
    ready: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
) -> None:
    account_store.OAUTH_REFRESH_TIMEOUT_SECONDS = _TURN_LOCK_TEST_REFRESH_TIMEOUT
    credential = credential_store(account.provider, home=home, account=account)
    assert credential is not None
    try:
        ready.set()
        getattr(credential, method)()
    except AccountCredentialLockTimeoutError as exc:
        result.put((exc.code, exc.retryable, str(exc)))
    else:
        result.put(None)


def test_waiter_outlives_refresh_bound_and_reuses_refreshed_tokens(
    tmp_path: Path,
) -> None:
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, account.provider, account.name).save(
        OAuthTokens("expired", "refresh-secret", 1.0)
    )
    context = multiprocessing.get_context("spawn")
    refresh_started = context.Event()
    waiter_started = context.Event()
    old_bound_crossed = context.Event()
    release = context.Event()
    holder_result = context.Queue()
    waiter_result = context.Queue()
    holder = context.Process(
        target=_refresh_account_token,
        args=(str(tmp_path), account, refresh_started, release, holder_result),
    )
    waiter = context.Process(
        target=_wait_for_refreshed_account_token,
        args=(str(tmp_path), account, waiter_started, old_bound_crossed, release, waiter_result),
    )
    holder.start()
    try:
        assert refresh_started.wait(timeout=20), "holder did not enter token refresh"
        waiter.start()
        # Spawn startup gets the holder's budget; only the post-startup behavior is bounded short.
        assert waiter_started.wait(timeout=20), "waiter did not start"
        crossed = old_bound_crossed.wait(timeout=5)
        release.set()
        holder.join(timeout=10)
        assert holder.exitcode == 0
        assert holder_result.get(timeout=1) == ("ok", "refreshed-access"), "holder refresh failed"
        assert crossed, "waiter did not cross the old bound"
        waiter.join(timeout=10)
        assert waiter.exitcode == 0
        assert waiter_result.get(timeout=1) == ("ok", "refreshed-access")
    finally:
        release.set()
        for process in (waiter, holder):
            if process.pid is not None and process.is_alive():
                process.kill()
            if process.pid is not None:
                process.join(timeout=5)
                process.close()
        for queue in (holder_result, waiter_result):
            queue.close()
            queue.join_thread()


def _codex_hello_sse() -> str:
    response_events = [
        {"type": "response.created", "response": {"id": "response-test"}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "message", "id": "message-test", "role": "assistant"},
        },
        {
            "type": "response.content_part.added",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text"},
        },
        {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
        },
        {
            "type": "response.output_text.done",
            "output_index": 0,
            "content_index": 0,
            "text": "hello",
        },
        {"type": "response.content_part.done", "output_index": 0, "content_index": 0},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "message-test",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
            },
        },
        {
            "type": "response.completed",
            "response": {
                "id": "response-test",
                "status": "completed",
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        },
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        for event in response_events
    )


def _run_contended_codex_turn(
    home: str,
    release: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
) -> None:
    account_store.OAUTH_REFRESH_TIMEOUT_SECONDS = 0.05
    account_store.ACCOUNT_LOCK_TURN_WAIT_SECONDS = 0.05
    conversation = ConversationStore(Path(home) / "contended-session")

    async def run() -> None:
        account = AccountId("codex", "work")
        credential = credential_store("codex", home=home, account=account)
        assert credential is not None
        body = _codex_hello_sse()

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=body,
                request=request,
            )

        async def wait_for_release(_delay: float) -> None:
            assert await asyncio.to_thread(release.wait, 5)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        backend = CodexBackend(client=client, token_store=credential)
        backend._completion_wait = wait_for_release
        events: list[StreamEvent] = []
        try:
            async for stream_event in AgentLoop(
                backend,
                conversation,
                skill_catalog=SkillCatalog.empty(),
            ).run_turn("hello", origin=MessageOrigin.USER):
                events.append(stream_event)
                if stream_event.type is StreamEventType.RETRY:
                    result.put(("retry", stream_event.data))
        finally:
            await backend.aclose()
        result.put(
            (
                "result",
                [event.type.value for event in events],
                [
                    block.text
                    for event in events
                    if event.type is StreamEventType.MESSAGE_END
                    and event.message is not None
                    for block in event.message.content
                    if isinstance(block, TextContent)
                ],
                [event.error.message for event in events if event.error is not None],
            )
        )

    asyncio.run(run())


def _holder_refreshed_token() -> str:
    return _jwt_token(
        {
            "exp": 4_000_000_000,
            "https://api.openai.com/auth": {"chatgpt_account_id": "holder"},
        }
    )


def _refresh_for_turn_holder(
    home: str,
    started: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
    done: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
) -> None:
    # production refresh bound; the turn's virtual clock decides when this refresh ends
    credential = named_account_credentials(home, "codex", "work")

    async def refresh(*_args: object) -> OAuthTokens:
        started.set()
        if not await asyncio.to_thread(release.wait, 60):
            raise TimeoutError("holder refresh was not released")
        return OAuthTokens(_holder_refreshed_token(), "holder-refresh", 4_000_000_000)

    credential.refresh = refresh  # type: ignore[method-assign]

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    try:
        result.put(("ok", asyncio.run(access())))
    except Exception as exc:  # noqa: BLE001 - return child failure to the parent
        result.put(("error", type(exc).__name__, str(exc)))
    finally:
        done.set()


def _run_virtual_clock_codex_turn(
    home: str,
    holder_refresh_seconds: float | None,
    release: multiprocessing.synchronize.Event,
    done: multiprocessing.synchronize.Event,
    checked: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
) -> None:
    # production lock and retry constants; only time is virtual, starting at an
    # arbitrary nonzero monotonic value and reported relative to turn start
    start = 1000.0
    now = [start]

    def sleep(seconds: float) -> None:
        now[0] += seconds
        if (
            holder_refresh_seconds is not None
            and now[0] - start >= holder_refresh_seconds
        ):
            release.set()
            if not done.wait(20):
                raise TimeoutError("holder did not publish its refresh")

    account_store.time = SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)

    class VirtualClock:
        def now(self) -> float:
            return now[0]

        async def wait_until(self, _deadline: float) -> None:
            await await_or_fail(
                asyncio.Event().wait(), timeout=60, what="virtual deadline"
            )

    conversation = ConversationStore(Path(home) / "virtual-clock-session")

    async def run() -> None:
        credential = credential_store(
            "codex", home=home, account=AccountId("codex", "work")
        )
        assert credential is not None
        bearers: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            bearers.append(request.headers["authorization"])
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=_codex_hello_sse(),
                request=request,
            )

        async def backoff(delay: float) -> None:
            if not checked.is_set():
                assert await await_or_fail(
                    asyncio.to_thread(checked.wait, 20), what="parent lock checks"
                )
            now[0] += delay

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        backend = CodexBackend(client=client, token_store=credential)
        backend._completion_clock = VirtualClock()
        backend._completion_wait = backoff
        events: list[StreamEvent] = []
        try:
            async for stream_event in AgentLoop(
                backend,
                conversation,
                skill_catalog=SkillCatalog.empty(),
            ).run_turn("hello", origin=MessageOrigin.USER):
                events.append(stream_event)
                if stream_event.type is StreamEventType.RETRY:
                    result.put(("retry", stream_event.data, now[0] - start))
        finally:
            await backend.aclose()
        result.put(
            (
                "result",
                [event.type.value for event in events],
                [event.error.code for event in events if event.error is not None],
                now[0] - start,
                bearers,
            )
        )

    asyncio.run(run())


@pytest.mark.parametrize("method", ["read", "bootstrap"])
def test_turn_credential_access_times_out_when_another_process_holds_lock(
    tmp_path: Path, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", _TURN_LOCK_TEST_REFRESH_TIMEOUT
    )
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, account.provider, account.name).save(tokens())
    context = multiprocessing.get_context("spawn")
    holder_ready = context.Event()
    reader_ready = context.Event()
    release = context.Event()
    result = context.Queue()
    holder = context.Process(
        target=_hold_lifecycle_lock,
        args=(str(tmp_path), account, holder_ready, release),
    )
    reader = context.Process(
        target=_access_turn_credentials,
        args=(str(tmp_path), account, method, reader_ready, result),
    )
    holder.start()
    try:
        assert holder_ready.wait(timeout=30), "account lock holder did not start"
        reader.start()
        assert reader_ready.wait(timeout=30), "credential reader did not start"
        # Allow time to publish the result and exit, not to spawn and import.
        reader.join(timeout=account_store.credential_wait_timeout_seconds() + 5)
        assert not reader.is_alive(), "turn credential access ignored the lock timeout"
        assert reader.exitcode == 0
        assert result.get(timeout=1) == (
            "account_lock_timeout",
            True,
            "cannot access codex:work: another process holds the account lock; retry the turn",
        )
    finally:
        if reader.pid is not None:
            if reader.is_alive():
                reader.kill()
            reader.join(timeout=5)
        release.set()
        holder.join(timeout=5)
        if holder.is_alive():
            holder.kill()
            holder.join(timeout=5)
        reader.close()
        holder.close()
        result.close()
        result.join_thread()


def test_codex_turn_retries_real_account_lock_contention(tmp_path: Path) -> None:
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, account.provider, account.name).save(
        OAuthTokens(
            _jwt_token(
                {
                    "exp": 4_000_000_000,
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "account-test"
                    },
                }
            ),
            "refresh-secret",
            4_000_000_000,
        )
    )
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    result = context.Queue()
    holder = context.Process(
        target=_hold_lifecycle_lock,
        args=(str(tmp_path), account, ready, release),
    )
    turn = context.Process(
        target=_run_contended_codex_turn,
        args=(str(tmp_path), release, result),
    )
    holder.start()
    try:
        assert ready.wait(timeout=20)
        turn.start()
        first = result.get(timeout=20)
        assert first[0] == "retry", "the contended turn ended instead of waiting"
        assert first[1]["kind"] == "account_lock_wait"
        rendered = render_event(StreamEvent(StreamEventType.RETRY, data=first[1]))
        assert rendered is not None
        assert "waiting for account lock" in rendered.plain
        release.set()
        outcome = result.get(timeout=20)
        assert outcome == (
            "result",
            [
                "agent_start",
                "turn_start",
                "retry",
                "message_start",
                "message_update",
                "message_end",
                "turn_end",
                "agent_end",
            ],
            ["hello"],
            [],
        )
        turn.join(timeout=5)
        assert turn.exitcode == 0
    finally:
        release.set()
        if turn.pid is not None:
            if turn.is_alive():
                turn.kill()
            turn.join(timeout=5)
        holder.join(timeout=5)
        if holder.is_alive():
            holder.kill()
            holder.join(timeout=5)
        turn.close()
        holder.close()
        result.close()
        result.join_thread()


@pytest.mark.parametrize("holder_finishes", [True, False])
def test_turn_behind_production_refresh_holder_shows_lock_notice(
    tmp_path: Path, holder_finishes: bool
) -> None:
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, account.provider, account.name).save(
        OAuthTokens("expired", "refresh-secret", 1.0)
    )
    lock_path = tmp_path / "account-locks" / "codex" / "work" / "lifecycle.lock"
    context = multiprocessing.get_context("spawn")
    started = context.Event()
    release = context.Event()
    done = context.Event()
    checked = context.Event()
    holder_result = context.Queue()
    turn_result = context.Queue()
    holder = context.Process(
        target=_refresh_for_turn_holder,
        args=(str(tmp_path), started, release, done, holder_result),
    )
    turn = context.Process(
        target=_run_virtual_clock_codex_turn,
        args=(
            str(tmp_path),
            # the holder's refresh takes the full production refresh bound
            oauth_module.OAUTH_REFRESH_TIMEOUT_SECONDS if holder_finishes else None,
            release,
            done,
            checked,
            turn_result,
        ),
    )
    holder.start()
    try:
        assert started.wait(timeout=20), "holder did not enter token refresh"
        before = (lock_path.stat(), lock_path.read_bytes())
        turn.start()
        first = turn_result.get(timeout=60)
        assert first[0] == "retry", "the turn waited out the holder with no lock notice"
        assert first[1]["kind"] == "account_lock_wait"
        turn_wait = oauth_module.ACCOUNT_LOCK_TURN_WAIT_SECONDS
        assert first[2] == pytest.approx(turn_wait, abs=0.1)
        rendered = render_event(StreamEvent(StreamEventType.RETRY, data=first[1]))
        assert rendered is not None
        assert "waiting for account lock" in rendered.plain
        # the timed-out waiter left the holder and its lock untouched
        assert holder.is_alive()
        assert not done.is_set()
        after = (lock_path.stat(), lock_path.read_bytes())
        assert (after[0].st_ino, after[0].st_mtime_ns, after[1]) == (
            before[0].st_ino,
            before[0].st_mtime_ns,
            before[1],
        )
        probe = os.open(lock_path, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe)
        checked.set()
        retries = [first]
        while (message := turn_result.get(timeout=60))[0] == "retry":
            retries.append(message)
        _, event_types, error_codes, card_at, bearers = message
        turn.join(timeout=20)
        assert turn.exitcode == 0
        if holder_finishes:
            assert error_codes == []
            assert event_types[-4:] == ["message_update", "message_end", "turn_end", "agent_end"]
            assert bearers == [f"Bearer {_holder_refreshed_token()}"]
            assert card_at < MAX_ACCOUNT_LOCK_RETRY_SECONDS
        else:
            assert error_codes == ["account_lock_timeout"]
            assert bearers == []
            # last wait starts before the 120 s window ends; backoffs are at most 1.5+3+6 s
            assert MAX_ACCOUNT_LOCK_RETRY_SECONDS < card_at <= 4 * turn_wait + 10.5
            assert len(retries) < MAX_ACCOUNT_LOCK_ATTEMPTS
            assert holder.is_alive() and not done.is_set()
            release.set()
        holder.join(timeout=20)
        assert holder.exitcode == 0
        assert holder_result.get(timeout=1) == ("ok", _holder_refreshed_token())
        stored = json.loads(
            named_account_credentials(tmp_path, "codex", "work").path.read_text()
        )
        assert stored["access_token"] == _holder_refreshed_token()
    finally:
        release.set()
        checked.set()
        for process in (turn, holder):
            if process.pid is not None:
                if process.is_alive():
                    process.kill()
                process.join(timeout=5)
            process.close()
        for queue in (holder_result, turn_result):
            queue.close()
            queue.join_thread()


def _park_lock_wait_after_busy_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """Park the worker inside the real ``_bounded_guard`` after a real busy attempt.

    Returns ``(waiting, checked)``. ``waiting`` is set when a real lock attempt
    raised ``AccountLockBusyError``; the worker then stays parked inside the
    bounded wait until the test sets ``checked``, so the bounded timeout cannot
    end the operation before the loop-side checks ran on a slow runner. The
    test sets ``checked`` after those checks and again in ``finally``. The park
    is bounded by a hang guard only.
    """

    waiting = threading.Event()
    checked = threading.Event()
    original_bounded_guard = account_store._bounded_guard

    def observe_lock_wait(guard, timeout):
        @contextmanager
        def busy_attempt():
            with ExitStack() as stack:
                try:
                    home_fd = stack.enter_context(guard())
                except AccountLockBusyError:
                    waiting.set()
                    checked.wait(hang_guard(10))
                    raise
                yield home_fd

        return original_bounded_guard(busy_attempt, timeout)

    # test-contract: seam parks the existing worker-thread lock boundary after
    # a real busy attempt; the real bounded guard then times out.
    monkeypatch.setattr(account_store, "_bounded_guard", observe_lock_wait)
    return waiting, checked


@pytest.mark.asyncio
async def test_access_token_times_out_when_another_process_holds_registry_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = AccountId("codex", "work")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    await asyncio.to_thread(credential.save, tokens())
    monkeypatch.setattr(account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(account_store, "ACCOUNT_LOCK_TURN_WAIT_SECONDS", 0.05)
    lock_waiting, lock_wait_checked = _park_lock_wait_after_busy_attempt(monkeypatch)
    async with _registry_lock_holder(tmp_path):
        operation: asyncio.Task[str] | None = None
        progress_future: asyncio.Future[None] | None = None
        try:
            async with httpx.AsyncClient() as client:
                operation = asyncio.create_task(credential.access_token(client))
                assert await await_or_fail(
                    asyncio.to_thread(lock_waiting.wait, 10),
                    what="registry lock-wait signal",
                )
                loop = asyncio.get_running_loop()
                progress_future = loop.create_future()

                def mark_progress() -> None:
                    if (
                        operation is not None
                        and not operation.done()
                        and not progress_future.done()
                    ):
                        progress_future.set_result(None)

                loop.call_soon(mark_progress)
                done, _ = await await_or_fail(
                    asyncio.wait(
                        (progress_future, operation),
                        timeout=10,
                        return_when=asyncio.FIRST_COMPLETED,
                    ),
                    what="event-loop progress during registry lock wait",
                )
                assert progress_future in done, (
                    "registry lock wait completed without event-loop progress"
                )
                assert not operation.done()
                lock_wait_checked.set()
                with pytest.raises(AccountCredentialLockTimeoutError):
                    await await_or_fail(operation, what="access token")
        finally:
            # unpark the worker thread before draining, so cancel/drain cannot hang.
            lock_wait_checked.set()
            if progress_future is not None and not progress_future.done():
                progress_future.cancel()
            if operation is not None and not operation.done():
                operation.cancel()
            if operation is not None:
                await await_or_fail(
                    asyncio.gather(operation, return_exceptions=True),
                    what="access token operation",
                )


@pytest.mark.asyncio
async def test_registry_lock_timeout_reaches_tui_turn_error_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = AccountId("codex", "work")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    await asyncio.to_thread(credential.save, tokens())
    monkeypatch.setattr(account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(account_store, "ACCOUNT_LOCK_TURN_WAIT_SECONDS", 0.05)

    class TurnSetupBackend:
        @owned_completion
        async def complete(self, _messages, _tool_schemas):
            async with httpx.AsyncClient() as client:
                await credential.access_token(client)
            if False:
                yield

    waits: list[float] = []

    async def retry_now(delay: float) -> None:
        waits.append(delay)

    backend = TurnSetupBackend()
    # the turn retries the lock wait; skip only the backoff sleep, not the lock attempts
    backend._completion_wait = retry_now
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="gpt-5.4",
        console=Console(file=StringIO(), force_terminal=False),
    )
    rendered: list[object] = []
    app._print = rendered.append
    try:
        async with _registry_lock_holder(tmp_path):
            await await_or_fail(
                app._consume_turn("hello"), what="TUI account-lock timeout turn"
            )
            output = StringIO()
            console = Console(file=output, force_terminal=False, width=100)
            for item in rendered:
                console.print(item)
            plain = Text.from_ansi(output.getvalue()).plain
            assert len(waits) == MAX_ACCOUNT_LOCK_ATTEMPTS - 1
            assert plain.count("waiting for account lock") == len(waits)
            assert plain.index("waiting for account lock") < plain.index(
                "account busy · account_lock_timeout"
            )
            assert "retry: ctrl+y" in plain
    finally:
        store.close()


@pytest.mark.asyncio
async def test_credential_store_while_async_guard_holds_lifecycle_lock_does_not_block_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential = named_account_credentials(tmp_path, "codex")
    await asyncio.to_thread(credential.save, tokens())
    monkeypatch.setattr(account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0.05)
    lock_waiting, lock_wait_checked = _park_lock_wait_after_busy_attempt(monkeypatch)

    operation: asyncio.Task[object] | None = None
    progress_future: asyncio.Future[None] | None = None
    try:
        async with credential._async_guard(registry=False, timeout=30):
            operation = asyncio.create_task(
                asyncio.to_thread(credential_store, "codex", home=tmp_path)
            )
            assert await await_or_fail(
                asyncio.to_thread(lock_waiting.wait, 10),
                what="credential store lock-wait signal",
            )

            loop = asyncio.get_running_loop()
            progress_future = loop.create_future()

            def mark_progress() -> None:
                if (
                    operation is not None
                    and not operation.done()
                    and not progress_future.done()
                ):
                    progress_future.set_result(None)

            loop.call_soon(mark_progress)
            done, _ = await await_or_fail(
                asyncio.wait(
                    (progress_future, operation),
                    timeout=10,
                    return_when=asyncio.FIRST_COMPLETED,
                ),
                what="event-loop progress during credential store lock wait",
            )
            assert progress_future in done, (
                "credential store lock wait completed without event-loop progress"
            )
            assert not operation.done()
            lock_wait_checked.set()
            with pytest.raises(AccountError):
                await await_or_fail(operation, what="credential store")
    finally:
        lock_wait_checked.set()
        if progress_future is not None and not progress_future.done():
            progress_future.cancel()
        if operation is not None and not operation.done():
            operation.cancel()
        if operation is not None:
            await await_or_fail(
                asyncio.gather(operation, return_exceptions=True),
                what="credential store operation",
            )


def test_resolve_account_does_not_migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _write_legacy(tmp_path, "codex")
    store = AccountStore(tmp_path)
    monkeypatch.setattr(store, "migrate", Mock(side_effect=AssertionError("migrated")))

    assert store.resolve_account("codex") == AccountId("codex", "default")
    assert legacy.exists()

    calls = 0
    original_migrate = AccountStore.migrate

    def migrate_once(self: AccountStore) -> None:
        nonlocal calls
        calls += 1
        original_migrate(self)

    monkeypatch.setattr(AccountStore, "migrate", migrate_once)
    monkeypatch.setattr(tui_bootstrap, "env_home", lambda: tmp_path)
    sentinel = object()
    # test-contract: seam isolates migration from TUI construction
    monkeypatch.setattr(tui_bootstrap, "_create_app_with_root", lambda *_args: sentinel)

    assert tui_bootstrap.create_app(SimpleNamespace(no_session=False, provider="codex")) is sentinel
    assert calls == 1
    assert not legacy.exists()


@pytest.mark.asyncio
async def test_blocking_account_lock_on_loop_thread_raises(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    lease = await asyncio.to_thread(account_store.open_writer, tmp_path)
    try:
        with (
            store._home() as home_fd,
            pytest.raises(AccountLoopThreadLockError, match="event-loop thread"),
            store._lock_at(home_fd, ".accounts.lock"),
        ):
            pass
    finally:
        lease.close()


def tokens() -> OAuthTokens:
    return OAuthTokens(_SENTINEL, "refresh-secret", 9_999_999_999.0)


def _jwt_token(claims: dict[str, object]) -> str:
    def segment(value: dict[str, object]) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")

    return ".".join((segment({"alg": "none"}), segment(claims), "signature"))


def test_no_writable_credential_store_outside_account_credentials() -> None:
    assert not hasattr(AccountStore, "ensure_" + "account")
    storage_methods = {"save", "access_token"}
    driver_methods = {"read", *storage_methods}
    assert not any(
        inspect.isclass(value) and storage_methods <= set(dir(value))
        for value in vars(oauth_module).values()
    )
    for module, driver_name in (
        (anthropic_module, "AnthropicCredentialDriver"),
        (codex_module, "CodexCredentialDriver"),
    ):
        driver = getattr(module, driver_name)
        assert not driver_methods & set(dir(driver))
        assert not any(isinstance(value, Path) for value in vars(driver()).values())


def test_missing_codex_login_raises_login_required_error(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "codex")

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    with pytest.raises(codex_module.CodexLoginRequiredError):
        asyncio.run(access())


def test_missing_anthropic_login_keeps_auth_error_type(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "anthropic")

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    with pytest.raises(anthropic_module.AnthropicAuthError):
        asyncio.run(access())


def test_explicit_credential_store_has_no_recovery_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, account.provider, account.name).save(tokens())

    def fail_resolve(*_args: object, **_kwargs: object) -> AccountId:
        raise AssertionError(
            "explicit account construction must not recover credentials"
        )

    monkeypatch.setattr(AccountStore, "resolve_account", fail_resolve)
    credential = credential_store("codex", home=tmp_path, account=account)
    assert credential is not None
    assert credential.account == account


@pytest.mark.parametrize("provider", ["claude", "codex"])
def test_provider_driver_refresh_through_account_credentials_keeps_headers_and_rotation(
    provider: str, tmp_path: Path
) -> None:
    account_provider = "anthropic" if provider == "claude" else provider
    old = OAuthTokens("old-access", "old-refresh", 1.0)
    named_account_credentials(tmp_path, account_provider).save(old)
    credential = credential_store(provider, home=tmp_path)
    assert credential is not None
    credential._driver.token_url = "https://refresh.test/token"
    requests: list[httpx.Request] = []

    def refresh(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": "new-access",
                "refresh_token": "new-refresh",
                "expires_in": 3600,
            },
        )

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(refresh)) as client:
            return await credential.refresh_token(client)

    assert asyncio.run(run()) == "new-access"
    request = requests.pop()
    assert request.headers["accept"] == "application/json"
    if provider == "claude":
        assert request.headers["content-type"] == "application/json"
        assert json.loads(request.content) == {
            "grant_type": "refresh_token",
            "client_id": anthropic_module.CLIENT_ID,
            "refresh_token": "old-refresh",
        }
    else:
        assert request.headers["content-type"] == "application/x-www-form-urlencoded"
        assert request.content.decode() == (
            "grant_type=refresh_token&refresh_token=old-refresh&client_id="
            + codex_module.CODEX_CLIENT_ID
        )
    persisted = credential.read()
    assert persisted is not None
    assert persisted.refresh_token == "new-refresh"


@pytest.mark.parametrize(
    ("provider", "driver_type"),
    [
        ("anthropic", anthropic_module.AnthropicCredentialDriver),
        ("codex", codex_module.CodexCredentialDriver),
    ],
)
@pytest.mark.parametrize(
    ("status_code", "body", "expected_code", "login_required"),
    [
        (400, {"error": "invalid_grant"}, "auth_error", True),
        (400, {"error": "invalid_request"}, "http_error", False),
        (401, {"error": "rejected"}, "auth_error", True),
        (429, {"error": "rate_limited"}, "http_error", False),
        (500, {"error": "server_error"}, "http_error", False),
    ],
)
def test_oauth_refresh_response_classifies_auth_rejection_only(
    provider: str,
    driver_type: type,
    status_code: int,
    body: dict[str, str],
    expected_code: str,
    login_required: bool,
) -> None:
    driver = driver_type(token_url="https://refresh.test/token")

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(status_code, json=body)
            )
        ) as client:
            with pytest.raises(RuntimeError) as raised:
                await driver.refresh("old-refresh", client)
        assert raised.value.code == expected_code
        assert raised.value.status_code == status_code
        assert isinstance(raised.value, ProviderLoginRequiredError) is login_required
        assert str(raised.value) == (
            f"{'Claude' if provider == 'anthropic' else 'Codex'} OAuth token refresh "
            f"failed with HTTP {status_code}"
        )

    asyncio.run(run())


@pytest.mark.parametrize(
    "code",
    ["invalid_grant", "refresh_token_reused", "refresh_token_expired", "refresh_token_invalidated"],
)
def test_oauth_refresh_nested_rejection_requires_login(code: str) -> None:
    outcome = classify_oauth_refresh_failure(
        status_code=400, response_body={"error": {"code": code}}
    )
    assert outcome is OAuthRefreshFailure.LOGIN_REQUIRED


@pytest.mark.parametrize(
    "driver_type",
    [anthropic_module.AnthropicCredentialDriver, codex_module.CodexCredentialDriver],
)
def test_oauth_refresh_network_failure_is_not_auth_error(driver_type: type) -> None:
    driver = driver_type(token_url="https://refresh.test/token")

    def disconnect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(disconnect)
        ) as client:
            with pytest.raises(RuntimeError) as raised:
                await driver.refresh("old-refresh", client)
        assert raised.value.code != "auth_error"

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["anthropic", "codex"])
def test_oauth_refresh_deadline_is_transient_http_error(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential = named_account_credentials(tmp_path, provider)
    credential.save(OAuthTokens("old-access", "old-refresh", 1.0))
    monkeypatch.setattr(account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0)

    async def blocked_refresh(
        _refresh_token: str, _client: httpx.AsyncClient
    ) -> OAuthTokens:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(credential, "refresh", blocked_refresh)

    async def run() -> None:
        async with httpx.AsyncClient() as client:
            with pytest.raises(RuntimeError) as raised:
                await credential.access_token(client)
        assert raised.value.code == "http_error"
        assert retryable_provider_error(raised.value)
        assert isinstance(raised.value.__cause__, TimeoutError)

    asyncio.run(run())


def test_anthropic_email_address_captured_on_refresh(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "anthropic")
    credential.save(OAuthTokens("old-access", "old-refresh", 1.0))
    credential._driver.token_url = "https://refresh.test/token"

    def refresh(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "new-access",
                "refresh_token": "new-refresh",
                "expires_in": 3600,
                "account": {"email_address": "claude@example.com"},
                "organization": {"name": "Acme"},
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(refresh)) as client:
            await credential.refresh_token(client)

    asyncio.run(run())
    persisted = credential.read()
    assert persisted is not None
    assert persisted.email == "claude@example.com"
    assert persisted.workspace == "Acme"


def _write_legacy(home: Path, provider: str) -> Path:
    initialize_storage_home(home)
    path = home / f"{provider}-oauth.json"
    path.write_text(json.dumps(tokens().to_dict()))
    return path


def _migration_worker(home: str, start: multiprocessing.synchronize.Event) -> None:
    start.wait()
    AccountStore(home).migrate()


def _login_lock_worker(
    home: str,
    ready: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    with AccountStore(home).provider_login_lock("anthropic"):
        ready.set()
        release.wait()


@pytest.mark.parametrize("provider", ["anthropic", "codex"])
def test_migration_happy_path(provider: str, tmp_path: Path) -> None:
    legacy = _write_legacy(tmp_path, provider)

    store = AccountStore(tmp_path)
    store.migrate()

    destination = store.credential_path(AccountId(provider, "default"))
    assert json.loads(destination.read_text()) == tokens().to_dict()
    assert not legacy.exists()
    assert store.default(provider) == AccountId(provider, "default")


def test_migration_happy_path_anthropic(tmp_path: Path) -> None:
    test_migration_happy_path("anthropic", tmp_path)


def test_migration_bounds_refused_directory_warnings(tmp_path: Path) -> None:
    # a long home path (as on CI runners) must not hide the account name
    home = initialize_storage_home(tmp_path / ("h" * 150))
    _write_empty_registry(home)
    provider_root = home / "accounts" / "codex"
    provider_root.mkdir(parents=True)
    for index in range(20):
        directory = provider_root / f"account-{index}"
        directory.mkdir()
        (directory / "oauth.json").write_text("secret")
        os.chmod(directory, 0o755)

    warnings = AccountStore(home).migrate()

    assert len(warnings) == 6
    assert all(len(warning) < 300 for warning in warnings)
    assert "account-0" in " ".join(warnings)
    assert warnings[-1] == "and 15 more account directories could not be cleaned up"


def test_migration_happy_path_codex(tmp_path: Path) -> None:
    test_migration_happy_path("codex", tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        "accounts_directory",
        "provider_directory",
        "account_directory",
        "credential_file",
        "credential_directory_sync",
        "credential_verification",
        "registry_file",
        "registry_directory_sync",
        "legacy_unlink",
        "legacy_directory_sync",
    ],
)
def test_migration_crash_at_each_step_keeps_a_working_login(
    step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _write_legacy(tmp_path, "anthropic")
    counts: dict[str, int] = {}

    patched_owner = account_store

    def wrap(name: str, predicate, owner=account_store):
        nonlocal patched_owner
        patched_owner = owner
        original = getattr(owner, name)

        def crashing(*args, **kwargs):
            result = original(*args, **kwargs)
            counts[name] = counts.get(name, 0) + 1
            if predicate(args, counts[name]):
                raise SystemExit("simulated process death")
            return result

        monkeypatch.setattr(owner, name, crashing)
        return original

    if step == "accounts_directory":
        original = wrap(
            "_mkdir_child_durable", lambda args, count: args[1] == "accounts"
        )
    elif step == "provider_directory":
        original = wrap(
            "_mkdir_child_durable",
            lambda args, count: args[1] == "anthropic" and count == 5,
        )
    elif step == "account_directory":
        original = wrap(
            "_mkdir_child_durable",
            lambda args, count: args[1] == "default" and count == 6,
        )
    elif step == "credential_file":
        original = wrap("atomic_publish", lambda args, count: args[1] == "oauth.json")
    elif step == "credential_directory_sync":
        original = wrap(
            "_stage_account_tokens", lambda args, count: True, owner=AccountStore
        )
    elif step == "credential_verification":
        original = wrap("_read_tokens", lambda args, count: count == 2)
    elif step == "registry_file":
        original = wrap(
            "atomic_publish", lambda args, count: args[1] == "accounts.json"
        )
    elif step == "registry_directory_sync":
        original = wrap("_write_registry", lambda args, count: True, AccountStore)
    elif step == "legacy_unlink":
        original = wrap("_unlink_legacy_file", lambda args, count: True)
    else:
        original = wrap("_unlink_legacy", lambda args, count: True)

    with pytest.raises(SystemExit, match="simulated process death"):
        AccountStore(tmp_path).migrate()
    monkeypatch.setattr(
        patched_owner,
        {
            "accounts_directory": "_mkdir_child_durable",
            "provider_directory": "_mkdir_child_durable",
            "account_directory": "_mkdir_child_durable",
            "credential_file": "atomic_publish",
            "credential_directory_sync": "_stage_account_tokens",
            "credential_verification": "_read_tokens",
            "registry_file": "atomic_publish",
            "registry_directory_sync": "_write_registry",
            "legacy_unlink": "_unlink_legacy_file",
            "legacy_directory_sync": "_unlink_legacy",
        }[step],
        original,
    )

    store = AccountStore(tmp_path)
    store.migrate()
    destination = store.credential_path(AccountId("anthropic", "default"))
    registered = store.default("anthropic") == AccountId("anthropic", "default")
    assert registered and destination.exists()
    assert not legacy.exists()
    assert json.loads(destination.read_text()) == tokens().to_dict()
    assert not list(tmp_path.rglob("*.tmp"))


def test_concurrent_migration_in_two_processes_keeps_one_login(tmp_path: Path) -> None:
    _write_legacy(tmp_path, "codex")
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    processes = [
        context.Process(target=_migration_worker, args=(str(tmp_path), start))
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    start.set()
    for process in processes:
        join_spawned(process, what="migration process")
        assert process.exitcode == 0

    store = AccountStore(tmp_path)
    assert store.list() == [AccountId("codex", "default")]
    assert store.default("codex") == AccountId("codex", "default")
    assert json.loads(store.registry.read_text())["version"] == 1
    assert not list(tmp_path.rglob("*.tmp"))


def test_migration_is_noop_when_already_migrated(tmp_path: Path) -> None:
    legacy = _write_legacy(tmp_path, "anthropic")
    store = AccountStore(tmp_path)
    store.migrate()
    before = (
        store.registry.read_bytes(),
        store.credential_path(AccountId("anthropic", "default")).read_bytes(),
    )

    store.migrate()

    assert not legacy.exists()
    assert before == (
        store.registry.read_bytes(),
        store.credential_path(AccountId("anthropic", "default")).read_bytes(),
    )


def test_migration_does_not_lose_a_legacy_login_that_expires_later_than_migrated_copy(
    tmp_path: Path,
) -> None:
    _write_legacy(tmp_path, "codex")
    store = AccountStore(tmp_path)
    store.migrate()
    destination = store.credential_path(AccountId("codex", "default"))
    destination_mtime = destination.stat().st_mtime_ns
    newer = OAuthTokens("newer-access", "newer-refresh", 10_000_000_000.0)
    legacy = tmp_path / "codex-oauth.json"
    legacy.write_text(json.dumps(newer.to_dict()))
    # a restored copy: the newer login carries the older mtime
    older_mtime = destination_mtime - 1_000_000_000
    os.utime(legacy, ns=(older_mtime, older_mtime))

    store.migrate()

    assert json.loads(destination.read_text()) == newer.to_dict()
    assert not legacy.exists()


def test_migration_keeps_a_corrupt_legacy_login_and_migrates_the_other_provider(
    tmp_path: Path,
) -> None:
    codex_legacy = _write_legacy(tmp_path, "codex")
    corrupt = tmp_path / "anthropic-oauth.json"
    corrupt.write_text("{corrupt")
    store = AccountStore(tmp_path)

    warning = f"kept {corrupt}: it is not a valid OAuth login; move it aside or delete it, then restart zeta"
    assert store.migrate() == (warning,)

    assert corrupt.read_text() == "{corrupt"
    assert not codex_legacy.exists()
    assert json.loads(store.credential_path(AccountId("codex", "default")).read_text()) == tokens().to_dict()
    assert store.migrate() == (warning,)


# in-process: a headless start would try a network refresh of the 0-expiry account token
@pytest.mark.parametrize("registry", [False, True], ids=("registry-missing", "registry-loaded"))
@pytest.mark.parametrize("legacy_mtime_newer", [False, True], ids=("account-mtime-newer", "legacy-mtime-newer"))
def test_migration_keeps_both_logins_when_the_account_file_has_no_expiry(
    tmp_path: Path, legacy_mtime_newer: bool, registry: bool
) -> None:
    account = AccountId("codex", "default")
    store = build_account_home(tmp_path, (account,), available=(account,), defaults=(account,))
    registry_bytes = store.registry.read_bytes()
    if not registry:
        store.registry.unlink()
    destination = store.credential_path(account)
    destination.write_text(json.dumps({"access_token": "old-access", "refresh_token": "old-refresh"}))
    legacy = tmp_path / "codex-oauth.json"
    legacy.write_text(json.dumps(OAuthTokens("new-access", "new-refresh", 9.5e9).to_dict()))
    newer, older = 1_700_000_001_000_000_000, 1_700_000_000_000_000_000
    os.utime(legacy, ns=(newer, newer) if legacy_mtime_newer else (older, older))
    os.utime(destination, ns=(older, older) if legacy_mtime_newer else (newer, newer))
    account_bytes, legacy_bytes = destination.read_bytes(), legacy.read_bytes()

    warnings = AccountStore(tmp_path).migrate()

    assert destination.read_bytes() == account_bytes
    assert legacy.read_bytes() == legacy_bytes
    warning = (
        f"kept {destination} and {legacy}: could not tell which login is newer; "
        "delete the one you do not want, then restart zeta"
    )
    assert [w for w in warnings if "could not tell which login is newer" in w] == [warning]
    if registry:
        assert store.registry.read_bytes() == registry_bytes
    else:
        assert not store.registry.exists()


def test_account_files_are_0600_and_dirs_are_private(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    named_account_credentials(tmp_path, "codex", "personal").save(tokens())
    with store.provider_login_lock("codex"):
        pass
    store.migrate()

    paths = list(tmp_path.rglob("*"))
    assert all(path.stat().st_mode & 0o777 == 0o700 for path in paths if path.is_dir())
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in paths if path.is_file())


def test_no_token_text_in_errors_logs_or_registry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    named_account_credentials(tmp_path, "anthropic", "work").save(tokens())

    assert _SENTINEL not in caplog.text
    metadata = [
        path
        for path in tmp_path.rglob("*")
        if path.is_file() and path.name != "oauth.json"
    ]
    assert all(_SENTINEL not in path.read_text() for path in metadata)


def test_concurrent_login_is_rejected_per_provider(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_login_lock_worker, args=(str(tmp_path), ready, release)
    )
    process.start()
    try:
        wait_ready(ready, what="login lock holder")
        with (
            pytest.raises(AccountError, match="login.*already in progress"),
            AccountStore(tmp_path).provider_login_lock("anthropic"),
        ):
            pytest.fail("second login acquired the provider lock")
    finally:
        release.set()
        process.join(timeout=10)
    assert process.exitcode == 0


def test_cli_login_does_not_overwrite_legacy_login_without_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _write_legacy(tmp_path, "anthropic")
    expected = json.loads(legacy.read_text())
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)

    async def login_must_not_run(*_args, **_kwargs):
        raise AssertionError("login started before the existing account was checked")

    monkeypatch.setattr(cli_main, "run_login", login_must_not_run)

    with pytest.raises(AccountError, match="already exists"):
        cli_main._run_login("anthropic", "default", False)

    destination = AccountStore(tmp_path).credential_path(
        AccountId("anthropic", "default")
    )
    assert not legacy.exists()
    assert json.loads(destination.read_text()) == expected


def test_cli_login_decision_expiry_shows_safe_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_login(*_args: object) -> None:
        raise LoginPublicationError

    monkeypatch.setattr(cli_main, "_run_login", fail_login)
    args = SimpleNamespace(provider="anthropic", account="default", replace=False)

    assert cli_main._handle_login(args) == 1
    assert capsys.readouterr().err == (
        "login failed: Login could not be saved; try again.\n"
    )


@pytest.mark.parametrize("provider", ["anthropic", "codex"])
@pytest.mark.parametrize("invalid_response", [False, True])
def test_cli_login_provider_failure_has_safe_cause_and_recovery(
    provider: str,
    invalid_response: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reject_provider_token_exchange(
        monkeypatch, provider, invalid_response=invalid_response
    )
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))

    assert cli_main.main(["login", provider, "--account", "work"]) == 1
    output = capsys.readouterr()
    assert output.err == (
        "login failed: the provider rejected the login or returned an invalid "
        "callback; retry in a new browser window\n"
    )
    assert "secret-token-body" not in output.out + output.err


def test_cli_login_lock_failure_has_safe_cause_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    holder = context.Process(
        target=hold_provider_login_lock,
        args=(str(account_home(home)), "anthropic", ready, release),
    )
    holder.start()
    monkeypatch.setenv("ZETA_HOME", str(home))
    try:
        wait_ready(ready, what="provider login lock holder")
        assert cli_main.main(["login", "anthropic", "--account", "work"]) == 1
        assert capsys.readouterr().err == (
            "login failed: a login for this provider is already in progress; "
            "close the other login and retry\n"
        )
    finally:
        release.set()
        holder.join(timeout=10)
    assert holder.exitcode == 0


def test_cli_login_callback_port_failure_has_safe_cause_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        monkeypatch.setattr(
            provider_login_module,
            "DEFAULT_CODEX_REDIRECT_URI",
            f"http://localhost:{port}/auth/callback",
        )
        monkeypatch.setenv("ZETA_HOME", str(home))

        assert cli_main.main(["login", "codex", "--account", "work"]) == 1

    assert capsys.readouterr().err == (
        f"login failed: port {port} is already in use for codex login — close "
        "any other Codex login and retry\n"
    )


def test_accounts_list_shows_migrated_legacy_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    legacy = _write_legacy(tmp_path, "codex")
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    args = SimpleNamespace(action=None, account=None, json=False)

    assert cli_main._handle_accounts(args) == 0

    assert capsys.readouterr().out == ("codex:default  ★ default\n  usage unknown\n")
    assert not legacy.exists()


def test_named_login_registers_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def complete_login(provider, _pkce_values):
        await asyncio.to_thread(provider.credential_store.save, tokens())

    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    monkeypatch.setattr(cli_main, "run_login", complete_login)

    assert cli_main._run_login("anthropic", "work", False) is None

    store = AccountStore(tmp_path)
    assert store.list() == [AccountId("anthropic", "work")]
    assert (
        json.loads(store.credential_path(AccountId("anthropic", "work")).read_text())
        == tokens().to_dict()
    )


@pytest.mark.parametrize("same", [True, False])
def test_login_warns_on_same_identity_and_never_prints_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    same: bool,
) -> None:
    email, workspace = "same.person@example.test", "Same Org"
    named_account_credentials(tmp_path, "anthropic", "default").save(
        OAuthTokens("token-default", "refresh", 9_999_999_999.0, email, workspace)
    )
    new_email = email if same else "other.person@example.test"

    async def complete_login(provider, _pkce_values):
        new = OAuthTokens("token-new", "refresh", 9_999_999_999.0, new_email, workspace)
        await asyncio.to_thread(provider.credential_store.save, new)

    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    monkeypatch.setattr(cli_main, "run_login", complete_login)
    args = SimpleNamespace(provider="anthropic", account="default2", replace=False)

    assert cli_main._handle_login(args) == 0

    captured = capsys.readouterr()
    if same:
        assert captured.err == (
            "warning: anthropic:default2 signs in to the same provider account as "
            "anthropic:default; they share one usage limit, so switching between them "
            "does not help\n"
        )
    else:
        assert captured.err == ""
    for secret in (email, new_email, workspace):
        assert secret not in captured.out + captured.err
    assert AccountId("anthropic", "default2") in AccountStore(tmp_path).list()


@pytest.mark.asyncio
async def test_tui_login_shows_the_same_identity_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.tui.slash_handlers as tui_slash_handlers

    home = tmp_path / "home"
    email, workspace = "same.person@example.test", "Same Org"
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "default").save,
        OAuthTokens("token-default", "refresh", 9_999_999_999.0, email, workspace),
    )

    def login(home_arg, provider, label):
        named_account_credentials(home_arg, provider, label).save(
            OAuthTokens("token-new", "refresh", 9_999_999_999.0, email, workspace)
        )

    monkeypatch.setattr(tui_slash_handlers, "login_named_account", login)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = lambda _renderable: None
    try:
        result = await app._slash_commands.dispatch_async(app, "/accounts login anthropic Work")
        assert result == (
            "logged in as anthropic:work\nwarning: anthropic:work signs in to the same provider "
            "account as anthropic:default; they share one usage limit, so switching between "
            "them does not help"
        )
        assert email not in result and workspace not in result
    finally:
        await app.close()
        opened.store.close()


def test_default_set_and_read_back(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    personal = AccountId("anthropic", "personal")
    named_account_credentials(tmp_path, "anthropic", "work").save(tokens())
    named_account_credentials(tmp_path, "anthropic", "personal").save(tokens())

    store.set_default(personal)

    assert store.default("anthropic") == personal


def test_default_to_unknown_account_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(AccountError, match="/accounts"):
        AccountStore(tmp_path).set_default(AccountId("anthropic", "work"))


def test_login_then_runtime_reads_the_new_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def complete_login(provider, _pkce_values):
        await asyncio.to_thread(provider.credential_store.save, tokens())

    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    monkeypatch.setattr(cli_main, "run_login", complete_login)

    assert cli_main._run_login("anthropic", "work", False) is None
    backend, _ = build_backend("claude", None, home=tmp_path)

    assert backend.token_store.read() == tokens()
    assert backend.token_store.path == AccountStore(tmp_path).credential_path(
        AccountId("anthropic", "work")
    )


def test_migration_then_every_reader_uses_the_account_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _write_legacy(tmp_path, "anthropic")
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    AccountStore(tmp_path).migrate()

    primary, _ = build_backend("claude", None, home=tmp_path)
    memory, _ = build_backend("claude", None, home=tmp_path)
    child, error = resolve_child_backend(
        SimpleNamespace(
            backend=None,
            context_assembler=SimpleNamespace(token_budget=200_000),
        ),
        "claude-sonnet-4-6",
    )
    monkeypatch.setattr(
        tui_models.httpx,
        "get",
        lambda *args, **kwargs: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"data": []},
        ),
    )
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)
    context = SessionAccountContext.load(tmp_path, manager, opened.metadata)
    assert (
        tui_models.load_model_catalog("claude", account_context=context) == frozenset()
    )
    opened.store.close()

    expected = AccountStore(tmp_path).credential_path(AccountId("anthropic", "default"))
    assert error is None
    assert child is not None
    stores = [
        primary.token_store,
        child.token_store,
        memory.token_store,
        credential_store("claude", home=tmp_path),
    ]
    assert all(store.path == expected and store.read() == tokens() for store in stores)
    assert not legacy.exists()


def test_refresh_after_migration_writes_the_account_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expired = OAuthTokens("old-access", "old-refresh", 1.0)
    fresh = OAuthTokens("fresh-access", "fresh-refresh", 9_999_999_999.0)
    initialize_storage_home(tmp_path)
    (tmp_path / "anthropic-oauth.json").write_text(json.dumps(expired.to_dict()))
    AccountStore(tmp_path).migrate()
    store = credential_store("claude", home=tmp_path)

    async def return_fresh(_refresh_token: str, _client: httpx.AsyncClient):
        return fresh

    monkeypatch.setattr(store, "refresh", return_fresh)

    async def refresh() -> str:
        async with httpx.AsyncClient() as client:
            return await store.access_token(client)

    assert asyncio.run(refresh()) == fresh.access_token
    assert store.path == AccountStore(tmp_path).credential_path(
        AccountId("anthropic", "default")
    )
    assert store.read() == fresh
    assert not (tmp_path / "anthropic-oauth.json").exists()


def test_orphan_credential_without_pending_record_is_not_registered(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "deleted")
    path = store.credential_path(account)
    path.parent.mkdir(parents=True)
    orphan = OAuthTokens("codex-access", "codex-refresh", 4_000_000_000)
    path.write_text(json.dumps(orphan.to_dict()) + "\n")
    original = path.read_bytes()

    assert store.resolve_account("anthropic", account) == account
    assert store.list() == []
    assert store.default("anthropic") is None
    assert path.read_bytes() == original


def test_pending_record_digest_mismatch_discards_record_and_keeps_credential(
    tmp_path: Path,
) -> None:
    store = AccountStore(tmp_path)
    account = AccountId("anthropic", "work")
    path = store.credential_path(account)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(tokens().to_dict()) + "\n")
    original = path.read_bytes()
    pending = path.with_name("publish-pending.json")
    pending.write_text(
        json.dumps(
            {
                "provider": account.provider,
                "name": account.name,
                "sha256": hashlib.sha256(b"different credential").hexdigest(),
            }
        )
        + "\n"
    )

    assert store.resolve_account("anthropic", account) == account
    assert store.list() == []
    assert store.default("anthropic") is None
    assert not pending.exists()
    assert path.read_bytes() == original


@pytest.mark.parametrize("publication", ["bootstrap", "login"])
def test_crash_between_credential_and_registry_publish_recovers_account(
    publication: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = OAuthTokens("staged-access", "staged-refresh", 4_000_000_000)
    credential = named_account_credentials(tmp_path, "anthropic")
    bootstrap_calls = 0

    def bootstrap() -> OAuthTokens:
        nonlocal bootstrap_calls
        bootstrap_calls += 1
        return expected

    monkeypatch.setattr(credential._driver, "bootstrap", bootstrap)
    real_write_registry = AccountStore._write_registry

    def crash(*args, **kwargs) -> None:
        raise SystemExit("simulated process death")

    monkeypatch.setattr(AccountStore, "_write_registry", crash)
    with pytest.raises(SystemExit, match="simulated process death"):
        if publication == "bootstrap":
            credential.bootstrap()
        else:
            credential.save(expected)
    # test-contract: seam restore the publication boundary before recovery
    monkeypatch.setattr(AccountStore, "_write_registry", real_write_registry)
    pending = credential.path.with_name("publish-pending.json")
    # test-contract: durability verify the crash leaves its recovery marker
    assert pending.exists()

    def bootstrap_must_not_run() -> OAuthTokens:
        raise AssertionError("bootstrap source was consulted during recovery")

    monkeypatch.setattr(credential._driver, "bootstrap", bootstrap_must_not_run)
    assert credential.store.resolve_account(
        "anthropic", credential.account
    ) == AccountId("anthropic", "default")

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    assert asyncio.run(access()) == expected.access_token
    store = AccountStore(tmp_path)
    assert store.list() == [AccountId("anthropic", "default")]
    assert store.default("anthropic") == AccountId("anthropic", "default")
    assert not pending.exists()
    assert bootstrap_calls == (1 if publication == "bootstrap" else 0)


def test_recovery_never_overwrites_a_corrupt_staged_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential = named_account_credentials(tmp_path, "codex")
    path = credential.path
    path.parent.mkdir(parents=True)
    corrupt = b"not valid oauth json\n"
    path.write_bytes(corrupt)
    path.with_name("publish-pending.json").write_text(
        json.dumps(
            {
                "provider": credential.account.provider,
                "name": credential.account.name,
                "sha256": hashlib.sha256(corrupt).hexdigest(),
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        credential._driver,
        "bootstrap",
        lambda: pytest.fail("bootstrap source was consulted during recovery"),
    )

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    with pytest.raises(AccountError, match="credentials are invalid"):
        asyncio.run(access())
    assert path.read_bytes() == corrupt
    assert not AccountStore(tmp_path).contains(AccountId("codex", "default"))


def test_bootstrap_refresh_runs_without_the_registry_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expired = OAuthTokens("expired", "refresh", 1.0)
    refreshed = OAuthTokens("fresh", "new-refresh", 4_000_000_000)
    credential = named_account_credentials(tmp_path, "codex")
    other = named_account_credentials(tmp_path, "codex", "other")
    another = named_account_credentials(tmp_path, "codex", "another")
    other.save(tokens())
    another.save(tokens())
    monkeypatch.setattr(credential._driver, "bootstrap", lambda: expired)
    refresh_started = threading.Event()
    release_refresh = threading.Event()
    refresh_done = threading.Event()
    operations_done = threading.Event()
    failures: list[BaseException] = []

    async def refresh(*_args) -> OAuthTokens:
        refresh_started.set()
        await asyncio.to_thread(release_refresh.wait)
        return refreshed

    monkeypatch.setattr(credential, "refresh", refresh)

    def resolve() -> None:
        try:

            async def access() -> None:
                async with httpx.AsyncClient() as client:
                    assert (
                        await credential.access_token(client) == refreshed.access_token
                    )

            asyncio.run(access())
        except Exception as exc:  # noqa: BLE001 - report thread failures in test
            failures.append(exc)
        finally:
            refresh_done.set()

    def mutate_registry() -> None:
        try:
            store = AccountStore(tmp_path)
            assert AccountId("codex", "default") in store.list()
            store.set_default(AccountId("codex", "another"))
        except Exception as exc:  # noqa: BLE001 - report thread failures in test
            failures.append(exc)
        finally:
            operations_done.set()

    refresh_thread = threading.Thread(target=resolve)
    refresh_thread.start()
    assert refresh_started.wait(timeout=5)
    registry_thread = threading.Thread(target=mutate_registry)
    registry_thread.start()
    try:
        assert operations_done.wait(timeout=1), (
            "registry remained locked during refresh"
        )
    finally:
        release_refresh.set()
        refresh_thread.join(timeout=5)
        registry_thread.join(timeout=5)
    assert refresh_done.is_set()
    assert not failures
    assert AccountStore(tmp_path).default("codex") == AccountId("codex", "another")


def test_bootstrap_writes_credential_registry_row_and_default_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude_home = tmp_path / ".claude"
    claude_home.mkdir()
    source = claude_home / ".credentials.json"
    source.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "bootstrap-access",
                    "refreshToken": "bootstrap-refresh",
                    "expiresAt": 4_000_000_000,
                }
            }
        )
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ZETA_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    store = credential_store("claude", home=tmp_path / "zeta")
    assert store is not None

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await store.access_token(client)

    assert asyncio.run(access()) == "bootstrap-access"
    registry = AccountStore(tmp_path / "zeta")
    assert registry.list() == [AccountId("anthropic", "default")]
    assert registry.default("anthropic") == AccountId("anthropic", "default")


def test_refresh_racing_replacement_login_keeps_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expired = OAuthTokens("old-access", "old-refresh", 1.0)
    stale = OAuthTokens("stale-refresh", "stale-refresh-token", 4_000_000_000)
    replacement = OAuthTokens("replacement", "replacement-refresh", 4_000_000_000)
    named_account_credentials(tmp_path, "codex").save(expired)
    credential = credential_store("codex", home=tmp_path)
    assert credential is not None
    refresh_started = threading.Event()
    release_refresh = threading.Event()
    replacement_started = threading.Event()
    replacement_done = threading.Event()

    async def refresh(_refresh_token: str, _client: httpx.AsyncClient) -> OAuthTokens:
        refresh_started.set()
        await asyncio.to_thread(release_refresh.wait)
        return stale

    monkeypatch.setattr(credential, "refresh", refresh)

    def replace_login() -> None:
        replacement_started.set()
        named_account_credentials(tmp_path, "codex").save(replacement)
        replacement_done.set()

    async def race() -> None:
        async with httpx.AsyncClient() as client:
            refresh_task = asyncio.create_task(credential.access_token(client))
            await asyncio.to_thread(refresh_started.wait)
            replacement_thread = threading.Thread(target=replace_login)
            replacement_thread.start()
            await asyncio.to_thread(replacement_started.wait)
            # Old code publishes replacement while refresh is paused. The shared
            # lifecycle lock makes replacement wait until refresh publishes.
            await asyncio.to_thread(replacement_done.wait, 0.2)
            release_refresh.set()
            await refresh_task
            replacement_thread.join(timeout=5)
            assert not replacement_thread.is_alive()

    asyncio.run(race())
    assert credential.read() == replacement
    assert not list((tmp_path / "accounts").rglob(".oauth.json.lock"))


def test_account_credential_read_rejects_symlink_and_hardlink(tmp_path: Path) -> None:
    for kind in ("symlink", "hardlink"):
        home = tmp_path / kind
        account = AccountId("codex", "default")
        registry = AccountStore(home)
        named_account_credentials(home, "codex").save(tokens())
        path = registry.credential_path(account)
        credential = credential_store("codex", home=home)
        assert credential is not None
        outside = home / "outside.json"
        outside.write_text(json.dumps(tokens().to_dict()))
        path.unlink()
        if kind == "symlink":
            path.symlink_to(outside)
        else:
            path.hardlink_to(outside)

        with pytest.raises(RuntimeError):
            credential.read()


def test_account_credential_write_fsyncs_file_then_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    named_account_credentials(tmp_path, "codex").save(tokens())
    credential = credential_store("codex", home=tmp_path)
    assert credential is not None
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def observed_fsync(fd: int) -> None:
        events.append(
            "directory-fsync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file-fsync"
        )
        real_fsync(fd)

    def observed_replace(*args, **kwargs) -> None:
        events.append("replace")
        real_replace(*args, **kwargs)

    monkeypatch.setattr(account_store.os, "fsync", observed_fsync)
    monkeypatch.setattr(account_store.os, "replace", observed_replace)
    monkeypatch.setattr(oauth_module.os, "fsync", observed_fsync)
    monkeypatch.setattr(oauth_module.os, "replace", observed_replace)

    credential.save(OAuthTokens("new", "new-refresh", 4_000_000_000))

    assert events.index("file-fsync") < events.index("replace")
    assert events.index("replace") < events.index("directory-fsync")


def test_cli_and_serve_login_share_provider_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_entered = threading.Event()
    release_cli = threading.Event()
    serve_entered = threading.Event()

    async def cli_login(provider, _pkce_values):
        cli_entered.set()
        await asyncio.to_thread(release_cli.wait)
        await asyncio.to_thread(provider.credential_store.save, tokens())

    async def serve_login(*args, **kwargs):
        serve_entered.set()

    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    monkeypatch.setattr(cli_main, "run_login", cli_login)
    monkeypatch.setattr(server_login, "run_login", serve_login)
    cli_thread = threading.Thread(target=cli_main._run_login, args=("anthropic",))
    cli_thread.start()
    assert cli_entered.wait(timeout=5)

    async def run_serve_login() -> dict:
        return await isolated_logins(tmp_path)._run(
            "claude", asyncio.get_running_loop().create_future()
        )

    try:
        result = asyncio.run(run_serve_login())
    finally:
        release_cli.set()
        cli_thread.join(timeout=5)

    assert not cli_thread.is_alive()
    assert result["state"] == "failed"
    assert not serve_entered.is_set()


def test_accounts_default_invalid_input_is_a_command_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)

    assert cli_main.main(["accounts", "default", "BOGUS:x"]) != 0

    output = capsys.readouterr()
    assert "invalid account id" in output.err.lower()
    assert _SENTINEL not in output.err


def test_new_session_pins_global_default_in_meta(tmp_path: Path) -> None:
    home = tmp_path / "home"
    account = AccountId("anthropic", "work")
    named_account_credentials(home, "anthropic", "work").save(tokens())
    AccountStore(home).set_default(account)
    manager = SessionManager(home)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)

    resolver = SessionAccountContext.load(home, manager, opened.metadata)

    assert resolver.resolve("claude") == account
    assert manager.read_metadata(opened.metadata.session_id).selected_accounts == {
        "anthropic": "anthropic:work"
    }
    opened.store.close()


def test_failed_selection_record_leaves_session_unpinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    named_account_credentials(home, "codex", "work").save(tokens())
    AccountStore(home).set_default(account)
    manager = SessionManager(home)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)
    try:
        resolver = SessionAccountContext.load(home, manager, opened.metadata)
        record = manager.record_account_selection

        def fail_once(*args: object, **kwargs: object) -> None:
            monkeypatch.setattr(manager, "record_account_selection", record)
            raise OSError("disk full")

        monkeypatch.setattr(manager, "record_account_selection", fail_once)
        with pytest.raises(OSError, match="disk full"):
            resolver.resolve("codex")

        assert resolver.resolve("codex") == account
        assert manager.read_metadata(opened.metadata.session_id).selected_accounts == {
            "codex": "codex:work"
        }
    finally:
        opened.store.close()


def test_resumed_session_without_selection_pins_default_at_resolve(tmp_path: Path) -> None:
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="gpt-5.6-luna", cwd=tmp_path)
    opened.store.close()
    account = AccountId("codex", "personal")
    named_account_credentials(home, "codex", "personal").save(tokens())
    AccountStore(home).set_default(account)

    resumed = manager.open(opened.metadata.session_id)
    resolver = SessionAccountContext.load(home, manager, resumed.metadata)

    assert resolver.resolve("codex") == account
    assert manager.read_metadata(resumed.metadata.session_id).selected_accounts == {
        "codex": "codex:personal"
    }
    resumed.store.close()


def test_session_with_missing_pinned_account_names_the_login_command(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="gpt-5.6-luna", cwd=tmp_path)
    manager.record_account_selection(
        opened.metadata, AccountId("codex", "deleted"), boundary=0
    )

    resolver = SessionAccountContext.load(home, manager, opened.metadata)

    # Resume fails before the session opens, so the advice must be a shell command.
    with pytest.raises(AccountError, match=r"codex:deleted.*`zeta accounts login codex deleted`"):
        resolver.backend_kwargs("codex")
    opened.store.close()


@pytest.mark.asyncio
async def test_forced_resume_away_from_stale_pin_opens_and_saves_the_switch(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save, tokens()
    )
    manager = SessionManager(home)
    # A claude session whose anthropic account was removed, resumed with codex.
    opened = await asyncio.to_thread(
        manager.create, provider="claude", model="claude-sonnet-4-6", cwd=tmp_path
    )
    try:
        await asyncio.to_thread(
            manager.record_account_selection,
            opened.metadata,
            AccountId("anthropic", "deleted"),
            boundary=0,
        )
        resolver = await asyncio.to_thread(
            SessionAccountContext.load, home, manager, opened.metadata
        )
        kwargs = await asyncio.to_thread(resolver.backend_kwargs, "codex")
        assert kwargs["account"] == account
        loop = SimpleNamespace(backend=None)
        loop.current_backend_state = lambda: loop.backend
        loop.prepare_backend_state = lambda backend: backend
        loop.apply_backend_state = lambda backend: setattr(loop, "backend", backend)

        # The first successful turn of a forced resume saves the forced provider.
        saved = await resolver.switch_model(
            loop,
            prepare=lambda metadata: manager._apply_session_settings(
                metadata,
                model="gpt-5.6-luna",
                approval_mode=metadata.approval_mode or "ask",
                budget=metadata.compaction_budget,
                provider="codex",
                model_fallback=metadata.model_fallback,
            ),
            build_backend=lambda _metadata: None,
        )

        assert (saved.provider, saved.model) == ("codex", "gpt-5.6-luna")
        # The stale pin stays and fails loudly only when anthropic is used.
        assert saved.selected_accounts["anthropic"] == "anthropic:deleted"
        with pytest.raises(AccountError, match="zeta accounts login anthropic deleted"):
            await asyncio.to_thread(resolver.resolve, "claude")
    finally:
        await asyncio.to_thread(opened.store.close)


@pytest.mark.asyncio
async def test_switch_changes_only_current_session_not_other_sessions_or_live_children(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "first").save, tokens()
    )
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "second").save, tokens()
    )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    current = await asyncio.to_thread(
        manager.create, provider="codex", model="gpt-5.6-luna", cwd=tmp_path
    )
    other = await asyncio.to_thread(
        manager.create, provider="codex", model="gpt-5.6-luna", cwd=tmp_path
    )
    current_resolver = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, current.metadata
    )
    other_resolver = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, other.metadata
    )
    # Composition resolves the active provider right after load, which pins it.
    await asyncio.to_thread(current_resolver.resolve, "codex")
    await asyncio.to_thread(other_resolver.resolve, "codex")
    child_accounts = current_resolver.snapshot()
    loop = SimpleNamespace(backend=None)
    loop.current_backend_state = lambda: loop.backend
    loop.prepare_backend_state = lambda backend: backend
    loop.apply_backend_state = lambda backend: setattr(loop, "backend", backend)

    await current_resolver.switch_active(
        loop,
        second,
        boundary=7,
        provider="codex",
        build_backend=lambda _account: None,
    )

    assert await asyncio.to_thread(current_resolver.resolve, "codex") == second
    assert await asyncio.to_thread(other_resolver.resolve, "codex") == first
    assert child_accounts["codex"] == first
    await current_resolver.switch_active(
        loop,
        first,
        boundary=7,
        provider="codex",
        build_backend=lambda _account: None,
    )
    current_metadata = manager.read_metadata(current.metadata.session_id)
    assert current_metadata.account_switch_sequences == {"codex": 2}
    assert current_metadata.native_context_boundaries == {"codex": 8}
    assert manager.read_metadata(other.metadata.session_id).selected_accounts == {
        "codex": "codex:first"
    }
    current.store.close()
    other.store.close()


def test_child_inherits_parent_pinned_account(tmp_path: Path) -> None:
    home = tmp_path / "home"
    account = AccountId("anthropic", "work")
    named_account_credentials(home, "anthropic", "work").save(tokens())
    manager = SessionManager(home)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)
    manager.record_account_selection(opened.metadata, account, boundary=0)
    resolver = SessionAccountContext.load(home, manager, opened.metadata)
    loop = SimpleNamespace(
        backend=None,
        context_assembler=SimpleNamespace(token_budget=200_000),
        account_context=resolver,
    )

    child, error = resolve_child_backend(loop, "claude-sonnet-4-6")

    assert error is None
    assert child.token_store.account == account
    opened.store.close()


def test_every_backend_path_uses_session_resolver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    anthropic = AccountId("anthropic", "work")
    codex = AccountId("codex", "personal")
    named_account_credentials(home, "anthropic", "work").save(tokens())
    named_account_credentials(home, "codex", "personal").save(tokens())
    manager = SessionManager(home)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)
    manager.record_account_selection(opened.metadata, anthropic, boundary=0)
    resolver = SessionAccountContext.load(home, manager, opened.metadata)
    selected = resolver.snapshot()

    primary, _ = build_backend("claude", None, home=home, account=selected["anthropic"])
    captured: list[tuple[AccountId | None, Path | None]] = []

    async def capture(_query, _signal, *, account=None, home=None, web_clients=None):
        captured.append((account, home))
        return websearch_codex.CodexSearchResult("answer", [])

    monkeypatch.setattr(websearch.codex, "search", capture)
    registry = SimpleNamespace(account_context=resolver, web_clients=object())
    asyncio.run(
        websearch._websearch(
            registry,
            {"query": "query"},
            SimpleNamespace(aborted=False),
        )
    )
    loop = SimpleNamespace(
        backend=primary,
        context_assembler=SimpleNamespace(token_budget=200_000),
        account_context=resolver,
    )
    child, error = resolve_child_backend(loop, "gpt-5.6-luna")

    assert primary.token_store.account == anthropic
    assert error is None
    assert child.token_store.account == codex
    assert captured == [(codex, home)]
    assert manager.read_metadata(opened.metadata.session_id).selected_accounts == {
        "anthropic": "anthropic:work",
        "codex": "codex:personal",
    }
    opened.store.close()


def test_account_switch_filters_stale_native_artifacts(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                ThinkingContent("summary", "encrypted"),
                RedactedThinkingContent("redacted"),
                TextContent("answer"),
            ],
            metadata={"account_provider": "codex", "account_switch_sequence": 0},
        )
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("next")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    loop.account_context = SimpleNamespace(
        active_provider="codex",
        switch_sequence=1,
        account_state_unknown=False,
    )

    async def run() -> None:
        async for _ in loop.run_turn("continue", origin=MessageOrigin.USER):
            pass

    asyncio.run(run())

    stale = next(
        message
        for message in backend.calls[0][0]
        if message.role == MessageRole.ASSISTANT
    )
    assert stale.content == [ThinkingContent("summary"), TextContent("answer")]
    store.close()


@pytest.mark.asyncio
async def test_grandchild_inherits_child_snapshot_not_global_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent import runner as agent_runner
    from zeta.core.abort import AbortGenerationRegistry
    from zeta.protocol.types import ToolCall
    from zeta.skills.agent_catalog import discover_packaged_agents

    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "first").save, tokens()
    )
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "second").save, tokens()
    )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="gpt-5.6-luna", cwd=tmp_path
    )
    resolver = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    parent = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=discover_packaged_agents(),
    )
    parent.account_context = resolver
    parent.tool_registry.account_context = resolver

    async def consume_child(child_loop: AgentLoop, _prompt: str, **_kwargs: object):
        await asyncio.to_thread(AccountStore(home).set_default, second)
        grandchild, error = await asyncio.to_thread(
            resolve_child_backend, child_loop, "gpt-5.6-luna"
        )
        assert error is None
        assert grandchild.token_store.account == first
        return {"content": [{"type": "text", "text": "done"}], "isError": False}

    monkeypatch.setattr(agent_runner, "consume_child", consume_child)
    call = ToolCall(
        "child",
        "agent",
        {"prompt": "work", "description": "child", "background": False},
    )
    try:
        result = await parent._run_agent_tool(
            call, call.arguments, AbortGenerationRegistry().new_generation(), None
        )
        assert result["isError"] is False, result
    finally:
        await parent.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_live_child_websearch_ignores_later_parent_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent import runner as agent_runner
    from zeta.core.abort import AbortGenerationRegistry
    from zeta.protocol.types import ToolCall
    from zeta.skills.agent_catalog import discover_packaged_agents

    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "first").save, tokens()
    )
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "second").save, tokens()
    )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "default").save, tokens()
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="claude", model="claude-sonnet-4-6", cwd=tmp_path
    )
    resolver = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    parent = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=discover_packaged_agents(),
    )
    parent.account_context = resolver
    parent.tool_registry.account_context = resolver
    captured: list[AccountId | None] = []

    async def capture(_query, _signal, *, account=None, home=None, web_clients=None):
        captured.append(account)
        return websearch_codex.CodexSearchResult("answer", [])

    async def consume_child(child_loop: AgentLoop, _prompt: str, **_kwargs: object):
        await resolver.switch_active(
            parent,
            second,
            boundary=0,
            provider="claude",
            build_backend=lambda _account: None,
        )
        await websearch._websearch(
            child_loop.tool_registry,
            {"query": "query"},
            SimpleNamespace(aborted=False),
        )
        return {"content": [{"type": "text", "text": "done"}], "isError": False}

    monkeypatch.setattr(websearch.codex, "search", capture)
    monkeypatch.setattr(agent_runner, "consume_child", consume_child)
    call = ToolCall(
        "child",
        "agent",
        {"prompt": "work", "description": "child", "background": False},
    )
    try:
        result = await parent._run_agent_tool(
            call, call.arguments, AbortGenerationRegistry().new_generation(), None
        )
        assert result["isError"] is False
        assert captured == [first]
    finally:
        await parent.close()
        opened.store.close()


def test_model_catalog_uses_session_pinned_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_account = AccountId("anthropic", "session")
    default_account = AccountId("anthropic", "global")
    named_account_credentials(tmp_path, "anthropic", "session").save(tokens())
    named_account_credentials(tmp_path, "anthropic", "global").save(
        OAuthTokens("wrong", "wrong-refresh", 9_999_999_999.0)
    )
    AccountStore(tmp_path).set_default(default_account)
    requests: list[httpx.Request] = []

    def request(url: str, **kwargs: object):
        requests.append(httpx.Request("GET", url, headers=kwargs["headers"]))
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"data": [{"id": "claude-sonnet-4-6"}]},
        )

    monkeypatch.setattr(tui_models.httpx, "get", request)
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)
    manager.record_account_selection(opened.metadata, session_account, boundary=0)
    context = SessionAccountContext.load(tmp_path, manager, opened.metadata)
    assert tui_models.load_model_catalog(
        "claude", account_context=context
    ) == frozenset({"claude-sonnet-4-6"})
    opened.store.close()
    assert requests[0].headers["authorization"] == f"Bearer {_SENTINEL}"


def test_api_key_mode_skips_named_accounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.accounts.session import SessionAccountContext

    monkeypatch.setenv("ZETA_ALLOW_API_KEY", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-api-key")
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6", cwd=tmp_path)
    context = SessionAccountContext.load(tmp_path, manager, opened.metadata)

    assert context.auth_mode == "api-key"
    assert context.backend_kwargs("claude") == {"home": tmp_path}
    assert opened.metadata.selected_accounts == {}
    assert context.switching_unavailable == (
        "this session uses an API key; account switching is unavailable"
    )

    from zeta.tui.app import TUIApp

    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="claude", model="claude-sonnet-4-6")
    rendered: list[object] = []
    app._presenter.print_unit = rendered.append
    app._handle_slash_output(asyncio.run(app._slash_commands.dispatch_async(app, "/accounts")))
    assert rendered[0].plain == (
        "system · this session uses an API key; account switching is unavailable"
    )
    opened.store.close()


def _registered_account(home: Path, account: AccountId) -> None:
    store = AccountStore(home)
    with store._home() as home_fd:
        store._register_account(home_fd, account)


def _run_killed_logout(home: Path, account: AccountId, point: str) -> None:
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=crash_logout, args=(str(home), account, point))
    process.start()
    join_spawned(process, what=f"logout killed at {point}")
    assert process.exitcode == -signal.SIGKILL
    process.close()


def test_logout_crash_before_registry_commit_preserves_account(tmp_path: Path) -> None:
    account = AccountId("codex", "work")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    credential.save(tokens())
    _registered_account(tmp_path, account)

    _run_killed_logout(tmp_path, account, "before-commit")

    restarted = AccountStore(tmp_path)
    assert restarted.contains(account)
    assert credential.path.exists()
    assert credential.read() == tokens()


def test_logout_crash_after_registry_commit_is_swept(tmp_path: Path) -> None:
    account = AccountId("codex", "work")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    credential.save(tokens())
    _registered_account(tmp_path, account)

    _run_killed_logout(tmp_path, account, "after-commit")
    restarted = AccountStore(tmp_path)
    restarted.migrate()

    assert restarted.list() == []
    assert not credential.path.parent.exists()
    assert not (tmp_path / "account-locks" / account.provider / account.name).exists()


def test_logout_crash_partway_through_cleanup_is_swept(tmp_path: Path) -> None:
    account = AccountId("codex", "work")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    credential.save(tokens())
    (credential.path.parent / "usage.json").write_text("usage")
    _registered_account(tmp_path, account)

    _run_killed_logout(tmp_path, account, "partway-cleanup")
    restarted = AccountStore(tmp_path)
    restarted.migrate()

    assert restarted.list() == []
    assert not credential.path.parent.exists()
    assert not (tmp_path / "account-locks" / account.provider / account.name).exists()


def _write_empty_registry(home: Path) -> None:
    (home / "accounts.json").write_text(
        json.dumps({"version": 1, "accounts": {}, "defaults": {}, "labels": {}})
        + "\n"
    )


def test_migrate_sweeps_round_three_logout_tombstone(tmp_path: Path) -> None:
    initialize_storage_home(tmp_path)
    _write_empty_registry(tmp_path)
    path = tmp_path / "accounts" / "codex" / ".logout-deadbeef" / "oauth.json"
    path.parent.mkdir(parents=True)
    os.chmod(path.parent, 0o700)
    path.write_text("secret")

    AccountStore(tmp_path).migrate()

    assert not path.parent.exists()


_MISSING_REGISTRY_REFUSAL = (
    "accounts.json is missing but other account directories exist; "
    "restore accounts.json before adding an account"
)
def _broken_registry_refusal(home: Path) -> str:
    return (
        f"accounts.json is unreadable: {home / 'accounts.json'}; kept it and every account directory; "
        "move it aside to a backup, then run login again or restore it from a backup, "
        "then restart zeta"
    )
_REGISTRY_REFUSALS = {
    "missing": _MISSING_REGISTRY_REFUSAL,
    "broken": "accounts.json is unreadable",
}


def _unload_registry(home: Path, state: str) -> None:
    if state == "missing":
        (home / "accounts.json").unlink()
    else:
        (home / "accounts.json").write_bytes(b"{")


@pytest.mark.parametrize("registry_state", ["missing", "broken"])
@pytest.mark.parametrize("step", ["before_browser", "at_publish"])
def test_refused_login_leaves_the_home_byte_for_byte_unchanged(
    tmp_path: Path, step: str, registry_state: str
) -> None:
    existing = AccountId("codex", "work")
    refused = AccountId("anthropic", "default")
    build_account_home(tmp_path, (existing,), available=(existing,))
    registry = (tmp_path / "accounts.json").read_bytes()
    _unload_registry(tmp_path, registry_state)
    store = AccountStore(tmp_path)
    # Create every lock file the login opens first, so the snapshot holds them
    # and any later file, directory, or lock content change is a failure.
    store.migrate()
    with store.provider_login_lock(refused.provider):
        pass
    with store.credential_guard(refused):
        pass
    files_before, directories_before = home_snapshot(tmp_path)
    flows: list[str] = []

    async def browser_login(provider, _pkce) -> None:
        flows.append(provider.name)
        await asyncio.to_thread(provider.credential_store.save, tokens())

    with pytest.raises(AccountError) as refusal:
        if step == "before_browser":
            login_named_account(
                tmp_path, refused.provider, refused.name, login=browser_login
            )
        else:
            named_account_credentials(tmp_path, refused.provider, refused.name).save(
                tokens()
            )

    files_after, directories_after = home_snapshot(tmp_path)
    assert files_after == files_before
    assert directories_after == directories_before
    assert flows == []
    expected = (
        _REGISTRY_REFUSALS[registry_state]
        if registry_state == "missing"
        else _broken_registry_refusal(tmp_path)
    )
    assert str(refusal.value) == expected
    (tmp_path / "accounts.json").write_bytes(registry)
    store.migrate()
    store.resolve_account(refused.provider)
    assert not store.contains(refused)
    assert store.contains(existing)


@pytest.mark.asyncio
@pytest.mark.parametrize("registry_state", ["missing", "broken"])
async def test_tui_accounts_login_renders_the_registry_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_state: str
) -> None:
    home = tmp_path / "home"
    existing = AccountId("codex", "work")
    await asyncio.to_thread(
        build_account_home, home, (existing,), available=(existing,)
    )
    flows: list[str] = []

    def build_url(state: str, challenge: str, redirect: str) -> str:
        flows.append(redirect)
        raise OSError("browser flow started")

    monkeypatch.setattr(
        provider_login_module, "build_anthropic_authorization_url", build_url
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    # The session account resolves first; the registry breaks while it runs.
    await asyncio.to_thread(_unload_registry, home, registry_state)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    running = asyncio.get_running_loop()
    login_rendered = asyncio.Event()

    class Output(StringIO):
        def write(self, text: str) -> int:
            written = super().write(text)
            if "login failed" in self.getvalue():
                running.call_soon_threadsafe(login_rendered.set)
            return written

    output = Output()
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=output, force_terminal=False, width=240),
    )

    try:
        app._submissions.wake()
        app._submissions.submit("/accounts login anthropic new", steer=False)
        await asyncio.wait_for(login_rendered.wait(), 10)

        rendered = " ".join(Text.from_ansi(output.getvalue()).plain.split())
        expected = (
            _REGISTRY_REFUSALS[registry_state]
            if registry_state == "missing"
            else _broken_registry_refusal(home)
        )
        assert f"login failed: {expected}" in rendered
        assert flows == []
        assert not (home / "accounts" / "anthropic").exists()
    finally:
        await app._submissions.close()
        await app.close()
        opened.store.close()


def test_login_failure_names_the_storage_error() -> None:
    from zeta.accounts.login import login_failure_message
    from zeta.storage_format import StorageFormatError

    message = login_failure_message(StorageFormatError("stored JSON is invalid: accounts.json"))

    assert message == "login failed: stored JSON is invalid: accounts.json"


def test_cli_login_with_unreadable_registry_is_refused_before_the_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    existing = AccountId("codex", "work")
    build_account_home(home, (existing,), available=(existing,))
    _unload_registry(home, "broken")
    accounts_before = home_snapshot(home / "accounts")
    flows: list[str] = []

    async def browser_login(provider, _pkce) -> None:
        flows.append(provider.name)

    monkeypatch.setattr(cli_main, "run_login", browser_login)
    monkeypatch.setenv("ZETA_HOME", str(home))

    assert cli_main.main(["login", "codex", "--account", "new"]) == 1

    assert flows == []
    assert capsys.readouterr().err == f"login failed: {_broken_registry_refusal(home)}\n"
    assert home_snapshot(home / "accounts") == accounts_before
    assert (home / "accounts.json").read_bytes() == b"{"


def test_migrate_preserves_pending_login_and_completes_it(tmp_path: Path) -> None:
    account = AccountId("codex", "pending")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    credential.save(tokens())
    pending = credential.path.with_name("publish-pending.json")
    pending.write_text(
        json.dumps(
            {
                "provider": account.provider,
                "name": account.name,
                "sha256": hashlib.sha256(credential.path.read_bytes()).hexdigest(),
            }
        )
        + "\n"
    )

    AccountStore(tmp_path).migrate()
    assert pending.exists()
    assert AccountStore(tmp_path).resolve_account(account.provider, account) == account
    assert AccountStore(tmp_path).contains(account)


def test_migrate_never_sweeps_registered_account_during_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = AccountId("codex", "work")
    credential = named_account_credentials(tmp_path, account.provider, account.name)
    credential.save(tokens())
    _registered_account(tmp_path, account)
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    holder = context.Process(
        target=hold_account_credential_lock,
        args=(str(tmp_path), account, ready, release),
    )
    holder.start()
    migration_done = threading.Event()
    migration_waiting = threading.Event()
    real_registry_guard = AccountStore._registry_guard

    @contextmanager
    def observed_registry_guard(store, home_fd):  # type: ignore[no-untyped-def]
        migration_waiting.set()
        with real_registry_guard(store, home_fd):
            yield

    # test-contract: seam observe migration waiting behind live account ownership.
    monkeypatch.setattr(AccountStore, "_registry_guard", observed_registry_guard)

    def migrate() -> None:
        AccountStore(tmp_path).migrate()
        migration_done.set()

    thread = threading.Thread(target=migrate)
    try:
        wait_ready(ready, what="account credential lock holder")
        thread.start()
        assert migration_waiting.wait(timeout=10)
        assert not migration_done.is_set()
        release.set()
        assert migration_done.wait(timeout=10)
        assert credential.path.exists()
        assert AccountStore(tmp_path).contains(account)
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(timeout=10)
        holder.join(timeout=10)
        if holder.is_alive():
            holder.kill()
            holder.join(timeout=10)
        holder.close()


def test_cli_logout_removes_credentials_registry_default_and_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    named_account_credentials(home, "codex", "work").save(tokens())
    store = AccountStore(home)
    store.set_default(account)
    with store.lifecycle_guard(account):
        pass
    monkeypatch.setattr(cli_main, "env_home", lambda: home)

    assert cli_main.main(["accounts", "logout", "codex:work"]) == 0

    assert capsys.readouterr().out == "logged out codex:work; cleared codex default\n"
    assert store.list() == []
    assert store.default("codex") is None
    assert not store.credential_path(account).parent.exists()
    assert not (home / "account-locks" / "codex" / "work").exists()


def test_cli_logout_refuses_account_pinned_by_live_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    named_account_credentials(home, "codex", "work").save(tokens())
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    manager.record_account_selection(opened.metadata, account, boundary=0)
    opened.store.activate_runtime_lease()
    monkeypatch.setattr(cli_main, "env_home", lambda: home)
    try:
        assert cli_main.main(["accounts", "logout", "codex:work"]) == 1
        assert "live session" in capsys.readouterr().err
        assert AccountStore(home).contains(account)
        assert named_account_credentials(home, "codex", "work").read() == tokens()
    finally:
        opened.store.close()


def test_logout_refuses_account_pinned_by_live_child(tmp_path: Path) -> None:
    home = tmp_path / "home"
    pinned = AccountId("codex", "pinned")
    current = AccountId("codex", "current")
    for account in (pinned, current):
        named_account_credentials(home, account.provider, account.name).save(tokens())
    store = AccountStore(home)
    store.set_default(current)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    manager.record_account_selection(opened.metadata, current, boundary=0)
    child = ConversationStore(opened.store.session_dir / "agents", session_id="1")
    child.activate_runtime_lease()
    child.start_agent_lifecycle(
        model="offline", handle=f"{opened.metadata.session_id}:1",
        started_at="2026-01-01T00:00:00Z",
        depth=1,
        agent_type="worker",
        description="pinned child",
        selected_accounts={"codex": str(pinned)},
    )
    try:
        with pytest.raises(AccountError, match="live session"):
            store.logout(pinned, sessions_root=home / "sessions")
        assert store.contains(pinned)
    finally:
        child.close()
        opened.store.close()


def test_logout_cannot_race_live_child_pin_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    named_account_credentials(home, account.provider, account.name).save(tokens())
    store = AccountStore(home)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    child = ConversationStore(opened.store.session_dir / "agents", session_id="1")
    child.activate_runtime_lease()
    scan_finished = threading.Event()
    publish_finished = threading.Event()
    original_scan = account_store._live_session_pins

    def gated_scan(sessions_root: Path, selected: AccountId) -> bool:
        result = original_scan(sessions_root, selected)
        scan_finished.set()
        publish_finished.wait(timeout=1)
        return result

    monkeypatch.setattr(account_store, "_live_session_pins", gated_scan)
    publish_error: list[BaseException] = []

    def publish_pin() -> None:
        scan_finished.wait(timeout=5)
        try:
            with store.pin_guard({"codex": account}):
                child.start_agent_lifecycle(
                    model="offline", handle=f"{opened.metadata.session_id}:1",
                    started_at="2026-01-01T00:00:00Z",
                    depth=1,
                    agent_type="worker",
                    description="racing child",
                    selected_accounts={"codex": str(account)},
                )
        except BaseException as exc:  # noqa: BLE001 - asserted below
            publish_error.append(exc)
        finally:
            publish_finished.set()

    publisher = threading.Thread(target=publish_pin)
    publisher.start()
    try:
        try:
            store.logout(account, sessions_root=home / "sessions")
        except AccountError:
            pass
        publisher.join(timeout=5)
        assert not publisher.is_alive()
        live_pin = child.agent_lifecycle()
        account_exists = store.contains(account)
        has_live_pin = bool(
            live_pin
            and live_pin.get("selected_accounts", {}).get("codex") == str(account)
        )
        assert account_exists or not has_live_pin
        if not account_exists:
            assert publish_error
    finally:
        child.close()
        opened.store.close()


def test_logout_refusal_does_not_delete_valid_credentials(tmp_path: Path) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    credential = named_account_credentials(home, account.provider, account.name)
    credential.save(tokens())
    unexpected = credential.path.parent / "unexpected.txt"
    unexpected.write_text("keep the account unchanged")
    store = AccountStore(home)

    with pytest.raises(AccountError, match="unexpected file"):
        store.logout(account, sessions_root=home / "sessions")

    assert credential.path.exists()
    assert unexpected.exists()
    assert store.contains(account)


def test_logout_refusal_preserves_account_when_credential_directory_has_unsafe_mode(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    credential = named_account_credentials(home, account.provider, account.name)
    credential.save(tokens())
    os.chmod(credential.path.parent, 0o755)
    store = AccountStore(home)

    with pytest.raises(AccountError, match="unsafe permissions"):
        store.logout(account, sessions_root=home / "sessions")

    assert credential.path.exists()
    assert store.contains(account)


def test_logout_refusal_preserves_account_when_lock_directory_is_unsafe(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    credential = named_account_credentials(home, account.provider, account.name)
    credential.save(tokens())
    unsafe = home / "account-locks" / account.provider / account.name / "unexpected"
    unsafe.parent.mkdir(parents=True, exist_ok=True)
    unsafe.write_text("keep the account unchanged")
    store = AccountStore(home)

    with pytest.raises(AccountError, match="unexpected file"):
        store.logout(account, sessions_root=home / "sessions")

    assert credential.path.exists()
    assert unsafe.exists()
    assert store.contains(account)


def test_logout_commits_before_credential_cleanup(tmp_path: Path) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    credential = named_account_credentials(home, account.provider, account.name)
    credential.save(tokens())
    store = AccountStore(home)

    store.logout(account, sessions_root=home / "sessions")

    assert not store.contains(account)
    assert not credential.path.exists()


def test_cli_logout_unknown_account_is_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)

    assert cli_main.main(["accounts", "logout", "codex:missing"]) == 1
    assert capsys.readouterr().err == "account codex:missing does not exist\n"


def test_label_is_display_only_and_id_stays_stable(tmp_path: Path) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    named_account_credentials(home, "codex", "work").save(tokens())
    store = AccountStore(home)
    store.set_default(account)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    manager.record_account_selection(opened.metadata, account, boundary=0)
    opened.store.close()
    credential = store.credential_path(account)
    credential_inode = credential.stat().st_ino

    with store.lifecycle_guard(account):
        assert store.rename(account, "henry") == "renamed codex:work to codex:henry"

    assert store.list() == [account]
    assert store.default("codex") == account
    assert store.resolve_reference("codex", "henry") == account
    assert store.resolve_reference("codex", "work") == account
    assert [(item.label, item.account) for item in store.list_display()] == [
        ("henry", account)
    ]
    assert credential.stat().st_ino == credential_inode
    assert manager.read_metadata(opened.metadata.session_id).selected_accounts == {
        "codex": "codex:work"
    }
    assert named_account_credentials(home, "codex", "work").read() == tokens()
    assert not (home / ".account-rename.json").exists()


def _read_registry_with_548_rules(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text())
    if (
        not isinstance(value, dict)
        or value.get("version") != 1
        or not isinstance(value.get("accounts"), dict)
        or not isinstance(value.get("defaults"), dict)
    ):
        raise ValueError
    accounts = dict(value["accounts"])
    defaults = dict(value["defaults"])
    for key, metadata in accounts.items():
        account = AccountId(*key.split(":", 1))
        if key != str(account) or metadata != {
            "provider": account.provider,
            "name": account.name,
        }:
            raise ValueError
    for provider, key in defaults.items():
        if (
            provider not in {"anthropic", "codex"}
            or key not in accounts
            or not key.startswith(f"{provider}:")
        ):
            raise ValueError
    return {"version": 1, "accounts": accounts, "defaults": defaults}


def test_registry_written_by_head_is_readable_by_548_reader(tmp_path: Path) -> None:
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, "codex", "work").save(tokens())
    store = AccountStore(tmp_path)
    store.rename(account, "main")

    value = _read_registry_with_548_rules(store.registry)
    accounts = value["accounts"]
    defaults = value["defaults"]
    assert [AccountId(*key.split(":", 1)) for key in accounts] == [account]
    assert AccountId(*defaults["codex"].split(":", 1)) == account
    resolved = AccountId("codex", "work") if "codex:work" in accounts else None
    assert resolved == account


def test_login_publish_rejects_label_claimed_during_oauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = AccountId("codex", "work")
    named_account_credentials(tmp_path, "codex", "work").save(tokens())
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    oauth_started = threading.Event()
    publish = threading.Event()
    failures: list[BaseException] = []

    async def login(provider, _pkce_values) -> None:
        oauth_started.set()
        await asyncio.to_thread(publish.wait)
        provider.credential_store.save(tokens())

    monkeypatch.setattr(cli_main, "run_login", login)

    def run_login() -> None:
        try:
            cli_main._run_login("codex", "new")
        except AccountError as exc:
            failures.append(exc)

    thread = threading.Thread(target=run_login)
    thread.start()
    assert oauth_started.wait(1)
    AccountStore(tmp_path).rename(work, "new")
    publish.set()
    thread.join(2)

    assert not thread.is_alive()
    assert len(failures) == 1
    assert isinstance(failures[0], AccountError)
    store = AccountStore(tmp_path)
    assert store.resolve_reference("codex", "new") == work
    assert store.list() == [work]
    assert not store.credential_path(AccountId("codex", "new")).exists()


def test_label_unique_across_ids_and_labels(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    work = AccountId("codex", "work")
    personal = AccountId("codex", "personal")
    named_account_credentials(tmp_path, "codex", "work").save(tokens())
    named_account_credentials(tmp_path, "codex", "personal").save(tokens())

    with pytest.raises(AccountError, match="already exists"):
        store.rename(work, "personal")
    store.rename(personal, "home")
    with pytest.raises(AccountError, match="already exists"):
        store.rename(work, "home")
    with pytest.raises(ValueError, match="invalid account label"):
        store.rename(work, "Not Valid")


def test_cli_resolves_label_or_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = AccountId("codex", "work")
    named_account_credentials(tmp_path, "codex", "work").save(tokens())
    store = AccountStore(tmp_path)
    store.rename(account, "henry")
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)

    assert cli_main.main(["accounts", "default", "codex:henry"]) == 0
    assert store.default("codex") == account
    assert cli_main.main(["accounts", "default", "codex:work"]) == 0
    assert store.default("codex") == account


def test_save_keeps_email_when_replacement_has_no_email(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "codex", "work")
    credential.save(
        OAuthTokens("old-access", "old-refresh", 9_999_999_999.0, email="old@example.com")
    )

    credential.save(OAuthTokens("new-access", "new-refresh", 9_999_999_999.0))

    assert credential.read() == OAuthTokens(
        "new-access",
        "new-refresh",
        9_999_999_999.0,
        email="old@example.com",
    )


@pytest.mark.parametrize("label", ["work", "default"])
@pytest.mark.parametrize("identity", [{}, {"email": "new@example.com", "workspace": "Work"}], ids=("merge", "complete"))
def test_save_replaces_a_corrupt_credential(tmp_path: Path, identity: dict[str, str], label: str) -> None:
    credential = named_account_credentials(tmp_path, "codex", label)
    credential.save(OAuthTokens("old-access", "old-refresh", 9_999_999_999.0, email="old@example.com"))
    store = AccountStore(tmp_path)
    path = store.credential_path(AccountId("codex", label))
    path.write_text("{not json")
    replacement = OAuthTokens("new-access", "new-refresh", 9_999_999_999.0, **identity)

    store.migrate()  # login and TUI startup migrate first
    credential.save(replacement)

    assert credential.read() == replacement
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_save_replaces_email_when_replacement_has_one(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "codex", "work")
    credential.save(
        OAuthTokens("old-access", "old-refresh", 9_999_999_999.0, email="old@example.com")
    )

    credential.save(
        OAuthTokens("new-access", "new-refresh", 9_999_999_999.0, email="new@example.com")
    )

    assert credential.read() == OAuthTokens(
        "new-access",
        "new-refresh",
        9_999_999_999.0,
        email="new@example.com",
    )


def test_refresh_keeps_workspace_when_response_has_only_email(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "anthropic")
    credential.save(
        OAuthTokens("old-access", "old-refresh", 1.0, workspace="Existing workspace")
    )

    async def refresh(_refresh_token: str, _client: httpx.AsyncClient) -> OAuthTokens:
        return OAuthTokens(
            "new-access", "new-refresh", 9_999_999_999.0, email="new@example.com"
        )

    credential.refresh = refresh  # type: ignore[method-assign]

    async def run() -> None:
        async with httpx.AsyncClient() as client:
            await credential.refresh_token(client)

    asyncio.run(run())
    assert credential.read() == OAuthTokens(
        "new-access",
        "new-refresh",
        9_999_999_999.0,
        email="new@example.com",
        workspace="Existing workspace",
    )


def test_refresh_keeps_email_when_response_has_only_workspace(tmp_path: Path) -> None:
    credential = named_account_credentials(tmp_path, "anthropic")
    credential.save(
        OAuthTokens("old-access", "old-refresh", 1.0, email="old@example.com")
    )

    async def refresh(_refresh_token: str, _client: httpx.AsyncClient) -> OAuthTokens:
        return OAuthTokens(
            "new-access", "new-refresh", 9_999_999_999.0, workspace="New workspace"
        )

    credential.refresh = refresh  # type: ignore[method-assign]

    async def run() -> None:
        async with httpx.AsyncClient() as client:
            await credential.refresh_token(client)

    asyncio.run(run())
    assert credential.read() == OAuthTokens(
        "new-access",
        "new-refresh",
        9_999_999_999.0,
        email="old@example.com",
        workspace="New workspace",
    )


def test_list_display_enriches_list_catalog_without_reparsing_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    named_account_credentials(tmp_path, "codex", "work").save(tokens())
    named_account_credentials(tmp_path, "anthropic", "team").save(tokens())
    store = AccountStore(tmp_path)
    store.rename(AccountId("codex", "work"), "personal")
    catalog = store.list_catalog()
    calls = 0

    def checked_list_catalog(self: AccountStore):
        nonlocal calls
        assert self is store
        calls += 1
        return catalog

    monkeypatch.setattr(AccountStore, "list_catalog", checked_list_catalog)
    monkeypatch.setattr(
        store,
        "_read_registry",
        lambda _home_fd: pytest.fail("list_display reparsed the registry"),
    )

    displayed = store.list_display()

    assert calls == 1
    assert [(item.account, item.label) for item in displayed] == [
        (item.account, item.label) for item in catalog
    ]


def test_missing_credentials_are_derived_availability_not_migration_failure(
    tmp_path: Path,
) -> None:
    current = AccountId("codex", "current")
    missing = AccountId("codex", "missing")
    other = AccountId("anthropic", "other")
    store = build_account_home(
        tmp_path,
        (current, missing, other),
        available=(current,),
        defaults=(current,),
    )

    assert store.migrate() == ()
    assert {item.account: item.available for item in store.list_display()} == {
        current: True,
        missing: False,
        other: False,
    }
    assert store.resolve_account("codex") == current
    with pytest.raises(
        AccountError,
        match=(
            "account codex:missing is unavailable: credentials missing; "
            "run 'zeta accounts login codex missing --replace'"
        ),
    ):
        store.require_available(store.resolve_account("codex", missing))


def test_codex_email_from_access_token_profile_claim(tmp_path: Path) -> None:
    access_token = _jwt_token(
        {"https://api.openai.com/profile": {"email": "henry@example.com"}}
    )
    credential = named_account_credentials(tmp_path, "codex")
    credential.save(OAuthTokens(access_token, "refresh", 9_999_999_999))

    listed = AccountStore(tmp_path).list_display()

    assert [(str(item.account), item.detail) for item in listed] == [
        ("codex:default", "henry@example.com")
    ]


def test_list_shows_email_metadata_when_present_offline(tmp_path: Path) -> None:
    parsed = OAuthTokens.from_mapping(
        {
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_at": 9_999_999_999,
            "account": {"email_address": "claude@example.com"},
            "organization": {"name": "Acme"},
        },
        error_type=RuntimeError,
    )
    assert parsed.email == "claude@example.com"
    assert parsed.workspace == "Acme"
    identity = OAuthTokens.from_mapping(
        {
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_at": 9_999_999_999,
            "id_token": _jwt_token({"email": "codex@example.com"}),
        },
        error_type=RuntimeError,
    )
    assert identity.email == "codex@example.com"
    codex = OAuthTokens("access", "refresh", 9_999_999_999, email="henry@example.com")
    anthropic = OAuthTokens("access", "refresh", 9_999_999_999, workspace="Acme")
    named_account_credentials(tmp_path, "codex", "work").save(codex)
    named_account_credentials(tmp_path, "anthropic", "team").save(anthropic)

    listed = AccountStore(tmp_path).list_display()

    assert [(str(item.account), item.detail) for item in listed] == [
        ("anthropic:team", "Acme"),
        ("codex:work", "henry@example.com"),
    ]


def test_login_prompts_for_label_and_rejects_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_main, "env_home", lambda: tmp_path)
    monkeypatch.setattr(cli_main.sys.stdin, "isatty", lambda: True)
    labels = iter(["work", "work"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(labels))
    called: list[str] = []

    async def login(provider, _pkce_values) -> None:
        called.append(provider.credential_store.account.name)
        await asyncio.to_thread(provider.credential_store.save, tokens())

    monkeypatch.setattr(cli_main, "run_login", login)
    assert cli_main.main(["login", "codex"]) == 0
    assert cli_main.main(["accounts", "login", "codex"]) == 1
    assert called == ["work"]
    assert "already exists" in capsys.readouterr().err


def test_stored_google_entries_are_skipped_on_load(tmp_path: Path) -> None:
    work = AccountId("codex", "work")
    named_account_credentials(tmp_path, "codex", "work").save(tokens())
    value = json.loads((tmp_path / "accounts.json").read_text())
    value["accounts"]["google:old"] = {**value["accounts"]["codex:work"], "provider": "google", "name": "old"}
    value["defaults"]["google"] = "google:old"
    value["labels"]["google:old"] = "legacy"
    (tmp_path / "accounts.json").write_text(json.dumps(value))
    google_credential = tmp_path / "accounts" / "google" / "old" / "oauth.json"
    google_credential.parent.mkdir(parents=True)
    google_credential.write_text('{"provider_state": {"version": 1}}')

    store = AccountStore(tmp_path)
    store.migrate()

    assert store.list() == [work]
    assert store.default("codex") == work
    with pytest.raises(ValueError):
        AccountId("google", "old")
    assert google_credential.read_text() == '{"provider_state": {"version": 1}}'
