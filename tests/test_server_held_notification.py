"""A root notification turn on a held account ends at once; its notification waits for release."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.support.branch_reads import branch_messages
from tests.support.credentials import named_account_credentials
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    ReplayClient,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.test_accounts import _codex_hello_sse
from tests.test_accounts_exhaustion import _codex_token
from tests.test_subscription_limit_hold import RESETS_AT, _usage_limit_reached
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.exhaustion import SubscriptionLimit
from zeta.accounts.usage import record_usage_snapshot
from zeta.oauth import OAuthTokens
from zeta.providers.codex import CodexBackend
from zeta.server.runtime import ServerRuntime

PARK = ("multi_controller", "session_park", "resume_attach")
PROBE_SECONDS = 0.02
SETTLE_SECONDS = 5 * PROBE_SECONDS


class HeldAccounts:
    """Two codex accounts on one mock transport; ``first`` answers the usage limit while ``limited``."""

    def __init__(self, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.home = home
        self.limited = True
        self.requests: list[httpx.Request] = []
        self.arrived: dict[int, asyncio.Event] = {}
        self.entered = asyncio.Event()
        self.offset = timedelta()
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
        # test-contract: seam the release timer reads this wall clock; a test cannot wait days for a reset
        monkeypatch.setattr("zeta.agent.notifications._now", self.now, raising=False)
        # test-contract: seam a real probe period is minutes; the test checks the release in milliseconds
        monkeypatch.setattr(
            "zeta.agent.notifications.RATE_LIMIT_PROBE_SECONDS", PROBE_SECONDS, raising=False
        )

    def save_accounts(self) -> None:
        for name in ("first", "second"):
            named_account_credentials(self.home, "codex", name).save(
                OAuthTokens(_codex_token(name), "refresh", 4_000_000_000)
            )
        AccountStore(self.home).set_default(AccountId("codex", "first"))

    def now(self) -> datetime:
        return datetime.now(UTC) + self.offset

    def reset(self) -> None:
        self.limited = False
        self.offset = datetime.fromtimestamp(RESETS_AT, UTC) + timedelta(days=1) - datetime.now(UTC)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.arrived.setdefault(len(self.requests), asyncio.Event()).set()
        if self.limited and request.headers["authorization"] == f"Bearer {_codex_token('first')}":
            return _usage_limit_reached(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=_codex_hello_sse(), request=request
        )

    async def request_number(self, count: int) -> None:
        await await_or_fail(
            self.arrived.setdefault(count, asyncio.Event()).wait(), timeout=10, what=f"provider request {count}"
        )

    def tokens(self) -> list[str]:
        return [request.headers["authorization"] for request in self.requests]

    def backend(self, name: str) -> CodexBackend:
        backend = CodexBackend(
            client=self.client,
            token_store=named_account_credentials(self.home, "codex", name),
            base_url="https://test.invalid/codex/responses",
        )

        async def hold_forever(delay: float) -> None:
            # test-contract: seam a held turn waits here; the test only needs to see that it did
            del delay
            self.entered.set()
            # test-contract: seam a held turn waits here until the server closes it
            await asyncio.Event().wait()

        backend._completion_wait = hold_forever
        return backend

    def factory(self, provider: str, model: str | None, home: object) -> tuple[CodexBackend, str]:
        del provider, home
        backend = self.backend("first")
        return backend, model or backend.model


def _hold_frame(params: dict[str, Any]) -> bool:
    if params.get("event") != "retry":
        return False
    data = params.get("data", params)
    return isinstance(data, dict) and data.get("limit") == "subscription"


async def first_end_or_hold(client: ReplayClient, session_id: str) -> tuple[str, list[dict[str, Any]]]:
    """Read frames until the wake turn's ``error`` or a subscription hold ``retry``, whichever is first."""
    seen: list[dict[str, Any]] = []

    async def read() -> str:
        while True:
            params = (await client.read()).get("params") or {}
            if params.get("session_id") not in (None, session_id):
                continue
            seen.append(params)
            if params.get("event") == "error":
                return "error"
            if _hold_frame(params):
                return "hold"

    return await await_or_fail(read(), timeout=10, what="wake turn end or subscription hold"), seen


async def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, extra: tuple[str, ...] = ()):
    held = HeldAccounts(tmp_path, monkeypatch)
    await asyncio.to_thread(held.save_accounts)
    server = replay_server(tmp_path, "unix", held.factory)
    await await_or_fail(server.start(), timeout=10, what="start serve")
    client = await connect_replay(server, "unix")
    assert "result" in await negotiate(client, replay=False, extra=("abort_scope", *extra))
    return held, server, client


async def new_session_with_notification(server, client: ReplayClient, request_id: int) -> tuple[str, Any]:
    created = await client.request(request_id, "new_session", {"provider": "codex"})
    session_id = created["result"]["session"]["session_id"]
    runtime = next(
        record.runtime for record in server.controllers.records()
        if record.runtime.opened is not None and record.runtime.session_id == session_id
    )
    store = runtime.opened.store
    seed_completion(
        store, "child", child_session_path="/tmp/child", description="child", status="completed", text="done"
    )
    runtime.loop.notify_background_persisted()
    return session_id, store


def delivered(store) -> int:
    return sum(message.metadata.get("zeta_event") == "agent_notifications" for message in branch_messages(store))


async def stop(held: HeldAccounts, server, *clients: ReplayClient) -> None:
    try:
        for client in clients:
            await await_or_fail(client.close(), timeout=10, what="close client")
        await await_or_fail(server.close(), timeout=10, what="close serve")
    finally:
        await held.client.aclose()


async def settle() -> None:
    # test-contract: latency five probe periods prove that nothing more happens
    await asyncio.sleep(SETTLE_SECONDS)


async def gated_wake(client: ReplayClient, session_id: str) -> list[dict[str, Any]]:
    """The wake turn ends with ``error`` before any hold; return its frames through ``agent_end``."""
    first, seen = await first_end_or_hold(client, session_id)
    assert first == "error", f"the wake turn must end, not hold: {seen}"
    assert seen[-1]["error"]["code"] == "subscription_limit", seen
    await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="wake agent_end")
    return seen


def pending(store) -> int:
    return len(store.agent_notifications())


@pytest.mark.asyncio
async def test_held_wake_ends_with_account_limit_and_abort_starts_no_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        seen = await gated_wake(client, session_id)
        events = [params["event"] for params in seen]
        assert "account_limit" in events and events.index("account_limit") < events.index("error"), events
        assert not any(_hold_frame(params) for params in seen)
        assert len(held.requests) == 1
        aborted = await client.request(3, "abort", {"scope": "foreground"})
        assert aborted["result"]["aborted"] is False, aborted
        await settle()
        assert len(held.requests) == 1, "a gated notification must not start another request"
        assert pending(store) == 1
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_send_while_wake_gated_runs_and_reports_account_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    try:
        session_id, _store = await new_session_with_notification(server, client, 2)
        await gated_wake(client, session_id)
        sent = await client.request(3, "send", {"text": "hello"})
        assert sent.get("result", {}).get("accepted") is True, sent
        hold = await await_or_fail(client.event("retry", {"data.limit": "subscription"}), timeout=10, what="user hold")
        assert hold["data"]["account"] == "codex:first"
        await await_or_fail(client.event("account_limit"), timeout=10, what="user account_limit")
        assert len(held.requests) == 2
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_reset_releases_pending_notification_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        await gated_wake(client, session_id)
        await settle()
        assert len(held.requests) == 1, "the release timer must not fire before the reset"
        held.reset()
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="release turn")
        assert len(held.requests) == 2
        assert pending(store) == 0
        assert delivered(store) == 1
        await settle()
        assert len(held.requests) == 2
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_account_switch_releases_pending_notification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    original = ServerRuntime._build_backend

    def build(runtime, provider, model, home, **kwargs):
        account = kwargs.get("account")
        if kwargs.get("use_backend_factory", True) or account is None:
            return original(runtime, provider, model, home, **kwargs)
        backend = held.backend(account.name)
        return backend, model or backend.model

    # test-contract: seam account_switch builds a real backend; the test needs the mock transport
    monkeypatch.setattr(ServerRuntime, "_build_backend", build)
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        await gated_wake(client, session_id)
        switched = await client.request(3, "account_switch", {"session_id": session_id, "account": "codex:second"})
        assert "result" in switched, switched
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="switch wake")
        assert held.tokens()[1:] == [f"Bearer {_codex_token('second')}"]
        assert pending(store) == 0
        assert delivered(store) == 1
        await settle()
        assert len(held.requests) == 2
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_restart_while_held_keeps_notification_pending_until_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    try:
        created = await client.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        seed_completion(
            server.controllers.attached().runtime.opened.store, "child",
            child_session_path="/tmp/child", description="child", status="completed", text="done",
        )
    finally:
        await await_or_fail(client.close(), timeout=10, what="close client")
        await await_or_fail(server.close(), timeout=10, what="close serve")
    assert held.requests == []
    first = AccountId("codex", "first")
    now = datetime.now(UTC)
    limit = SubscriptionLimit(first, datetime.fromtimestamp(RESETS_AT, UTC), 10_080)
    snapshot = limit.usage_state(now).snapshot
    assert snapshot is not None
    await asyncio.to_thread(record_usage_snapshot, AccountStore(tmp_path), first, snapshot, now)

    server = replay_server(tmp_path, "unix", held.factory)
    await await_or_fail(server.start(), timeout=10, what="restart serve")
    client = await connect_replay(server, "unix")
    try:
        assert "result" in await negotiate(client, replay=False)
        resumed = await client.request(2, "resume", {"session_id": session_id})
        assert "result" in resumed, resumed
        store = server.controllers.attached().runtime.opened.store
        await settle()
        assert len(held.requests) == 0, "a restart on a held account must not send the notification"
        held.reset()
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="release turn")
        assert len(held.requests) == 1
        assert pending(store) == 0
        assert delivered(store) == 1
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_parked_pair_stays_resident_until_gated_notification_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch, extra=PARK)
    try:
        parked, store = await new_session_with_notification(server, client, 2)
        await gated_wake(client, parked)
        assert "result" in await client.request(3, "new_session", {"provider": "codex"})
        status = await client.request(4, "status", {})
        rows = [(row["session_id"], row["state"]) for row in status["result"]["parked_sessions"]]
        assert rows == [(parked, "idle")], "a gated notification must keep its pair resident"
        held.reset()
        closed = await await_or_fail(
            client.event("parked_session_changed", {"session_id": parked, "data.state": "closed"}),
            timeout=10,
            what="parked pair closes after the release turn",
        )
        assert closed["data"]["last_turn_outcome"]["reason"] == "completed", closed
        assert len(held.requests) == 2
        assert pending(store) == 0
        assert delivered(store) == 1
    finally:
        await stop(held, server, client)
