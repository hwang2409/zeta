"""A root notification turn on a held account ends at once; its notification waits for release."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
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
from tests.test_subscription_limit_hold import (
    RATE_RETRY_AFTER,
    RESETS_AT,
    _rate_limited,
    _usage_limit_reached,
)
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
        self.limit_response = _usage_limit_reached
        # responses served first, in order, whatever the account
        self.script: list[Callable[[httpx.Request], httpx.Response]] = []
        # waits that return at once (a short retry backoff); later waits hold
        self.pass_waits = 0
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
        if self.script:
            return self.script.pop(0)(request)
        if self.limited and request.headers["authorization"] == f"Bearer {_codex_token('first')}":
            return self.limit_response(request)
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
            if self.pass_waits:
                self.pass_waits -= 1
                return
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
    return isinstance(data, dict) and data.get("limit") in {"subscription", "rate"}


async def first_end_or_hold(client: ReplayClient, session_id: str) -> tuple[str, list[dict[str, Any]]]:
    """Read frames until the wake turn's ``error`` or a limit hold ``retry``, whichever is first."""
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

    return await await_or_fail(read(), timeout=10, what="wake turn end or limit hold"), seen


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


def switch_on_mock_transport(held: HeldAccounts, monkeypatch: pytest.MonkeyPatch) -> None:
    original = ServerRuntime._build_backend

    def build(runtime, provider, model, home, **kwargs):
        account = kwargs.get("account")
        if kwargs.get("use_backend_factory", True) or account is None:
            return original(runtime, provider, model, home, **kwargs)
        backend = held.backend(account.name)
        return backend, model or backend.model

    # test-contract: seam account_switch builds a real backend; the test needs the mock transport
    monkeypatch.setattr(ServerRuntime, "_build_backend", build)


RATE_MESSAGE = re.compile(r"codex:first is rate-limited; retry after (\w{3} \d\d )?\d\d:\d\d")


async def rate_gated_wake(client: ReplayClient, session_id: str) -> list[dict[str, Any]]:
    """The wake turn ends with the refused 429 before any hold; return its frames through ``agent_end``."""
    first, seen = await first_end_or_hold(client, session_id)
    assert first == "error", f"a rate-limited wake must end, not hold: {seen}"
    error = seen[-1]["error"]
    assert error["code"] == "http_error", error
    assert RATE_MESSAGE.fullmatch(error["message"]), error
    assert "account_limit" not in [params["event"] for params in seen], seen
    await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="wake agent_end")
    return seen


def notify(server, session_id: str, child: str) -> Any:
    runtime = next(
        record.runtime for record in server.controllers.records()
        if record.runtime.opened is not None and record.runtime.session_id == session_id
    )
    store = runtime.opened.store
    seed_completion(
        store, child, child_session_path=f"/tmp/{child}", description=child, status="completed", text="done"
    )
    runtime.loop.notify_background_persisted()
    return store


def _codex_tool_call(request: httpx.Request) -> httpx.Response:
    call = {"type": "function_call", "id": "function-test", "status": "completed", "call_id": "call-test",
            "name": "read", "arguments": json.dumps({"path": "missing.txt"})}
    events = [
        {"type": "response.created", "response": {"id": "response-tool"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**call, "arguments": ""}},
        {"type": "response.function_call_arguments.done", "output_index": 0, "arguments": call["arguments"]},
        {"type": "response.output_item.done", "output_index": 0, "item": call},
        {"type": "response.completed", "response": {"id": "response-tool", "status": "completed",
                                                    "usage": {"input_tokens": 3, "output_tokens": 2}}},
    ]
    text = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text, request=request)


def _server_error(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": {"type": "server_error", "message": "boom"}}, request=request)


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
    switch_on_mock_transport(held, monkeypatch)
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


@pytest.mark.asyncio
async def test_rate_limited_wake_ends_and_send_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    held.limit_response = _rate_limited
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        seen = await rate_gated_wake(client, session_id)
        assert not any(_hold_frame(params) for params in seen)
        assert len(held.requests) == 1
        aborted = await client.request(3, "abort", {"scope": "foreground"})
        assert aborted["result"]["aborted"] is False, aborted
        sent = await client.request(4, "send", {"text": "hello"})
        assert sent.get("result", {}).get("accepted") is True, sent
        await held.request_number(2)
        hold = await await_or_fail(client.event("retry", {"data.limit": "rate"}), timeout=10, what="user hold")
        assert hold["data"]["kind"] == "provider_rate_limit_hold", hold
        assert pending(store) == 1
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_rate_limited_wake_releases_once_after_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    held.limit_response = _rate_limited
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        await rate_gated_wake(client, session_id)
        await settle()
        assert len(held.requests) == 1, "the release timer must not fire before the Retry-After"
        held.limited = False
        held.offset = timedelta(seconds=RATE_RETRY_AFTER + 60)
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="release turn")
        assert len(held.requests) == 2
        assert pending(store) == 0
        assert delivered(store) == 1
        await settle()
        assert len(held.requests) == 2
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_account_switch_releases_rate_limited_wake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    held.limit_response = _rate_limited
    switch_on_mock_transport(held, monkeypatch)
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        await rate_gated_wake(client, session_id)
        switched = await client.request(3, "account_switch", {"session_id": session_id, "account": "codex:second"})
        assert "result" in switched, switched
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="switch wake")
        assert held.tokens()[1:] == [f"Bearer {_codex_token('second')}"]
        assert pending(store) == 0
        assert delivered(store) == 1
        back = await client.request(4, "account_switch", {"session_id": session_id, "account": "codex:first"})
        assert "result" in back, back
        notify(server, session_id, "child-2")
        await settle()
        assert len(held.requests) == 2, "switching back before the Retry-After must keep the gate"
        assert pending(store) == 1
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_rate_limited_wake_after_server_error_reports_the_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    held.limit_response = _rate_limited
    held.script = [_server_error]
    held.pass_waits = 1
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        await rate_gated_wake(client, session_id)
        assert len(held.requests) == 2
        assert pending(store) == 1
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_rate_limit_after_wake_acknowledged_holds_in_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    held.limit_response = _rate_limited
    held.script = [_codex_tool_call]
    try:
        session_id, _store = await new_session_with_notification(server, client, 2)
        await await_or_fail(client.event("approval_request", {"session_id": session_id}), timeout=10, what="tool approval")
        assert "result" in await client.request(3, "approve", {"request_id": "call-test"})
        first, seen = await first_end_or_hold(client, session_id)
        assert first == "hold", f"a wake that already answered must hold, not end: {seen}"
        assert seen[-1]["data"]["limit"] == "rate", seen[-1]
        assert len(held.requests) == 2
    finally:
        await stop(held, server, client)


@pytest.mark.asyncio
async def test_account_switch_to_persisted_held_account_keeps_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, server, client = await start(tmp_path, monkeypatch)
    switch_on_mock_transport(held, monkeypatch)
    second = AccountId("codex", "second")
    now = datetime.now(UTC)
    snapshot = SubscriptionLimit(second, datetime.fromtimestamp(RESETS_AT, UTC), 10_080).usage_state(now).snapshot
    assert snapshot is not None
    await asyncio.to_thread(record_usage_snapshot, AccountStore(tmp_path), second, snapshot, now)
    try:
        session_id, store = await new_session_with_notification(server, client, 2)
        await gated_wake(client, session_id)
        switched = await client.request(3, "account_switch", {"session_id": session_id, "account": "codex:second"})
        assert "result" in switched, switched
        await settle()
        assert len(held.requests) == 1, "a switch to a persisted held account must keep the gate"
        held.reset()
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="release turn")
        assert held.tokens()[1:] == [f"Bearer {_codex_token('second')}"]
        assert pending(store) == 0
        assert delivered(store) == 1
    finally:
        await stop(held, server, client)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_failed_serve_notification_restarts_with_original_occurrence(tmp_path, monkeypatch):
    from zeta.mesh_status.runtime import StatusOwner

    held, server, client = await start(tmp_path, monkeypatch, extra=("mesh_status_v1",))
    try:
        with monkeypatch.context() as setup:
            # test-contract: seam simulate provisioned signing for the first attempt only.
            setup.setattr(StatusOwner, "signing_configured", property(lambda _: True))
            session_id, store = await new_session_with_notification(server, client, 2)
            await gated_wake(client, session_id)
        [owner] = store.delivery_fold.wake_notifications.values()
        assert owner["origin_turn_id"] == store.last_turn_end().data["turn_id"]
        assert owner["retry_state"] == "waiting"
        await await_or_fail(client.close(), timeout=10, what="close client")
        await await_or_fail(server.close(), timeout=10, what="close serve")

        held.reset()
        server = replay_server(tmp_path, "unix", held.factory)
        await await_or_fail(server.start(), timeout=10, what="restart serve")
        client = await connect_replay(server, "unix")
        assert "result" in await negotiate(client, replay=False, extra=("mesh_status_v1",))
        assert "result" in await client.request(2, "resume", {"session_id": session_id})
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), what="retry after reopen")
        store = server.controllers.attached().runtime.opened.store
        assert pending(store) == 0
        settlements = [store.entry(ref).data for ref in store.resident_refs() if ref.type == "wake_occurrence"]
        assert [row for row in settlements if row["op"] == "settle"] == [{
            "op": "settle", "turn_id": owner["origin_turn_id"], "kind": "notification",
            "id": owner["notification_id"], "outcome": "completed",
        }]
        assert len(held.requests) == 2
    finally:
        await stop(held, server, client)
