"""OpenAI endpoint accounts in the account-limit model (ZETA-597).

Rows, each through its public seam:
- 429/503 with a long Retry-After holds the endpoint's account, per account: a root
  notification turn ends at once and a user send still runs (serve).
- 402 insufficient credits is the no-reset subscription limit with fixed detail and
  ``action: "accounts"`` (serve and TUI).
- an OpenAI child never moves account or switches provider (child failover).
- the recovery probe owner is per account (recovery probe).
"""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from rich.text import Text

from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail, owned_app
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from tests.test_server_held_notification import first_end_or_hold
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.login import import_openai_key
from zeta.accounts.static import StaticCredentials
from zeta.accounts.usage import read_usage
from zeta.agent.presets import AgentPreset
from zeta.agent.provider_failover import ChildFailover, SwitchOutcome
from zeta.cli.main import build_parser
from zeta.models.catalog import OpenAIModelMetadata
from zeta.providers.openai_compat import OpenAICompatBackend
from zeta.providers.recovery_probe import probe_owner
from zeta.server import ZetaServer
from zeta.tui import app as tui_app
from zeta.tui.bootstrap import build_backend, create_app

MODEL = "openai:fixture/vendor/model"
BASE = "https://fixture.invalid/v1"
WORK = AccountId("openai", "work")
OTHER = AccountId("openai", "other")
SETTINGS = f'''
[openai.endpoints.fixture]
base_url = "{BASE}"
auth = "key"
account = "work"

[openai.endpoints.second]
base_url = "https://second.invalid/v1"
auth = "key"
account = "other"
'''
KEYS = {"work": "fixture-work-secret", "other": "fixture-other-secret"}
BODY = "sensitive provider body"
RATE_MESSAGE = re.compile(r"openai:work is rate-limited; retry after (\w{3} \d\d )?\d\d:\d\d")


class Endpoint:
    """Both fixture endpoints on one mock transport; chat requests answer ``status`` while ``limited``."""

    def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.headers = headers or {}
        self.limited = True
        self.chats: list[httpx.Request] = []
        self.arrived: dict[int, asyncio.Event] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "vendor/model"}]})
        self.chats.append(request)
        self.arrived.setdefault(len(self.chats), asyncio.Event()).set()
        if self.limited:
            return httpx.Response(self.status, headers=self.headers, json={"error": {"message": f"{BODY}: {KEYS['work']}"}})
        done = b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        usage = b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=done + usage)

    async def chat_number(self, count: int) -> None:
        await await_or_fail(self.arrived.setdefault(count, asyncio.Event()).wait(), timeout=10, what=f"chat request {count}")


def _home(root: Path, monkeypatch: pytest.MonkeyPatch, endpoint: Endpoint) -> Path:
    home = root / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(SETTINGS)
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    for name, key in KEYS.items():
        import_openai_key(home, name, key)
    transport = httpx.MockTransport(endpoint.handle)
    real_sync, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    return home


@asynccontextmanager
async def _serve(home: Path):
    server = ZetaServer(home=home, cwd=home, provider="openai", socket_path=short_socket_path(home))
    await await_or_fail(server.start(), timeout=10, what="start serve")
    client = None
    try:
        client = await connect_replay(server, "unix")
        assert "result" in await negotiate(client, replay=False, extra=("abort_scope",))
        created = await client.request(2, "new_session", {"model": MODEL, "provider": "openai"})
        assert "result" in created, created
        session_id = created["result"]["session"]["session_id"]
        runtime = next(
            record.runtime for record in server.controllers.records()
            if record.runtime.opened is not None and record.runtime.session_id == session_id
        )
        yield client, session_id, runtime
    finally:
        if client is not None:
            await await_or_fail(client.close(), timeout=10, what="close client")
        await await_or_fail(server.close(), timeout=10, what="close serve")


async def _turn_frames(client, session_id: str) -> dict[str, dict]:
    """The turn's events by name, through its ``agent_end`` (or a rate-limit hold)."""
    frames: dict[str, dict] = {}

    async def read() -> None:
        while (params := (await client.read()).get("params") or {}).get("event") != "agent_end":
            if params.get("session_id") in (None, session_id) and "event" in params:
                frames.setdefault(params["event"], params)
                if params["event"] == "retry" and (params.get("data") or {}).get("kind") == "provider_rate_limit_hold":
                    return

    await await_or_fail(read(), timeout=10, what="turn agent_end")
    return frames


def _credits_detail() -> str:
    # read after the behavior assertions, so the unchanged base reaches them
    from zeta.accounts.exhaustion import OPENAI_CREDITS_DETAIL

    return OPENAI_CREDITS_DETAIL


def _notify(runtime, child: str = "child") -> None:
    store = runtime.opened.store
    seed_completion(store, child, child_session_path=f"/tmp/{child}", description=child, status="completed", text="done")
    runtime.loop.notify_background_persisted()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_long_retry_after_holds_the_account_and_a_notification_turn_never_blocks_a_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    endpoint = Endpoint(status, {"retry-after": "600"})
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch, endpoint)
    async with _serve(home) as (client, session_id, runtime):
        _notify(runtime)
        first, seen = await first_end_or_hold(client, session_id)
        # the root wake ends instead of holding in place (ZETA-534), naming the held account
        assert first == "error", f"a rate-limited wake on an OpenAI account must end, not hold: {seen}"
        assert RATE_MESSAGE.fullmatch(seen[-1]["error"]["message"]), seen[-1]
        assert "account_limit" not in [params["event"] for params in seen]
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="wake agent_end")
        accounts = runtime.loop.account_context
        # the hold is on the endpoint's account, keyed by its pin, not on the provider
        assert accounts.held_until(datetime.now(UTC)) is not None
        assert accounts.rate_limit_account(StaticCredentials(accounts.store, WORK)) == WORK
        assert accounts.rate_limit_account(StaticCredentials(accounts.store, OTHER)) is None
        assert len(runtime.opened.store.agent_notifications()) == 1, "the notification waits for the release"
        sent = await client.request(3, "send", {"text": "hello"})
        assert sent.get("result", {}).get("accepted") is True, sent
        await endpoint.chat_number(2)
        hold = await await_or_fail(client.event("retry", {"data.limit": "rate"}), timeout=10, what="user hold")
        assert hold["data"]["kind"] == "provider_rate_limit_hold", hold
        aborted = await client.request(4, "abort", {"scope": "foreground"})
        assert aborted.get("result", {}).get("aborted") is True, aborted
        await await_or_fail(client.event("turn_aborted", {"session_id": session_id}), timeout=10, what="aborted send turn_aborted")
        # once the endpoint serves again, a succeeding send clears the hold and runs the pending notification
        endpoint.limited = False
        sent = await client.request(5, "send", {"text": "try again"})
        assert sent.get("result", {}).get("accepted") is True, sent
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="succeeding send agent_end")
        assert accounts.held_until(datetime.now(UTC)) is None, "a succeeding request on the account must clear its hold"
        _notify(runtime, "child-2")
        await await_or_fail(client.event("agent_end", {"session_id": session_id}), timeout=10, what="released notification agent_end")
        assert runtime.opened.store.agent_notifications() == []
        assert len(endpoint.chats) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"retry-after": "600"}], ids=["no-retry-after", "with-retry-after"])
async def test_402_is_a_no_reset_limit_with_fixed_detail_and_no_suggestion_on_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str],
) -> None:
    endpoint = Endpoint(402, headers)
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch, endpoint)
    async with _serve(home) as (client, session_id, runtime):
        sent = await client.request(3, "send", {"text": "hello"})
        assert "result" in sent, sent
        frames = await _turn_frames(client, session_id)
        assert "retry" not in frames, f"a keyed 402 must not rate-hold: {frames['retry']}"
        assert "account_limit" in frames, f"a 402 is the existing limit event: {sorted(frames)}"
        limit, error = frames["account_limit"], frames["error"]
        data = limit["data"]
        assert (data["account"], data["reset_known"]) == ("openai:work", False)
        # another openai account exists (another endpoint): still no move suggestion
        assert (data["action"], data["alternative"]) == ("accounts", None)
        assert data["detail"] == _credits_detail()
        assert error["error"]["code"] == "subscription_limit"
        assert error["error"]["message"].startswith("openai:work reached its subscription limit; ")
        held = runtime.loop.account_context.held_until(datetime.now(UTC))
        assert held is not None
        wire = json.dumps((limit, error))
        assert KEYS["work"] not in wire and BODY not in wire
    # the persisted evidence is the existing usage snapshot shape, read by the existing reader
    snapshot = read_usage(AccountStore(home), WORK).snapshot
    assert snapshot is not None and snapshot.source == "provider_error"
    assert len(endpoint.chats) == 1


@pytest.mark.asyncio
async def test_402_renders_the_limit_in_the_tui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = Endpoint(402)
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch, endpoint)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam the suite scripts the TUI backend; this test needs the real OpenAI one
    monkeypatch.setattr(tui_app, "build_backend", build_backend)
    args = build_parser().parse_args(["--provider", "openai", "--model", MODEL, "--no-auto-memory"])
    app = await asyncio.to_thread(create_app, args)
    async with owned_app(app):
        app._active_session = app._make_session()
        await app._handle_prompt_value("hello")
        assert app._active_task is not None
        await await_or_fail(app._active_task, what="OpenAI TUI turn")
        visible = " ".join(Text.from_ansi(line).plain.strip() for line in app._transcript.lines(400))
    assert "account limit · openai:work · no reset time from the provider · " in visible, visible
    assert f"account limit · openai:work · no reset time from the provider · {_credits_detail()} · opening /accounts" in visible
    assert KEYS["work"] not in visible and BODY not in visible


def _preset(model_class: str) -> AgentPreset:
    return AgentPreset(
        name="worker", tool_names=None, preamble="", selection_guidance="worker",
        model_class=model_class, source="home", accepts_follow_ups=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("alternatives", [0, 1])
async def test_held_openai_child_never_moves_or_switches_provider(
    monkeypatch: pytest.MonkeyPatch, alternatives: int,
) -> None:
    commits: list[str] = []

    async def commit(self, target, from_model, from_account, *, move):
        commits.append(target)
        return SwitchOutcome({"state": "moved" if move else "switched", "to_model": target}, "")

    # test-contract: seam S1-S5 need a live tree; the rule under test is whether they start
    monkeypatch.setattr(ChildFailover, "_commit", commit)
    parent = SimpleNamespace(tool_registry=SimpleNamespace(
        agent_catalog=SimpleNamespace(find=lambda name: _preset("frontier")),
        model_classes={"frontier": (MODEL, "claude-opus-5-5")},
    ))
    child = SimpleNamespace(backend=SimpleNamespace(model=MODEL, provider="openai"), account_context=None)
    store = SimpleNamespace(agent_lifecycle=lambda: {"model": MODEL})
    failover = ChildFailover(parent, child, preset_name="worker", run_id="child", child_store=store)
    status = {"account": "openai:work", "held": True, "usable_alternatives": alternatives, "cached_used_percent": None}
    outcome = await failover.attempt(
        {"provider": "openai", "account": "openai:work", "limit": "subscription"}, status,
    )
    assert outcome.record["state"] == "not_switched", outcome.record
    assert outcome.record["reason"] == "pinned"
    assert (outcome.record["to_model"], outcome.record["to_account"]) == (None, None)
    assert commits == []


@pytest.mark.asyncio
async def test_probe_owner_is_per_openai_account(tmp_path: Path) -> None:
    store = AccountStore(tmp_path)
    owners = []
    for account in (WORK, OTHER, WORK):
        backend = OpenAICompatBackend(
            model=MODEL, base_url=BASE, capabilities=OpenAIModelMetadata(),
            credential=StaticCredentials(store, account),
        )
        try:
            owners.append(probe_owner(backend))
        finally:
            await backend.aclose()
    assert owners[0] != owners[1], "two accounts on one endpoint must not share a probe owner"
    assert owners[0] == owners[2]
