"""Root sessions fail over through the account pool (ZETA-630 S4).

Rows, each through its real seam:
- a TUI root (``create_app``) and a serve root (``ZetaServer``) held at a subscription
  limit each move once to the other account, with one ``account_failover`` event;
- the account a user chose is tried first, and a spent preferred account never stops a move;
- a logged-out root moves without ending its turn.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from rich.text import Text

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.serve_contract import check_schema
from tests.support.sockets import short_socket_path
from tests.test_accounts import _codex_hello_sse
from tests.test_accounts_exhaustion import _codex_token
from tests.test_rate_limit_hold import _collect
from zeta.accounts import AccountStore
from zeta.accounts.pool import PoolFact
from zeta.accounts.registry import AccountId
from zeta.accounts.session import SessionAccountContext
from zeta.accounts.usage import UsageSnapshot, UsageWindow, record_usage_snapshot
from zeta.agent.provider_failover import deciding
from zeta.agent.provider_failover.engine import Switch
from zeta.agent.provider_failover.root import RootFailover
from zeta.cli.main import build_parser
from zeta.core.session import SessionManager
from zeta.oauth import OAuthTokens, ProviderLoginRequiredError
from zeta.protocol.types import MessageOrigin, StreamEventType, TextContent
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.tui import app as tui_app
from zeta.tui.bootstrap import build_backend, create_app

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

MODEL = "gpt-5.6-luna"
FIRST, SECOND, THIRD = (AccountId("codex", name) for name in ("first", "second", "third"))
RESETS_AT = int(time.time()) + 3 * 86400


def _seed_usage(home: Path, account: AccountId, percent: float) -> None:
    now = datetime.now(UTC)
    window = UsageWindow("primary", percent, 300, now + timedelta(hours=5))
    record_usage_snapshot(AccountStore(home), account, UsageSnapshot(now, "usage_endpoint", (window,)), now)


class Codex:
    """Codex responses for every account on one mock transport; ``first`` is spent."""

    def __init__(self) -> None:
        self.tokens: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith("/responses"):
            return httpx.Response(404, json={}, request=request)
        token = request.headers.get("authorization", "")
        self.tokens.append(token)
        if token == f"Bearer {_codex_token('first')}":
            return httpx.Response(429, json={"error": {
                "type": "usage_limit_reached", "message": "The usage limit has been reached",
                "resets_at": RESETS_AT, "limit_window_minutes": 10080,
            }}, request=request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=_codex_hello_sse(), request=request,
        )

    def accounts(self) -> list[str]:
        names = {f"Bearer {_codex_token(account.name)}": str(account) for account in (FIRST, SECOND, THIRD)}
        return [names.get(token, "?") for token in self.tokens]


def _home(root: Path, monkeypatch: pytest.MonkeyPatch, codex: Codex) -> Path:
    home = root / "home"
    home.mkdir(mode=0o700)
    advance(home, expected_epoch=0)
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    for account in (FIRST, SECOND):
        named_account_credentials(home, "codex", account.name).save(
            OAuthTokens(_codex_token(account.name), "refresh", 4_000_000_000)
        )
    AccountStore(home).set_default(FIRST)
    _seed_usage(home, SECOND, 25.0)
    transport = httpx.MockTransport(codex.handle)
    real_sync, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    return home


@pytest.mark.asyncio
async def test_tui_root_held_at_a_subscription_limit_moves_once_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex = Codex()
    await asyncio.to_thread(_home, tmp_path, monkeypatch, codex)
    monkeypatch.chdir(tmp_path)
    # test-contract: seam the suite scripts the TUI backend; this test needs the real Codex one
    monkeypatch.setattr(tui_app, "build_backend", build_backend)
    args = build_parser().parse_args(["--provider", "codex", "--model", MODEL, "--no-auto-memory"])
    app = await asyncio.to_thread(create_app, args)
    async with owned_app(app):
        app._active_session = app._make_session()
        await app._handle_prompt_value("hello")
        assert app._active_task is not None
        await await_or_fail(app._active_task, what="held TUI turn")
        visible = [Text.from_ansi(line).plain.strip() for line in app._transcript.lines(400)]
        context = app.loop.account_context
        pinned = context.snapshot()["codex"]
        meta = app.loop.store.session_dir / "meta.json"
        persisted = json.loads(await asyncio.to_thread(meta.read_text))
    switches = [line for line in visible if "switched" in line]
    assert switches == ["session switched codex:first -> codex:second (usage limit)"], visible
    assert codex.accounts() == ["codex:first", "codex:second"], "one refused request, then the move"
    assert pinned == SECOND and persisted["selected_accounts"]["codex"] == str(SECOND)
    assert any("hello" in line for line in visible), visible
    assert not any("opening /accounts" in line or "switch account" in line for line in visible), visible


@pytest.mark.asyncio
@pytest.mark.parametrize("failover", [False, True])
async def test_resume_model_override_persists_unless_a_root_failover_switched_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failover: bool,
) -> None:
    codex = Codex()
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch, codex)
    monkeypatch.chdir(tmp_path)
    # test-contract: seam the suite scripts the TUI backend; this test needs the real Codex one
    monkeypatch.setattr(tui_app, "build_backend", build_backend)
    stored = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="gpt-5.4-mini", cwd=tmp_path)
    stored.store.close()
    args = build_parser().parse_args(
        ["--resume", stored.metadata.session_id, "--model", MODEL, "--force-provider", "--no-auto-memory"],
    )
    app = await asyncio.to_thread(create_app, args)
    async with owned_app(app):
        loop = app.loop
        if failover:
            # the first turn's Deciding switched the class model before the turn completed
            await loop.root_failover._commit(loop.account_context, Switch(SECOND, "gpt-5.4"))
        await loop.on_completion_success()
        meta = loop.store.session_dir / "meta.json"
        persisted = json.loads(await asyncio.to_thread(meta.read_text))
    expected = "gpt-5.4" if failover else MODEL
    assert (persisted["model"], loop.backend.model) == (expected, expected), "the model the session runs is stored"


@pytest.mark.asyncio
async def test_resume_model_override_stands_down_after_a_cancel_inside_the_failover_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex = Codex()
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch, codex)
    monkeypatch.chdir(tmp_path)
    # test-contract: seam the suite scripts the TUI backend; this test needs the real Codex one
    monkeypatch.setattr(tui_app, "build_backend", build_backend)
    stored = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="gpt-5.4-mini", cwd=tmp_path)
    stored.store.close()
    args = build_parser().parse_args(
        ["--resume", stored.metadata.session_id, "--model", MODEL, "--force-provider", "--no-auto-memory"],
    )
    app = await asyncio.to_thread(create_app, args)
    async with owned_app(app):
        loop = app.loop
        context = loop.account_context
        entered, release = threading.Event(), threading.Event()
        real_worker = SessionAccountContext._locked_apply_worker

        def gated_worker(self: SessionAccountContext, *worker_args: object) -> object:
            entered.set()
            release.wait(hang_guard())
            return real_worker(self, *worker_args)

        # test-contract: seam hold the commit worker so the Esc lands inside the switch commit window
        monkeypatch.setattr(SessionAccountContext, "_locked_apply_worker", gated_worker)
        switch = asyncio.create_task(loop.root_failover._commit(context, Switch(SECOND, "gpt-5.4")))
        try:
            assert await await_or_fail(asyncio.to_thread(entered.wait, hang_guard()), what="commit worker"), "started"
            switch.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(switch, what="cancelled failover commit")
        # test-contract: seam the next turn runs the real worker again
        monkeypatch.setattr(SessionAccountContext, "_locked_apply_worker", real_worker)
        # the next turn rebuilds the unknown account state from the committed metadata
        await context.ensure_account_state(loop)
        await loop.on_completion_success()
        meta = loop.store.session_dir / "meta.json"
        persisted = json.loads(await asyncio.to_thread(meta.read_text))
    assert (persisted["model"], loop.backend.model) == ("gpt-5.4", "gpt-5.4"), "the committed failover model stands"


@pytest.mark.asyncio
async def test_serve_root_held_at_a_subscription_limit_moves_once_with_one_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex = Codex()
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch, codex)
    server = ZetaServer(home=home, cwd=home, provider="codex", socket_path=short_socket_path(home))
    await await_or_fail(server.start(), timeout=10, what="start serve")
    client = None
    events: list[tuple[str, dict]] = []
    try:
        client = await connect_replay(server, "unix")
        assert "result" in await negotiate(client, replay=False, extra=("account_failover_v1",))
        created = await client.request(2, "new_session", {"model": MODEL, "provider": "codex"})
        assert "result" in created, created
        session_id = created["result"]["session"]["session_id"]
        sent = await client.request(3, "send", {"text": "hello"})
        assert "result" in sent, sent

        async def read() -> None:
            while (params := (await client.read()).get("params") or {}).get("event") != "agent_end":
                if params.get("session_id") in (None, session_id) and "event" in params:
                    events.append((params["event"], params))

        await await_or_fail(read(), timeout=20, what="held serve turn")
        runtime = next(record.runtime for record in server.controllers.records() if record.runtime.opened is not None)
        pinned = runtime.loop.account_context.snapshot()["codex"]
    finally:
        if client is not None:
            await await_or_fail(client.close(), timeout=10, what="close client")
        await await_or_fail(server.close(), timeout=10, what="close serve")
    names = [name for name, _params in events]
    failovers = [params for name, params in events if name == "account_failover"]
    assert len(failovers) == 1, names
    (failover,) = failovers
    assert failover["data"] == {
        "cause": "usage_limit", "class": None, "from_account": "codex:first", "to_account": "codex:second",
        "from_model": MODEL, "to_model": MODEL,
    }
    check_schema(failover, "/events/account_failover/params")
    limit = next(params for name, params in events if name == "account_limit")
    assert not {"action", "alternative"} & set(limit["data"]), "the limit event suggests no manual switch"
    check_schema(limit, "/events/account_limit/params")
    assert names.index("account_limit") < names.index("account_failover")
    assert "error" not in names, names
    assert codex.accounts() == ["codex:first", "codex:second"]
    assert pinned == SECOND


def _three_accounts(home: Path) -> AccountStore:
    advance(home, expected_epoch=0)
    for account in (FIRST, SECOND, THIRD):
        named_account_credentials(home, "codex", account.name).save(
            OAuthTokens(_codex_token(account.name), "refresh", 4_000_000_000)
        )
    store = AccountStore(home)
    store.set_default(FIRST)
    _seed_usage(home, SECOND, 10.0)
    _seed_usage(home, THIRD, 40.0)
    return store


def test_preferred_account_is_tried_first_and_never_stops_a_move(tmp_path: Path) -> None:
    store = _three_accounts(tmp_path / "home")
    walk = (MODEL,)

    def decide(held: AccountId, preferred: AccountId | None):
        return deciding(store, "usage_limit", walk, held, "codex", MODEL, frozenset(), True, {}, preferred)

    assert decide(FIRST, None).account == SECOND, "without a preference: the most headroom"
    assert decide(FIRST, THIRD).account == THIRD, "the user's account first while it has room"
    # the preferred account is now the held one: the move goes on to the others
    assert decide(THIRD, THIRD).account == SECOND


@pytest.mark.asyncio
async def test_a_user_switch_is_a_preference_and_a_failover_switch_is_not(tmp_path: Path) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(_three_accounts, home)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager, loop.session_metadata, loop.account_context = manager, opened.metadata, context
    try:
        await context.switch_active(loop, THIRD, boundary=0, provider="codex", build_backend=lambda _account: None)
        assert context.preferred("codex") == THIRD
        await context.switch_active(
            loop, SECOND, boundary=0, provider="codex", build_backend=lambda _account: None, preference=False,
        )
        assert context.preferred("codex") == THIRD and context.snapshot()["codex"] == SECOND
    finally:
        await loop.close()
        opened.store.close()


class _LoggedOut(FakeBackend):
    """``codex:first`` refuses its login once; every account then answers."""

    def __init__(self, failures: list[BaseException]) -> None:
        super().__init__([ScriptedTurn([TextContent("moved on")])])
        self.provider, self.model = "codex", MODEL
        self.failures = failures

    def retire(self) -> None:
        pass

    @owned_completion
    async def complete(self, messages, tool_schemas):
        if self.failures:
            raise self.failures.pop(0)
        async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


@pytest.mark.asyncio
async def test_logged_out_root_moves_to_another_account_and_finishes_its_turn(tmp_path: Path) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(_three_accounts, home)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
    await asyncio.to_thread(context.resolve, "codex")
    refused = _LoggedOut([ProviderLoginRequiredError("codex login required")])
    built: list[AccountId | None] = []

    def build(provider, model, *, account=None, token_budget=None):
        built.append(account)
        return _LoggedOut([]), model

    loop = AgentLoop(refused, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager, loop.session_metadata, loop.account_context = manager, opened.metadata, context
    loop.root_failover = RootFailover(
        loop, build_backend=build, approval_default=lambda: "ask", model_class=None, model_classes={},
    )
    try:
        events = await await_or_fail(_collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="root turn")
    finally:
        await loop.close()
        opened.store.close()
    assert [event.type for event in events if event.type is StreamEventType.ERROR] == []
    (failover,) = [event.data for event in events if event.type is StreamEventType.ACCOUNT_FAILOVER]
    assert (failover["cause"], failover["from_account"], failover["to_account"]) == (
        "login_required", "codex:first", "codex:second",
    )
    assert "agent_instance_id" not in failover
    assert built == [SECOND] and context.snapshot()["codex"] == SECOND
    assert context.preferred("codex") is None, "a failover move is never a user preference"
    assert any(event.type is StreamEventType.MESSAGE_END for event in events)


@pytest.mark.asyncio
async def test_root_with_a_model_class_switches_model_when_no_account_of_its_model_has_room(tmp_path: Path) -> None:
    opus, claude = "claude-opus-5-5", AccountId("anthropic", "first")
    home = tmp_path / "home"
    await asyncio.to_thread(_three_accounts, home)
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "first").save, OAuthTokens("token-first", "refresh", 4_000_000_000),
    )
    await asyncio.to_thread(AccountStore(home).set_default, claude)
    for account, percent in ((SECOND, 100.0), (THIRD, 100.0), (claude, 20.0)):
        await asyncio.to_thread(_seed_usage, home, account, percent)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
    await asyncio.to_thread(context.resolve, "codex")
    built: list[tuple[str, str, AccountId | None]] = []

    def build(provider, model, *, account=None, token_budget=None):
        built.append((provider, model, account))
        target = _LoggedOut([])
        target.provider, target.model = "anthropic", model
        return target, model

    loop = AgentLoop(_LoggedOut([ProviderLoginRequiredError("codex login required")]), opened.store,
                     skill_catalog=SkillCatalog.empty())
    loop.manager, loop.session_metadata, loop.account_context = manager, opened.metadata, context
    loop.root_failover = RootFailover(
        loop, build_backend=build, approval_default=lambda: "ask", model_class="frontier",
        model_classes={"frontier": (MODEL, opus)},
    )
    try:
        events = await await_or_fail(_collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="root turn")
        metadata = context.metadata
    finally:
        await loop.close()
        opened.store.close()
    assert [event.type for event in events if event.type is StreamEventType.ERROR] == []
    (failover,) = [event.data for event in events if event.type is StreamEventType.ACCOUNT_FAILOVER]
    assert failover == {
        "cause": "login_required", "class": "frontier", "from_account": "codex:first",
        "to_account": "anthropic:first", "from_model": MODEL, "to_model": opus,
    }
    assert built == [("claude", opus, claude)]
    assert (metadata.provider, metadata.model, metadata.selected_accounts["anthropic"]) == ("claude", opus, str(claude))
    assert loop.backend.model == opus


@pytest.mark.asyncio
async def test_logged_out_root_with_no_account_left_waits_held_and_resumes_after_a_login(tmp_path: Path) -> None:
    home = tmp_path / "home"
    store = await asyncio.to_thread(_three_accounts, home)
    for account in (SECOND, THIRD):
        await asyncio.to_thread(_seed_usage, home, account, 100.0)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
    await asyncio.to_thread(context.resolve, "codex")
    refused = _LoggedOut([ProviderLoginRequiredError("codex login required")])
    built: list[AccountId | None] = []

    def build(provider, model, *, account=None, token_budget=None):
        built.append(account)
        return _LoggedOut([]), model

    loop = AgentLoop(refused, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager, loop.session_metadata, loop.account_context = manager, opened.metadata, context
    loop.root_failover = RootFailover(
        loop, build_backend=build, approval_default=lambda: "ask", model_class=None, model_classes={},
    )
    events = []
    waiting = asyncio.Event()

    async def run() -> None:
        async for event in loop.run_turn("hello", origin=MessageOrigin.USER):
            events.append(event)
            if event.type is StreamEventType.RETRY and event.data.get("kind") == "account_wait":
                waiting.set()

    turn = asyncio.ensure_future(run())
    try:
        await await_or_fail(waiting.wait(), what="the root waits for an account")
        assert not turn.done(), "no target: the user turn waits instead of ending"
        assert await asyncio.to_thread(store.pool.marks.wait_idle, 10)
        assert await asyncio.to_thread(context.store.pool.marks.wait_idle, 10)
        (item,) = await asyncio.to_thread(_attention_items, home)
        assert (item["kind"], item["status"], item["session_id"]) == ("deferred", "open", opened.store.session_id)
        # the operator logs codex:first in again: one usable-again fact wakes the waiting root
        assert await asyncio.to_thread(store.pool.commit, [PoolFact(str(FIRST), "login", None)])
        await await_or_fail(turn, what="root turn after the login")
    finally:
        turn.cancel()
        await await_or_fail(asyncio.gather(turn, return_exceptions=True), what="cancelled root turn")
        await loop.close()
        opened.store.close()
    waits = [event.data for event in events if event.type is StreamEventType.RETRY]
    assert [wait["text"] for wait in waits] == ["waiting for an account (login required); log in to resume"]
    assert [event.type for event in events if event.type is StreamEventType.ERROR] == []
    assert built == [], "the root resumes on its own account and backend: no move, no event"
    assert not [event for event in events if event.type is StreamEventType.ACCOUNT_FAILOVER]
    assert any(event.type is StreamEventType.MESSAGE_END for event in events)
    assert [row["status"] for row in _attention_items(home)] == ["resolved"], "the login resolves the one item"


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_pending", [False, True])
async def test_exhausted_root_files_the_spent_accounts_item_unless_a_model_fallback_owns_the_refusal(
    tmp_path: Path, fallback_pending: bool,
) -> None:
    home = tmp_path / "home"
    store = await asyncio.to_thread(_three_accounts, home)
    for account in (SECOND, THIRD):
        await asyncio.to_thread(_seed_usage, home, account, 100.0)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path)
    metadata = opened.metadata
    if fallback_pending:
        # serve's model picker: the user chose a model no account serves; the refusal reverts to gpt-5.4
        await asyncio.to_thread(
            manager.record_session_settings, metadata, model=MODEL, provider="codex", approval_mode="ask",
            budget=metadata.compaction_budget, model_fallback=("codex", "gpt-5.4", metadata.compaction_budget),
        )
        metadata = await asyncio.to_thread(manager.read_metadata, metadata.session_id)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, metadata)
    await asyncio.to_thread(context.resolve, "codex")
    loop = AgentLoop(_LoggedOut([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager, loop.session_metadata, loop.account_context = manager, metadata, context
    loop.root_failover = RootFailover(
        loop, build_backend=lambda *a, **k: pytest.fail("no target"), approval_default=lambda: "ask",
        model_class=None, model_classes={},
    )
    try:
        outcome = await await_or_fail(loop.root_failover.attempt("model_unavailable"), what="root Deciding")
        assert await asyncio.to_thread(store.pool.marks.wait_idle, 10)
        items = await asyncio.to_thread(_attention_items, home)
    finally:
        await loop.close()
        opened.store.close()
    assert outcome is not None and outcome.state == "exhausted"
    assert [item["status"] for item in items] == ([] if fallback_pending else ["open"])


def _attention_items(home: Path) -> list[dict]:
    return [json.loads(path.read_bytes()) for path in sorted((home / "sessions").glob("*/attention/*.json"))]


class _WaitLoop:
    """The loop facts ``RootFailover.can_wait`` reads: a codex root on a pool account, no model fallback."""

    def __init__(self, *, one_shot: bool) -> None:
        self.one_shot = one_shot
        self.backend = SimpleNamespace(model=MODEL)
        self.account_context = SimpleNamespace(
            snapshot=lambda: {"codex": FIRST}, metadata=SimpleNamespace(model_fallback=None),
        )


@pytest.mark.parametrize("one_shot", [False, True])
def test_a_one_shot_root_never_waits_for_an_account(one_shot: bool) -> None:
    loop = _WaitLoop(one_shot=one_shot)
    failover = RootFailover(
        loop, build_backend=lambda *a, **k: pytest.fail("no build"), approval_default=lambda: "ask",
        model_class=None, model_classes={},
    )
    assert failover.can_wait() is not one_shot, "headless -p has no user to log in: it ends with the refusal"
