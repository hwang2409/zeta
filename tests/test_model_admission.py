"""Fail-fast model admission: only a fresh complete listing for the serving account refuses.

Each test runs a real entry point (agent tool spawn, idempotent spawn, model
switch, serve validate, serve new_session) against synthetic homes and accounts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
from collections.abc import Iterator
from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from tests.test_accounts_exhaustion import _account_context, _codex_token, _switch_loop
from tests.test_agent_spawn_hold import _child_count, _close, _spawn
from tests.test_model_listing_fetch import codex_body
from tests.test_rate_limit_hold import _collect
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.model_admission import (
    WAKE_MIN_AGE_SECONDS,
    account_refusal,
    serving_refusal,
)
from zeta.accounts.model_fetch import refresh_listings
from zeta.accounts.model_listings import (
    CachedListing,
    ListedModel,
    read_cached_listing,
    write_cached_listing,
)
from zeta.agent import child_context, runner
from zeta.agent.child_run_owner import ChildControlError
from zeta.core.child_spawn_operation import (
    ChildSpawnOperation,
    ChildSpawnOperationIdentity,
    ParentGeneration,
    read_aggregate,
)
from zeta.core.context_parts.admission import SessionRequestAdmission
from zeta.core.store import ConversationStore
from zeta.models import catalog
from zeta.models.catalog import ModelListing, ModelUnavailableError, publish_listing
from zeta.oauth import OAuthTokens
from zeta.protocol.terminal_error import (
    CATALOG_REASON,
    MODEL_NOT_FOUND,
    catalog_terminal_error,
)
from zeta.protocol.types import (
    ErrorInfo,
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.providers.completion import owned_completion
from zeta.providers.factory import build_backend
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer, model_selection
from zeta.server.protocol import ProtocolError
from zeta.skills import SkillCatalog
from zeta.storage_format import advance

pytest_plugins = ("tests.support.socket_fixtures",)

FIRST = AccountId("codex", "first")
LISTED = "gpt-5.6-luna"
UNLISTED = "gpt-5.6-terra"


@pytest.fixture(autouse=True)
def _listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})


def _list(home: Path, account: AccountId, *models: str, fresh: bool = True) -> None:
    """Publish a complete listing for the account's current login, fresh or already expired."""
    route = AccountStore(home).catalog_route(account)
    assert route is not None, "a freshly logged-in account has a catalog login identity"
    now = time.time()
    checked, expires = (now - 10, now + 600) if fresh else (now - 600, now - 10)
    publish_listing(ModelListing(route.provider, frozenset(models), route, True, checked, expires))


def _list_first(context, first, second) -> None:
    del second
    _list(context.store.home, first, LISTED)


@pytest.mark.asyncio
async def test_agent_spawn_refuses_unlisted_model_before_any_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []

    def record_build(provider, model, **kwargs):
        built.append(model)
        return build_backend(provider, model, **kwargs)

    # test-contract: seam prove the refused child backend is never constructed
    monkeypatch.setattr(child_context, "build_backend", record_build)
    result, loop, opened = await _spawn(tmp_path, {"model": UNLISTED, "pin_provider": True}, _list_first)
    try:
        assert result.is_error, result.content
        assert "codex:first cannot use gpt-5.6-terra" in result.content, result.content
        assert f"available on codex:first: {LISTED}." in result.content, result.content
        assert built == [], "a refused spawn must not build a backend"
        assert await _child_count(loop) == 0
        assert not (opened.store.session_dir / "agents").exists(), "no child number, store, or worktree"
        assert result.content.splitlines()[0] == catalog_terminal_error(CATALOG_REASON)["message"]
    finally:
        await _close(loop, opened)


def _stale_listing(context, first, second) -> None:
    del second
    _list(context.store.home, first, LISTED, fresh=False)


def _listing_for_previous_login(context, first, second) -> None:
    del second
    _list(context.store.home, first, LISTED)
    # a new login replaces the login instance; the old listing must not decide for it
    named_account_credentials(context.store.home, "codex", "first").save(
        OAuthTokens(_codex_token("first"), "relogin", 4_000_000_000)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [_stale_listing, _listing_for_previous_login, _list_first])
async def test_agent_spawn_admits_without_a_fresh_listing_that_omits_the_model(tmp_path: Path, seed) -> None:
    model = LISTED if seed is _list_first else UNLISTED
    result, loop, opened = await _spawn(tmp_path, {"model": model, "pin_provider": True}, seed)
    try:
        assert not result.is_error, result.content
        assert await _child_count(loop) == 1
    finally:
        await _close(loop, opened)


@contextlib.asynccontextmanager
async def _parent(tmp_path: Path):
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    await asyncio.to_thread(_list_first, context, first, second)
    from tests.test_agent_spawn_hold import SpawnBackend

    loop = AgentLoop(SpawnBackend({}), opened.store, max_turns=2, skill_catalog=SkillCatalog.empty())
    loop.manager = context.manager
    loop.session_metadata = context.metadata
    loop.account_context = context
    loop.tool_registry.account_context = context
    try:
        yield loop, opened
    finally:
        await _close(loop, opened)


def _wire(loop: AgentLoop, operation_id: str) -> dict[str, object]:
    return {
        "session_id": loop.store.session_id, "agent_type": "general", "task": "inspect",
        "model": UNLISTED, "operation_id": operation_id,
    }


async def _spawn_op(loop: AgentLoop, operation_id: str):
    wire = _wire(loop, operation_id)
    return await await_or_fail(runner.spawn_child(
        loop, agent_type="general", task="inspect", cwd=None, model=UNLISTED,
        operation_id=operation_id, wire_params=wire, return_outcome=True,
    ), what="child spawn")


@pytest.mark.asyncio
async def test_idempotent_spawn_refused_before_reservation_stays_retryable(tmp_path: Path) -> None:
    async with _parent(tmp_path) as (loop, opened):
        for _attempt in range(2):
            with pytest.raises(ChildControlError) as refused:
                await _spawn_op(loop, "op-before")
            assert refused.value.code == "model_unavailable"
            assert refused.value.refusal is not None and refused.value.refusal.account == "codex:first"
        assert not (opened.store.session_dir / "agents").exists()
        gen = ParentGeneration.from_store(opened.store)
        assert await asyncio.to_thread(read_aggregate, gen) == {}, "a refusal before reservation records nothing"

        await asyncio.to_thread(_list, loop.account_context.store.home, FIRST, LISTED, UNLISTED)
        outcome = await _spawn_op(loop, "op-before")
        assert outcome.run_id == f"{loop.store.session_id}:1", "the same operation starts once the model is listed"


@pytest.mark.asyncio
async def test_reserved_spawn_refusal_fails_operation_then_replays_state_unavailable(tmp_path: Path) -> None:
    async with _parent(tmp_path) as (loop, opened):
        store = opened.store
        wire = _wire(loop, "op-reserved")
        identity = ChildSpawnOperationIdentity.from_wire("op-reserved", wire)
        gen = ParentGeneration.from_store(store)
        op = await ChildSpawnOperation.acquire_async(gen, identity.operation_digest)
        try:
            await op.admit_or_read_async(identity)
            await op.reserve_with_parent_store_async(store, parent_identity=store.session_id)
        finally:
            await op.close_async()

        with pytest.raises(ChildControlError) as refused:
            await _spawn_op(loop, "op-reserved")
        assert refused.value.code == "model_unavailable", "the refusing call names the refusal"
        record = (await asyncio.to_thread(read_aggregate, gen))[identity.operation_digest]
        assert record.state == "failed" and record.failure is not None
        assert record.failure.code == "setup_failed"

        with pytest.raises(ChildControlError) as replay:
            await _spawn_op(loop, "op-reserved")
        assert replay.value.code == "state_unavailable" and replay.value.refusal is None


@pytest.mark.asyncio
async def test_model_switch_refusal_closes_prepared_backend_and_keeps_settings(tmp_path: Path) -> None:
    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    try:
        await asyncio.to_thread(_list_first, context, first, second)
        running = object()
        loop = _switch_loop(running)
        closed: list[object] = []

        async def close_backend(backend, *, stage):
            closed.append((backend, stage))

        loop.close_backend = close_backend
        built: list[object] = []

        def build(metadata):
            backend, _ = build_backend(
                metadata.provider, metadata.model, home=context.home, account=context.selected_account(metadata),
            )
            built.append(backend)
            return backend

        with pytest.raises(ModelUnavailableError) as refused:
            await context.switch_model(loop, prepare=lambda metadata: replace(metadata, model=UNLISTED), build_backend=build)
        assert "codex:first cannot use gpt-5.6-terra" in str(refused.value)
        assert closed == [(built[0], "replacement_failure")], "the prepared backend is closed on refusal"
        assert loop.backend is running
        persisted = await asyncio.to_thread(context.manager.read_metadata, opened.metadata.session_id)
        assert persisted.model == LISTED and context.metadata.model == LISTED
    finally:
        opened.store.close()
        context.manager._release_storage_lease()


_IO_EVENTS = frozenset({"open", "os.listdir", "os.scandir", "socket.connect", "subprocess.Popen"})
_IO_SEEN: list[str] | None = None


def _audit(event: str, _args: object) -> None:
    if _IO_SEEN is not None and event in _IO_EVENTS:
        _IO_SEEN.append(event)


@contextlib.contextmanager
def _record_io() -> Iterator[list[str]]:
    global _IO_SEEN
    if _audit not in _HOOKED:
        sys.addaudithook(_audit)  # process-wide and permanent; inert outside this block
        _HOOKED.append(_audit)
    _IO_SEEN = seen = []
    try:
        yield seen
    finally:
        _IO_SEEN = None


_HOOKED: list[object] = []


def test_serve_validate_routes_names_in_memory_without_io(tmp_path: Path) -> None:
    _list(*_one_account(tmp_path), LISTED)
    with _record_io() as seen:
        model_selection.validate("gpt-6.2-sol", "ask")  # absent from the static table, still routable
        model_selection.validate(UNLISTED, "allow")  # refused only off-loop, on the serving account
        for bad in ("not-a-model", "gpt 5", "openai:nobody/model", "gpt-" + "x" * 300):
            with pytest.raises(ProtocolError):
                model_selection.validate(bad, "ask")
    assert seen == [], f"validate must not touch disk or network on the event loop: {seen}"


def _one_account(tmp_path: Path) -> tuple[Path, AccountId]:
    home = tmp_path / "home"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    advance(home, expected_epoch=0)
    named_account_credentials(home, "codex", "first").save(OAuthTokens(_codex_token("first"), "refresh", 4_000_000_000))
    AccountStore(home).set_default(FIRST)
    return home, FIRST


def _store_listing(home: Path, account: AccountId, *models: str) -> None:
    """Write a fresh complete listing to ``models.json`` only, as another process's refresher did."""
    store = AccountStore(home)
    route = store.catalog_route(account)
    assert route is not None
    now = time.time()
    stored = CachedListing(route, "a" * 64, True, now - 10, now + 600, tuple(ListedModel(m) for m in models))
    assert write_cached_listing(store, stored)


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", [True, False])
@pytest.mark.parametrize("seed", [_list, _store_listing], ids=["published", "stored_only"])
async def test_serve_new_session_refuses_before_creating_the_session(tmp_path: Path, typed: bool, seed) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    # stored_only: a new serve process has built no backend, so only the file can decide
    await asyncio.to_thread(seed, home, account, LISTED)
    server = ZetaServer(home=home, cwd=tmp_path, provider="codex", socket_path=short_socket_path(home))
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        hello = await negotiate(client, extra=("model_availability_v1",) if typed else (), protocol_version="1.2")
        assert "result" in hello, hello
        reply = await client.request(2, "new_session", {"provider": "codex", "model": UNLISTED})
        assert "error" in reply, "the unlisted model must be refused before a session exists"
        error = reply["error"]
        if typed:
            assert error["code"] == -32005
            assert error["data"] == {
                "code": "model_unavailable", "reason": CATALOG_REASON, "model": UNLISTED, "account": "codex:first",
                "available_models": [LISTED], "available_count": 1, "available_on": [],
                "checked_at": error["data"]["checked_at"],
            }
            assert "codex:first cannot use gpt-5.6-terra" in error["message"]
        else:
            assert error == {"code": -32602, "message": "invalid model or approval mode"}
        assert server.controllers.attached().runtime.opened is None, "no session exists after a refusal"



@pytest.mark.asyncio
@pytest.mark.parametrize("typed", [True, False])
async def test_serve_child_run_spawn_maps_refusal_typed_or_legacy(tmp_path: Path, typed: bool) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    await asyncio.to_thread(_list, home, account, LISTED)
    server = ZetaServer(home=home, cwd=tmp_path, provider="codex", socket_path=short_socket_path(home))
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        features = ("child_runs", "child_run_control_v1", *(("model_availability_v1",) if typed else ()))
        assert "result" in await negotiate(client, extra=features, protocol_version="1.2")
        created = await client.request(2, "new_session", {"provider": "codex", "model": LISTED})
        assert "result" in created, created
        session_id = created["result"]["session"]["session_id"]
        reply = await client.request(3, "child_run_spawn", {
            "session_id": session_id, "agent_type": "general", "task": "inspect", "model": UNLISTED,
        })
        error = reply["error"]
        assert error["code"] == -32005
        if typed:
            assert error["data"]["code"] == "model_unavailable"
            assert (error["data"]["account"], error["data"]["available_models"]) == ("codex:first", [LISTED])
        else:
            assert error["data"] == {"code": "state_unavailable", "reason": "state_unavailable"}
        store = server.controllers.attached().runtime.loop.store
        assert not (store.session_dir / "agents").exists(), "no child is admitted"


@pytest.mark.asyncio
async def test_serve_new_session_pins_the_account_its_preflight_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.accounts import SessionAccountContext

    home, account = await asyncio.to_thread(_one_account, tmp_path)
    second = AccountId("codex", "second")
    await asyncio.to_thread(lambda: named_account_credentials(home, "codex", "second").save(
        OAuthTokens(_codex_token("second"), "refresh", 4_000_000_000)
    ))
    await asyncio.to_thread(_list, home, account, LISTED)
    original = SessionAccountContext.preflight_new

    def preflight_then_default_moves(*args):
        admitted = original(*args)
        AccountStore(home).set_default(second)  # the default changes before construction
        return admitted

    # test-contract: seam move the default between the off-loop preflight and construction
    monkeypatch.setattr(SessionAccountContext, "preflight_new", staticmethod(preflight_then_default_moves))
    server = ZetaServer(home=home, cwd=tmp_path, provider="codex", socket_path=short_socket_path(home))
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        assert "result" in await negotiate(client, protocol_version="1.2")
        created = await client.request(2, "new_session", {"provider": "codex", "model": LISTED})
        assert "result" in created, created
        metadata = server.controllers.attached().runtime.metadata
        assert metadata.selected_accounts.get("codex") == str(account), metadata.selected_accounts


class _AccountBackend(FakeBackend):
    """A scripted backend that sends with a real account's credential owner, as product backends do."""

    provider = "codex"
    model = UNLISTED


@pytest.mark.asyncio
async def test_turn_refused_before_any_hook_row_ack_or_turn_start(tmp_path: Path) -> None:
    context, opened, first, _second = await asyncio.to_thread(_account_context, tmp_path)
    backend = _AccountBackend([ScriptedTurn([TextContent("answer")])])
    backend.token_store = named_account_credentials(context.store.home, "codex", "first")
    await asyncio.to_thread(backend.token_store.capture_catalog_route)  # as build_backend does
    loop = AgentLoop(backend, opened.store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        await asyncio.to_thread(_list, context.store.home, first, LISTED)
        events = await await_or_fail(_collect(loop.run_turn(
            "hello", origin=MessageOrigin.USER, inbox_delivery={"inbox-1"},
        )), what="refused turn")
        assert [event.type for event in events] == [StreamEventType.ERROR, StreamEventType.AGENT_END], events
        error = events[0].error
        assert error is not None and error.code == "model_not_found"
        assert error.message.splitlines()[0] == catalog_terminal_error(CATALOG_REASON)["message"]
        assert f"codex:first cannot use {UNLISTED}" in error.message, error.message
        assert events[1].inbox_message_ids == (), "a refused turn acknowledges no inbox message"
        rows = [opened.store.entry(ref).type for ref in opened.store.branch_refs()]
        # the existing foreground terminal step may close the pending queue; nothing else is stored
        assert set(rows) <= {"pending_queue_closed"}, f"a refused turn stores no user message or turn row: {rows}"
        assert backend.calls == [], "no provider request"

        await asyncio.to_thread(_list, context.store.home, first, LISTED, UNLISTED)
        events = await await_or_fail(_collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="admitted turn")
        assert StreamEventType.TURN_START in [event.type for event in events]
        assert len(backend.calls) == 1, "once the account lists the model the turn runs"
    finally:
        await loop.close()
        opened.store.close()
        context.manager._release_storage_lease()


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", [True, False])
async def test_serve_default_start_opens_and_send_commits_nothing_on_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed: bool
) -> None:
    # test-contract: seam build the real account backend (no request reaches it) instead of the scripted one
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    await asyncio.to_thread(_list, home, account, LISTED)
    server = ZetaServer(
        home=home, cwd=tmp_path, provider="codex", model=UNLISTED, socket_path=short_socket_path(home),
    )
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        features = ("delivery_id", *(("model_availability_v1",) if typed else ()))
        assert "result" in await negotiate(client, extra=features, protocol_version="1.2")
        created = await client.request(2, "new_session", {})
        assert "result" in created, f"a start on the configured default must open: {created}"
        store = server.controllers.attached().runtime.opened.store
        before = (store.active_branch_length(), store.active_branch_head_id())

        reply = await client.request(3, "send", {"text": "hello", "delivery_id": "refused-1"})
        error = reply["error"]
        assert error["code"] == -32005, error
        assert "codex:first cannot use gpt-5.6-terra" in error["message"]
        if typed:
            assert error["data"]["code"] == "model_unavailable"
            assert (error["data"]["account"], error["data"]["available_models"]) == ("codex:first", [LISTED])
        else:
            assert "data" not in error, "a legacy client keeps the plain state_unavailable error"
        assert store.client_delivery("refused-1") is None, "a refused send records no delivery"
        assert (store.active_branch_length(), store.active_branch_head_id()) == before, "and no user message"
        assert server.controllers.attached().control._turn_task is None, "and starts no turn"
        assert not [
            frame for frame in client.wire_received
            if frame.get("params", {}).get("event") in {"turn_start", "user_message"}
        ]


def _list_second_only(context, first, second) -> None:
    _list(context.store.home, first, LISTED)
    _list(context.store.home, second, LISTED, UNLISTED)


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", [True, False])
async def test_spread_child_skips_an_account_whose_listing_omits_the_model(tmp_path: Path, usage: bool) -> None:
    from tests.test_agent_spawn_hold import _seed

    def seed(context, first, second) -> None:
        _list_second_only(context, first, second)
        if usage:  # the parent's account has far more headroom, but cannot serve the model
            _seed(context, first, used=5.0, resets_in=timedelta(hours=1))
            _seed(context, second, used=60.0, resets_in=timedelta(hours=1))

    result, loop, opened = await _spawn(tmp_path, {"model": UNLISTED}, seed)
    try:
        assert not result.is_error, result.content
        lifecycle = json.loads((opened.store.session_dir / "agents" / "1" / "agent_lifecycle.json").read_text())
        assert lifecycle["selected_accounts"]["codex"] == "codex:second", lifecycle
    finally:
        await _close(loop, opened)


@pytest.mark.asyncio
async def test_dispatch_refuses_from_memory_without_file_io(tmp_path: Path) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    await asyncio.to_thread(_list, home, account, LISTED)
    refused, _ = await asyncio.to_thread(build_backend, "codex", UNLISTED, home=home)
    admitted, _ = await asyncio.to_thread(build_backend, "codex", LISTED, home=home)
    admission = SessionRequestAdmission(
        estimate=lambda *_: 0, budget=lambda: 1, begin_attempt=lambda *_: None,
        backend=None, inference_span=lambda *_: None,
    )
    try:
        with _record_io() as seen:
            with pytest.raises(ModelUnavailableError) as refusal:
                await await_or_fail(
                    admission.dispatch(refused, [], [], control=None, purpose="foreground"), what="dispatch",
                )
            assert serving_refusal(admitted) is None, "a listed model is admitted"
        assert seen == [], f"request-time admission must read only memory: {seen}"
        assert f"codex:first cannot use {UNLISTED}" in str(refusal.value)
    finally:
        await refused.aclose()
        await admitted.aclose()


@pytest.mark.asyncio
async def test_backstop_refusal_reverts_to_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    route = await asyncio.to_thread(AccountStore(home).catalog_route, account)
    assert route is not None
    now = time.time()
    listing = ModelListing(route.provider, frozenset({LISTED}), route, True, now - 10, now + 600)
    advance_recovery = AgentLoop._advance_project_context_recovery

    def listing_changes_after_turn_start(loop: AgentLoop) -> None:
        publish_listing(listing)  # the account drops the model after the turn was admitted
        advance_recovery(loop)

    # test-contract: seam publish the listing between the turn's start check and its first dispatch
    monkeypatch.setattr(AgentLoop, "_advance_project_context_recovery", listing_changes_after_turn_start)
    real: list[object] = []

    def build(provider, model, home_):
        product, _ = build_backend(provider, model, home=home_)  # the real credential owner and its route
        real.append(product)
        backend = _AccountBackend([ScriptedTurn([TextContent("never")])])
        backend.model = model
        backend.token_store = product.token_store
        return backend, model

    async def close_real() -> None:
        for product in real:
            await product.aclose()

    server = ZetaServer(
        home=home, cwd=tmp_path, provider="codex", model=LISTED, socket_path=short_socket_path(home),
        backend_factory=build,
    )
    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(close_real)
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        assert "result" in await negotiate(client, protocol_version="1.2")
        created = await client.request(2, "new_session", {})
        assert "result" in created, created
        runtime = server.controllers.attached().runtime
        applied = await client.request(3, "set_settings", {
            "session_id": runtime.session_id, "model": UNLISTED, "approval_mode": "allow",
        })
        assert "result" in applied, applied
        assert runtime.metadata.model_fallback is not None, "the unverified choice keeps a fallback"

        assert "result" in await client.request(4, "send", {"text": "hello"})
        failure = (await client.event("error"))["error"]
        await client.event("agent_end")
        assert failure["code"] == "model_reverted", failure
        assert f"Model reverted to {LISTED} (codex)" in failure["message"], failure
        assert f"codex:first cannot use {UNLISTED}" in failure["message"], failure
        persisted = await asyncio.to_thread(runtime.manager.read_metadata, runtime.session_id)
        assert (persisted.provider, persisted.model, persisted.model_fallback) == ("codex", LISTED, None)


# The codex catalog on every probed account (2026-12-30, client_version 999.0.0): listed and hidden slugs.
PROBED_LISTED = (
    "gpt-5.6-luna", "gpt-6-astra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.1-terra",
    "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra",
)
PROBED_HIDDEN = ("codex-auto-review", "gpt-reserve")


def _models_transport(slugs: tuple[str, ...], hidden: tuple[str, ...], gets: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/backend-api/codex/models", request.url
        gets.append(request.url.params["client_version"])
        return httpx.Response(200, json=codex_body(*slugs, hidden=hidden))

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_complete_codex_listing_refuses_absent_and_admits_listed_and_hidden(tmp_path: Path) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    store = AccountStore(home)
    gets: list[str] = []
    transport = _models_transport((*PROBED_LISTED, *PROBED_HIDDEN), PROBED_HIDDEN, gets)
    await await_or_fail(refresh_listings(store, {}, transport=transport), what="listing refresh")
    assert gets == ["999.0.0"], "one fetch, above every client release"

    for model in (*PROBED_LISTED, *PROBED_HIDDEN):
        refusal = await asyncio.to_thread(account_refusal, store, home, "codex", model, account)
        assert refusal is None, f"{model} is on the account's listing"
    refused = await asyncio.to_thread(account_refusal, store, home, "codex", "gpt-5.6-sol", account)
    assert refused is not None and refused.account == "codex:first", "an absent id fails fast"

    backend, _ = await asyncio.to_thread(build_backend, "codex", "gpt-5.6-sol", home=home)
    hidden, _ = await asyncio.to_thread(build_backend, "codex", "gpt-reserve", home=home)
    try:
        refusal = serving_refusal(backend)
        assert refusal is not None and "codex:first cannot use gpt-5.6-sol" in refusal.message()
        assert serving_refusal(hidden) is None, "a hidden slug is served"
    finally:
        await backend.aclose()
        await hidden.aclose()


class _RefusingBackend(_AccountBackend):
    """The provider answers ``model_not_found``, as codex and anthropic do for a model the account lacks."""

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.calls.append((list(messages), list(tool_schemas)))
        yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo(MODEL_NOT_FOUND, "model not found"))


def _recording_backend(home: Path, backend: _AccountBackend) -> tuple[AccountStore, list[tuple[AccountId, float]]]:
    backend.token_store = named_account_credentials(home, "codex", "first")
    backend.token_store.capture_catalog_route()  # as build_backend does
    wakes: list[tuple[AccountId, float]] = []
    store = backend.token_store.store
    store.wake_listing = lambda account, min_age: wakes.append((account, min_age))  # as AccountHomes.open wires it
    return store, wakes


@pytest.mark.asyncio
async def test_provider_model_not_found_wakes_refresh_once(tmp_path: Path) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    backend = _RefusingBackend([])
    store, wakes = await asyncio.to_thread(_recording_backend, home, backend)
    sessions = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, sessions, max_turns=1, skill_catalog=SkillCatalog.empty())
    gets: list[str] = []
    # the provider still refuses a model the listing reports, so every turn reaches it
    transport = _models_transport((LISTED, UNLISTED), (), gets)

    async def refused_turn() -> None:
        events = await await_or_fail(_collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="turn")
        errors = [event.error for event in events if event.type is StreamEventType.ERROR]
        assert [error.code for error in errors if error is not None] == [MODEL_NOT_FOUND], events

    async def refresh() -> None:
        woken = dict(wakes)
        wakes.clear()
        await await_or_fail(refresh_listings(store, woken, transport=transport), what="listing refresh")

    try:
        await refused_turn()
        assert wakes == [(account, WAKE_MIN_AGE_SECONDS)], "a provider refusal wakes its account's refresh"
        await refresh()
        assert len(gets) == 1, "the wake fetched the listing"

        await refused_turn()
        assert wakes == [(account, WAKE_MIN_AGE_SECONDS)]
        await refresh()
        assert len(gets) == 1, "a listing checked under 60 s ago is not fetched again"

        route = await asyncio.to_thread(store.catalog_route, account)
        stored = await asyncio.to_thread(read_cached_listing, store, route)
        assert stored is not None
        aged = replace(stored, checked_at=time.time() - WAKE_MIN_AGE_SECONDS - 1)
        assert await asyncio.to_thread(write_cached_listing, store, aged)
        await refused_turn()
        await refresh()
        assert len(gets) == 2, "past the 60 s cooldown a refusal fetches again"
        assert len(backend.calls) == 3
    finally:
        await loop.close()
        sessions.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["pre_turn", "dispatch"])
async def test_local_refusal_never_wakes_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    backend = _AccountBackend([ScriptedTurn([TextContent("never")])])
    _store, wakes = await asyncio.to_thread(_recording_backend, home, backend)
    if path == "pre_turn":
        await asyncio.to_thread(_list, home, account, LISTED)
    else:
        advance_recovery = AgentLoop._advance_project_context_recovery

        def listing_changes_after_turn_start(loop: AgentLoop) -> None:
            _list(home, account, LISTED)  # the account drops the model after the pre-turn check
            advance_recovery(loop)

        # test-contract: seam publish the listing between the turn's start check and its first dispatch
        monkeypatch.setattr(AgentLoop, "_advance_project_context_recovery", listing_changes_after_turn_start)
    sessions = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, sessions, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        events = await await_or_fail(_collect(loop.run_turn("hello", origin=MessageOrigin.USER)), what="refused turn")
        errors = [event.error for event in events if event.type is StreamEventType.ERROR and event.error is not None]
        assert errors and errors[0].code == MODEL_NOT_FOUND, events
        assert f"codex:first cannot use {UNLISTED}" in errors[0].message
        assert backend.calls == [], "the refusal is local: no provider request"
        assert wakes == [], "a local refusal never wakes the listing refresh"
    finally:
        await loop.close()
        sessions.close()
