"""A configured default no account can serve runs on its successor; a named model never does."""

from __future__ import annotations

import asyncio
import dataclasses
import re
from contextlib import AsyncExitStack
from io import StringIO
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, owned_app
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from tests.test_agent_spawn_hold import _child_count, _close, _spawn
from tests.test_model_admission import _list, _one_account
from tests.test_tui import _test_tui_app
from zeta.accounts import model_admission
from zeta.agent.presets import AgentPreset
from zeta.config.settings import Settings, resolve
from zeta.core.store import ConversationStore
from zeta.models import catalog
from zeta.models.catalog import (
    CatalogRoute,
    HomeIdentity,
    ModelListing,
    model_successor,
    publish_listing,
    refused_everywhere,
)
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.runtime.composition import _configured_source
from zeta.server import ZetaServer
from zeta.skills import agent_catalog
from zeta.tui.render import render_event

HOME = HomeIdentity(1, 100, "/homes/a")
NOW = 1_000_000.0


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})
    # test-contract: seam each test starts with no successor notice shown in this process
    monkeypatch.setattr(model_admission, "_NOTICED", set())


def _route(account: str) -> CatalogRoute:
    provider = "claude" if account.startswith("anthropic:") else "codex"
    return CatalogRoute(HOME, provider, account, "a" * 32)


def _decisive(account: str, *models: str, hidden: tuple[str, ...] = (), complete: bool = True) -> None:
    route = _route(account)
    publish_listing(ModelListing(
        route.provider, frozenset(models), route, complete,
        NOW - 10 if complete else None, NOW + 600 if complete else None, frozenset(hidden),
    ))


def test_successor_same_provider_family_newest() -> None:
    _decisive("codex:work1", "gpt-6.2-sol", "gpt-6.3-astra", "gpt-5.6-luna", "gpt-9-sol", hidden=("gpt-9-sol",))
    _decisive("codex:work2", "gpt-6.10-sol", "gpt-6.2-sol")
    found = model_successor("gpt-5.6-sol", now=NOW)
    assert found is not None
    # 6.10 is newer than 6.2 (numeric parts, not text); the hidden gpt-9-sol is never picked
    assert (found.successor, found.provider, found.account) == ("gpt-6.10-sol", "codex", "codex:work2")

    _decisive("anthropic:work", "claude-opus-4-7", "claude-opus-5", "claude-sonnet-5")
    found = model_successor("claude-opus-4-5", now=NOW)
    assert found is not None and (found.successor, found.account) == ("claude-opus-5", "anthropic:work")

    # a trailing 8-digit token is a date, compared after the version and never inside it:
    # an old dated id and its `-0` alias never outrank a newer version
    _decisive(
        "anthropic:work", "claude-opus-4-20250514", "claude-opus-4", "claude-opus-4-0",
        "claude-opus-4-1-20250805", "claude-opus-4-1", "claude-opus-4-7",
    )
    found = model_successor("claude-opus-4-5", now=NOW)
    assert found is not None and found.successor == "claude-opus-4-7", found
    assert catalog.suggested_model_names(["claude"], now=NOW) == (
        "claude-opus-4-7", "claude-opus-4-1-20250805", "claude-opus-4-1",
        "claude-opus-4-20250514", "claude-opus-4", "claude-opus-4-0",
    )


def test_no_successor_across_family_or_provider() -> None:
    _decisive("codex:work1", "gpt-6.2-luna", "gpt-6.3-astra", "gpt-reserve")
    assert refused_everywhere("codex", "gpt-5.6-sol", now=NOW)
    assert model_successor("gpt-5.6-sol", now=NOW) is None, "no sol model is listed: the refusal stands"
    _decisive("anthropic:work", "claude-sonnet-5")
    assert model_successor("claude-opus-4-5", now=NOW) is None, "sonnet is another family"
    assert model_successor("claude-haiku-4-5", now=NOW) is None
    # a codex listing never offers a claude successor, nor the reverse
    _decisive("codex:work1", "gpt-6.2-opus")
    assert model_successor("claude-opus-4-5", now=NOW) is None
    assert model_successor("gpt-reserve", now=NOW) is None, "a name without a version has no family"


def test_successor_needs_decisive_listing() -> None:
    _decisive("codex:work1", "gpt-6.2-sol", complete=False)
    assert model_successor("gpt-5.6-sol", now=NOW) is None, "an advisory listing never triggers a successor"
    _decisive("codex:work1", "gpt-6.2-sol")
    assert model_successor("gpt-5.6-sol", now=NOW + 3600) is None, "an expired listing never does"
    assert model_successor("gpt-5.6-sol", now=NOW) is not None
    # one account that can serve the configured model keeps it
    _decisive("codex:work2", "gpt-5.6-sol")
    assert not refused_everywhere("codex", "gpt-5.6-sol", now=NOW)
    assert model_successor("gpt-5.6-sol", now=NOW) is None


def _with_profile(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    packaged = agent_catalog.discover_packaged_agents
    pinned = AgentPreset("pinned", None, "", "a profile pinned to one model", model=model)

    def with_pinned():
        found = packaged()
        return dataclasses.replace(found, agents=(*found.agents, pinned))

    # test-contract: seam mount one profile whose model is a configured default
    monkeypatch.setattr(agent_catalog, "discover_packaged_agents", with_pinned)


def _list_sol_successor(context, first, second) -> None:
    del second
    _list(context.store.home, first, "gpt-5.6-luna", "gpt-6.2-sol")


@pytest.mark.asyncio
async def test_explicit_model_never_substituted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_profile(monkeypatch, "gpt-5.6-sol")
    result, loop, opened = await _spawn(
        tmp_path / "named", {"model": "gpt-5.6-sol", "pin_provider": True}, _list_sol_successor,
    )
    try:
        assert result.is_error, result.content
        assert "codex:first cannot use gpt-5.6-sol" in result.content, result.content
        assert await _child_count(loop) == 0
        assert loop._model_notices == [], "a named model shows no successor notice"
    finally:
        await _close(loop, opened)

    result, loop, opened = await _spawn(
        tmp_path / "profile", {"agent_type": "pinned", "pin_provider": True}, _list_sol_successor,
    )
    try:
        assert not result.is_error, result.content
        assert await _child_count(loop) == 1
        [notice] = loop._model_notices
        assert notice.data == {
            "configured_model": "gpt-5.6-sol", "successor_model": "gpt-6.2-sol", "provider": "codex",
            "source": "profile", "account": "codex:first",
        }
    finally:
        await _close(loop, opened)

    # a --model or serve-client model is named, so a new session never substitutes it,
    # even when it names the settings model
    settings = Settings(provider="codex", model="gpt-5.6-sol")
    config = resolve(settings, cli_provider=None, cli_model=None, cli_yolo=None, cli_token_budget=None)
    assert _configured_source(None, None, config, "codex", "gpt-5.6-sol") == "settings"
    named = resolve(settings, cli_provider=None, cli_model="gpt-5.6-sol", cli_yolo=None, cli_token_budget=None)
    assert _configured_source(None, None, named, "codex", "gpt-5.6-sol") is None, "--model is explicit"


@pytest.mark.asyncio
async def test_model_successor_renders_one_notice_line(tmp_path: Path) -> None:
    event = StreamEvent(StreamEventType.MODEL_SUCCESSOR, data={
        "configured_model": "gpt-5.6-sol", "successor_model": "gpt-6.2-sol", "provider": "codex",
        "source": "settings", "account": "codex:work1",
    })
    line = "model gpt-5.6-sol is not served by any codex account; using gpt-6.2-sol (codex:work1)"
    assert render_event(event).plain == line
    output = StringIO()
    with ConversationStore(tmp_path) as store:
        app = _test_tui_app(store, output)
        async with owned_app(app):
            app._handle_background_event(event)
    shown = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue()).strip()
    assert "\n" not in shown and shown.startswith("model gpt-5.6-sol is not served by any codex account"), shown


@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated", [True, False])
async def test_serve_default_start_runs_on_successor_and_maps_notice(tmp_path: Path, negotiated: bool) -> None:
    home, account = await asyncio.to_thread(_one_account, tmp_path)
    await asyncio.to_thread(_list, home, account, "gpt-6.2-luna", "gpt-6.3-astra")
    server = ZetaServer(home=home, cwd=tmp_path, provider="codex", socket_path=short_socket_path(home))
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        extra = ("model_successor_v1",) if negotiated else ()
        assert "result" in await negotiate(client, extra=extra, protocol_version="1.2")
        created = await client.request(2, "new_session", {})
        assert "result" in created, created
        assert server.controllers.attached().runtime.model == "gpt-6.2-luna", "the default gpt-5.6-luna is unlisted"
        assert "result" in await client.request(3, "send", {"text": "hello"})
        await await_or_fail(client.event("agent_end"), what="agent_end")
        sent = [
            frame["params"] for frame in client.wire_received
            if frame.get("params", {}).get("event") == "model_successor"
        ]
        if negotiated:
            assert [params["data"] for params in sent] == [{
                "configured_model": "gpt-5.6-luna", "successor_model": "gpt-6.2-luna", "provider": "codex",
                "source": "default", "account": "codex:first",
            }]
        else:
            assert sent == [], "a client without model_successor_v1 gets no new event"
        # naming only the provider still runs the configured default: no preflight refuses it
        created = await client.request(4, "new_session", {"provider": "codex"})
        assert "result" in created, created
        assert server.controllers.attached().runtime.model == "gpt-6.2-luna"
