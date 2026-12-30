"""``zeta usage``, TUI ``/usage``, and serve ``usage_query`` / ``/usage`` over one seeded home."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.keys import Keys

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard, navigate_to
from tests.support.serve_contract import ServeContract
from tests.support.tui_render import render_full_screen
from zeta.cli.main import main
from zeta.cli.usage import usage_payload
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.runtime.loop import AgentLoop
from zeta.server.handlers.usage import scoped_usage
from zeta.server.protocol import ErrorDescriptor, ProtocolError
from zeta.server.session_visibility import ReadScope
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH, advance
from zeta.tui.app import TUIApp
from zeta.tui.slash_handlers import usage_panel

HIDDEN_MODEL = "hidden-model-canary"


def _completion(store, input_tokens: int, output: int, model: str) -> None:
    started = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("message-text-canary")], metadata={
        "response_state": "completed",
        "request_timing": {"started_at": started},
        "provider_usage": {"input_tokens": input_tokens, "output_tokens": output},
        "model": model,
        "account_provider": "codex",
        "auth": "auth-canary",
    }))


def seed(root: Path) -> SimpleNamespace:
    """A visible project-less root with a child, and a root in another registered project."""
    root.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    advance(home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    (root / "other").mkdir()
    registry = ProjectRegistry(home / "projects")
    manager = SessionManager(home)
    try:
        project = registry.create_project("other-project", "usage scope fixture", str(root / "other"))
        visible = manager.create(provider="codex", model="model-a", cwd=root, auto_project=False)
        with visible.store as store:
            _completion(store, 100, 10, "model-a")
            _completion(store, 200, 20, "model-a")
            with ConversationStore(store.session_dir / "agents", session_id="1") as child:
                _completion(child, 40, 4, "model-b")
        hidden = manager.create(provider="codex", model="x", cwd=root / "other", project_id=project.project_id)
        with hidden.store as store:
            _completion(store, 5000, 500, HIDDEN_MODEL)
    finally:
        registry._storage_lease.close()
        manager._storage_lease.close()
    return SimpleNamespace(
        home=home, visible=visible.metadata.session_id, hidden=hidden.metadata.session_id,
    )


def _no_leak(raw: str, fixture: SimpleNamespace) -> None:
    for canary in (HIDDEN_MODEL, fixture.hidden, "auth-canary", "message-text-canary", str(fixture.home)):
        assert canary not in raw, f"{canary!r} leaked"


def test_cli_text_and_json_cover_the_whole_home(tmp_path, monkeypatch, capsys):
    fixture = seed(tmp_path)
    monkeypatch.setenv("ZETA_HOME", str(fixture.home))
    assert main(["usage", "--by", "model", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scope"] == "home" and payload["account_attribution"] == "unavailable"
    assert [(row["key"]["model"], row["observed_input_tokens"], row["requests"]) for row in payload["rows"]] == [
        (HIDDEN_MODEL, 5000, 1), ("model-a", 300, 2), ("model-b", 40, 1),
    ]
    assert payload["total"]["total_tokens"] == 5874 and not payload["coverage"]["partial"]
    assert "auth-canary" not in json.dumps(payload) and "message-text-canary" not in json.dumps(payload)
    assert main(["usage"]) == 0
    text = capsys.readouterr().out
    assert "historical account attribution unavailable" in text and "total tokens 5,874" in text
    assert "partial coverage" not in text
    # an incomplete scan never prints an exact total
    (fixture.home / "sessions" / fixture.hidden / "conversation.jsonl").write_bytes(b"{torn")
    assert main(["usage"]) == 0
    text = capsys.readouterr().out
    assert "partial coverage: totals are lower bounds" in text and "total tokens" not in text
    with pytest.raises(SystemExit) as refused:
        main(["usage", "--by", "account"])
    assert refused.value.code == 2
    assert main(["usage", "--since", "all"]) == 2
    capsys.readouterr()


def _make_app(fixture: SimpleNamespace) -> TUIApp:
    store = ConversationStore(fixture.home / "sessions", session_id=fixture.visible)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=fixture.home,
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    return app


def _paint(app: TUIApp, width: int = 80, height: int = 30) -> str:
    session = app._active_session
    session.app.output = SimpleNamespace(get_size=lambda: Size(rows=height, columns=width))
    screen = render_full_screen(session, width, height=height)
    with set_app(session.app):
        screen.draw_all_floats()
    return "\n".join(
        "".join(screen.data_buffer[row][col].char for col in range(width)).rstrip() for row in range(height)
    )


def _press(app: TUIApp, key) -> None:
    session = app._active_session
    with set_app(session.app):
        binding = next(b for b in session.app.key_bindings.get_bindings_for_keys((key,)) if b.filter())
        binding.call(SimpleNamespace(app=session.app))


@pytest.mark.asyncio
async def test_tui_usage_panel_viewed_session_fleet_child_and_stale(tmp_path, monkeypatch):
    fixture = await asyncio.to_thread(seed, tmp_path)
    app = _make_app(fixture)
    gate = threading.Event()
    entered = threading.Event()
    real = usage_panel._usage_lines
    loop_thread = threading.get_ident()

    def blocked(*args):
        assert threading.get_ident() != loop_thread, "usage read ran on the event loop"
        entered.set()
        assert gate.wait(hang_guard()), "test barrier was not released"
        return real(*args)

    try:
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/usage --by model"), what="/usage") == ""
        screen = _paint(app)
        assert f"usage   [viewed session {fixture.visible[:8]}]   last 7d   group: model" in screen
        assert "codex/model-a" in screen and "codex/model-b" in screen and "total tokens 374" in screen
        assert HIDDEN_MODEL not in screen
        # f re-runs it for the local home, as the home owner
        _press(app, "f")
        await await_or_fail(app._usage_rerun, what="fleet toggle")
        screen = _paint(app)
        assert "[local home]" in screen and HIDDEN_MODEL[:20] in screen and "total tokens 5,874" in screen
        # narrow width keeps the warning-free totals readable
        assert "known usage" in _paint(app, 40)
        _press(app, Keys.Escape)
        assert not app.telemetry_panel_active

        # loading paints at once and the loop keeps rendering while the read is blocked
        # test-contract: seam a deterministic barrier inside the off-loop read proves the loop stays live
        monkeypatch.setattr(usage_panel, "_usage_lines", blocked)
        pending = asyncio.ensure_future(app._slash_commands.dispatch_async(app, "/usage"))
        await await_or_fail(asyncio.to_thread(entered.wait, hang_guard()), what="worker start")
        assert "loading retained usage" in _paint(app)
        _press(app, Keys.Escape)  # dismissed while loading: the late result is dropped
        gate.set()
        assert await await_or_fail(pending, what="dismissed /usage") == ""
        assert not app.telemetry_panel_active

        # a child view reads only that child; a view change while loading discards the result
        # test-contract: seam restore the real read after the barrier case
        monkeypatch.setattr(usage_panel, "_usage_lines", real)
        await navigate_to(app, app.loop.store.session_dir / "agents" / "1")
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/usage"), what="child /usage") == ""
        screen = _paint(app)
        assert f"[viewed session {fixture.visible[:8]}:1]" in screen and "total tokens 44" in screen
        _press(app, Keys.Escape)
        gate.clear()
        entered.clear()
        # test-contract: seam a deterministic barrier inside the off-loop read proves the loop stays live
        monkeypatch.setattr(usage_panel, "_usage_lines", blocked)
        pending = asyncio.ensure_future(app._slash_commands.dispatch_async(app, "/usage"))
        await await_or_fail(asyncio.to_thread(entered.wait, hang_guard()), what="worker start")
        await navigate_to(app, app.loop.store.session_dir)
        gate.set()
        assert await await_or_fail(pending, what="stale /usage") == usage_panel.USAGE_STALE_MESSAGE
        assert not app.telemetry_panel_active
        assert "usage:" in await app._slash_commands.dispatch_async(app, "/usage --by account")
    finally:
        gate.set()
        await app.close()


@pytest.mark.asyncio
async def test_tui_older_usage_result_never_overwrites_a_newer_run(tmp_path, monkeypatch):
    fixture = await asyncio.to_thread(seed, tmp_path)
    app = _make_app(fixture)
    gate = threading.Event()
    entered = threading.Event()
    real = usage_panel._usage_lines

    def first_blocks(*args):
        if not entered.is_set():
            entered.set()
            assert gate.wait(hang_guard()), "test barrier was not released"
        return real(*args)

    try:
        # test-contract: seam a deterministic barrier holds the older read while a newer one paints
        monkeypatch.setattr(usage_panel, "_usage_lines", first_blocks)
        older = asyncio.ensure_future(app.slash_usage("--by model"))
        await await_or_fail(asyncio.to_thread(entered.wait, hang_guard()), what="older read start")
        assert await await_or_fail(app.slash_usage("--by session"), what="newer /usage") == ""
        assert "group: session" in _paint(app)
        gate.set()
        assert await await_or_fail(older, what="older /usage") == ""
        screen = _paint(app)
        assert "group: session" in screen and "group: model" not in screen
        assert "codex/model-a" not in screen
    finally:
        gate.set()
        await app.close()


def test_scoped_usage_marks_unreadable_roots_and_fails_closed_on_listing(tmp_path, monkeypatch):
    fixture = seed(tmp_path)
    registry = ProjectRegistry(fixture.home / "projects")
    scope = ReadScope(None)

    def run():
        return scoped_usage(fixture.home, registry, scope, session=None, since="7d", by="model",
                            resident=lambda _root: False)

    try:
        result, unresolved = run()
        assert not unresolved and usage_payload(result, scope="project", since="7d")["total"]["total_tokens"] == 374
        # a root whose meta.json cannot be read has no known project: the total is no longer exact
        (fixture.home / "sessions" / ("f" * 32)).mkdir()
        result, unresolved = run()
        payload = usage_payload(result, scope="project", since="7d", scope_unresolved=unresolved)
        assert unresolved, "an unreadable root left the scoped total exact"
        assert payload["coverage"]["partial"] and payload["total"]["total_tokens"] is None
        assert [row["total_tokens"] for row in payload["rows"]] == [330, 44]  # rows cover only visible roots

        real = os.listdir

        def refuse(path):
            if isinstance(path, int) or os.fspath(path).endswith("sessions"):
                raise PermissionError("denied")
            return real(path)

        monkeypatch.setattr(os, "listdir", refuse)
        with pytest.raises(ProtocolError) as refused:
            run()
        assert refused.value.descriptor is ErrorDescriptor.STATE_READ_UNAVAILABLE
    finally:
        registry._storage_lease.close()


async def _hello(client, features: list[str], role: str = "controller") -> dict:
    params = {"protocol_version": "1.2", "features": features}
    if role == "observer":
        params |= {"role": "observer", "features": ["serve_observers", *features]}
    return (await client.request("hello", "hello", params))["result"]


@pytest.mark.platform
@pytest.mark.asyncio
async def test_serve_usage_query_scope_paging_auth_and_slash(tmp_path):
    fixture = await asyncio.to_thread(seed, tmp_path)
    contract = await ServeContract.start(tmp_path, "unix")
    try:
        plain = await contract.connect("controller")
        assert "usage_query" not in (await _hello(plain, []))["capabilities"]["requests"]
        assert (await plain.request("u", "usage_query", {}))["error"]["code"] == -32601
        attached = (await plain.request("new", "new_session", {}))["result"]["session"]["session_id"]
        unnegotiated = await plain.request("s", "slash_run", {"session_id": attached, "text": "/usage"})
        assert unnegotiated["result"] == {"kind": "client_only", "name": "usage"}
        await plain.close()

        observer = await contract.connect("observer")
        hello = await _hello(observer, ["usage_read_v1"], role="observer")
        assert "usage_query" not in hello["capabilities"]["requests"]
        assert (await observer.request("o", "usage_query", {}))["error"]["code"] == -32008
        await observer.close()

        ctrl = await contract.connect("controller")
        hello = await _hello(ctrl, ["usage_read_v1"])
        assert "usage_read_v1" in hello["capabilities"]["features"]
        assert "usage_query" in hello["capabilities"]["requests"]
        raw = await ctrl.request_raw("q", "usage_query", {"by": "model"})
        _no_leak(raw, fixture)
        result = json.loads(raw)["result"]
        # only the visible root and its child: the other project's root is filtered before grouping
        assert result["scope"] == "project" and result["account_attribution"] == "unavailable"
        assert [(row["key"]["model"], row["requests"]) for row in result["rows"]] == [("model-a", 2), ("model-b", 1)]
        assert result["total"]["total_tokens"] == 374 and result["coverage"]["readable_logs"] == 3  # with plain's new session
        assert not result["coverage"]["partial"] and result["next_cursor"] is None

        first = (await ctrl.request("p1", "usage_query", {"by": "model", "limit": 1}))["result"]
        assert [row["key"]["model"] for row in first["rows"]] == ["model-a"] and first["total"] == result["total"]
        second = (await ctrl.request("p2", "usage_query", {"by": "model", "limit": 1, "cursor": first["next_cursor"]}))
        assert [row["key"]["model"] for row in second["result"]["rows"]] == ["model-b"]
        assert second["result"]["next_cursor"] is None and second["result"]["total"] == result["total"]
        # a cursor is bound to its params; forged, foreign, oversized, and lifetime-without-session fail
        for bad in (
            {"by": "session", "cursor": first["next_cursor"]}, {"cursor": "Zm9yZ2Vk"}, {"limit": 201},
            {"since": "all"}, {"since": "400d"}, {"by": "account"}, {"unknown": 1},
        ):
            reply = await ctrl.request("bad", "usage_query", bad)
            assert reply["error"]["code"] == -32602, bad

        session = (await ctrl.request("s", "usage_query", {"session_id": fixture.visible, "since": None}))["result"]
        assert session["scope"] == "session" and session["total"]["requests"] == 3
        child = (await ctrl.request("c", "usage_query", {"session_id": f"{fixture.visible}:1", "by": "model"}))
        assert child["result"]["total"]["total_tokens"] == 44
        hidden = await ctrl.request_raw("h", "usage_query", {"session_id": fixture.hidden})
        missing = await ctrl.request_raw("m", "usage_query", {"session_id": "0" * 32})
        _no_leak(hidden.replace(fixture.hidden, ""), fixture)
        # hidden and missing are indistinguishable apart from the echoed id
        assert hidden.replace(fixture.hidden, "0" * 32).replace('"h"', '"m"') == missing
        assert json.loads(missing)["error"]["data"]["session_id"] == "0" * 32

        attached = (await ctrl.request("new", "new_session", {}))["result"]["session"]["session_id"]
        fleet = await ctrl.request_raw("sf", "slash_run", {"session_id": attached, "text": "/usage fleet --by model"})
        _no_leak(fleet, fixture)
        text = json.loads(fleet)["result"]["text"]
        assert "[authorized project]" in text and "codex/model-a" in text and "total tokens 374" in text
        own = (await ctrl.request("so", "slash_run", {"session_id": attached, "text": "/usage"}))["result"]
        assert own["kind"] == "output" and f"[viewed session {attached[:8]}]" in own["text"] and "no retained completions" in own["text"]
        listed = (await ctrl.request("l", "slash_list", {"session_id": attached}))["result"]["commands"]
        assert any(entry["name"] == "usage" and not entry["client_only"] for entry in listed)
        await ctrl.close()
    finally:
        await contract.close()
