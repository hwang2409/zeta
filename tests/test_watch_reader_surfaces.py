from __future__ import annotations

import asyncio
import sys
from contextlib import nullcontext
from contextvars import ContextVar
from io import StringIO
from threading import Event, get_ident

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.storage_homes import initialize_storage_home
from tests.test_server_child_run_events_routes import _close, _open
from tests.test_tui_child_view import (
    _enter_child,
    _return_to_root,
    _terminal_text,
    _wait_for_screen,
    _wait_until,
)
from tests.test_watch_authority import ATTEMPT, RUN_GRANT, Provider
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import AdmittedWatchInput
from zeta.protocol.types import MessageOrigin, user_message_for_turn
from zeta.runtime.loop import AgentLoop
from zeta.session_incarnation import current_owner
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp
from zeta.watch import reader, service
from zeta.watch.effects import WatchEffects
from zeta.watch.input import result_message
from zeta.watch.ledger import new_operation_id
from zeta.watch.references import WatchOwner

pytest_plugins = ("tests.support.socket_fixtures",)


def _seed_detached(store):
    session_id = store.session_id
    run = f"{session_id}:1"
    with ConversationStore(store.session_dir / "agents", session_id="1") as child:
        child.start_agent_lifecycle(
            handle=run, started_at="2026-01-01T00:00:00+00:00", depth=1,
            agent_type="general", description="detached owner", model="offline",
        )
        child.append_message(user_message_for_turn("detached transcript", origin=MessageOrigin.USER))
    lease = store._storage_lease
    root = current_owner(lease.home, session_id)
    assert root is not None
    owner = WatchOwner(root, run)
    spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
    pending = {"selector": "child", "handle": f"{run}:1"}
    grant = {"principal": "host", "audience": "host_owner", "github": RUN_GRANT.binding()}
    result = {**spec, "head_sha": "a" * 40, "conclusion": "failure",
              "first_failing_test": "unavailable", "jobs": []}
    with owner.open(lease) as ledger:
        child_row, = ledger.register(new_operation_id(), (pending,), {"principal": "host"}, publish_refs=lambda _: None)
        awaiting, = ledger.register(new_operation_id(), (spec,), grant, publish_refs=lambda _: None)
        assert ledger.settle(awaiting, result)
        refused, = ledger.register(new_operation_id(), (spec,), grant, publish_refs=lambda _: None)
        hidden, = ledger.register(new_operation_id(), (spec,), {**grant, "github": {}}, publish_refs=lambda _: None)
        for row in (refused, hidden):
            assert ledger.settle(row, result)
        [settled] = ledger.records(lambda row: row.watch_id == refused.watch_id)
        assert ledger.set_admission(settled, "watch_no_capacity") is not None
        accepted, = ledger.register(new_operation_id(), (spec,), grant, publish_refs=lambda _: None)
        assert ledger.settle(accepted, result)
        child_spec = {"selector": "child", "handle": f"{run}:2"}
        settled_child, = ledger.register(new_operation_id(), (child_spec,), {"principal": "host"}, publish_refs=lambda _: None)
        assert ledger.settle(settled_child, {**child_spec, "state": "completed"})
    with ConversationStore(store.session_dir / "agents", session_id="1", _must_exist=True) as child:
        data = {"kind": "watch_result", "origin": "notification", "result_id": accepted.watch_id,
                "owner": {"session_id": session_id, "incarnation_id": root.source_incarnation_id, "run_id": run},
                "scope": grant, "result": result}
        child._commit_delivery_input(AdmittedWatchInput(
            data, result_message(accepted.watch_id, result), ("codex", "offline"),
            child.conversation_generation, nullcontext,
        ))
    return run, {child_row.watch_id: "pending", awaiting.watch_id: "awaiting_admission",
                 refused.watch_id: "watch_no_capacity", accepted.watch_id: "accepted",
                 settled_child.watch_id: "settled"}, hidden.watch_id


@pytest.fixture
def offline_grant(monkeypatch):
    provider = Provider(RUN_GRANT)
    project = reader._project_owner

    def admitted(lease, session_id, run_id, **kwargs):
        effects = WatchEffects(lambda owner, spec: provider.issuer if owner.run == run_id and spec == ATTEMPT else None)
        return project(lease, session_id, run_id, effects=effects)

    # test-contract: seam supply fixture authority at the protected watch-side entry.
    monkeypatch.setattr(reader, "_project_owner", admitted)


@pytest.mark.platform
async def test_serve_lists_detached_exact_owner_without_result_or_mutation(tmp_path, offline_grant):
    serve = await _open(initialize_storage_home(tmp_path / "home"), "unix", FakeBackend([]), extra=("watch_v1",))
    try:
        run, expected, _ = await asyncio.to_thread(_seed_detached, serve.store)
        loop = serve.server.controllers.attached().runtime.loop
        assert loop._background_owner.loop_for_run(run) is None
        reply = await serve.controller.request(serve.request_id(), "watch", {"action": "list", "child_run_id": run})
        assert "result" in reply, "serve must list a durable child with no loop"
        rows = reply["result"]["watches"]
        assert {row["watch_id"]: row["state"] for row in rows} == expected
        assert all(set(row) <= {"watch_id", "spec", "state", "result_id", "result"} for row in rows)
        root = await serve.controller.request(serve.request_id(), "watch", {"action": "list"})
        assert root["result"]["watches"] == []
        refused = await serve.controller.request(serve.request_id(), "watch", {
            "action": "cancel", "child_run_id": run, "watch_id": next(iter(expected)),
        })
        assert "error" in refused
    finally:
        await _close(serve)


@pytest.mark.parametrize("check_io", [False, True])
async def test_terminal_lists_detached_exact_owner(tmp_path, monkeypatch, offline_grant, check_io):
    home = initialize_storage_home(tmp_path / "home")
    opened = await asyncio.to_thread(SessionManager(home).create, provider="claude", model="offline", cwd=tmp_path)
    try:
        run, expected, hidden = await asyncio.to_thread(_seed_detached, opened.store)
        loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
        app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
        output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            session = app._make_session()
            task = asyncio.create_task(app.run(session))
            try:
                await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
                await _enter_child(app, pipe, child_id="1")
                assert loop._background_owner.loop_for_run(run) is None
                with monkeypatch.context() as patch:
                    reads = []
                    if check_io:
                        nav = app._agent_navigation
                        ui = get_ident()
                        original = nav._cached_agent_metadata

                        def metadata(*args, **kwargs):
                            # Record only the lookup used to route a watch command.
                            if (get_ident() == ui and sys._getframe(1).f_code.co_name == "child_handle"
                                    and sys._getframe(2).f_code.co_name == "child_instance_id"
                                    and sys._getframe(3).f_code.co_name == "slash_watch"):
                                reads.append(args[0])
                            return original(*args, **kwargs)

                        # test-contract: seam detect lifecycle reads on the slash routing stack.
                        patch.setattr(nav, "_cached_agent_metadata", metadata)
                    output = []
                    publish = app._handle_slash_output

                    def capture(text):
                        output.append(text)
                        publish(text)

                    # test-contract: seam capture the actual slash response before terminal clipping.
                    patch.setattr(app, "_handle_slash_output", capture)
                    assert app._submit_input("/watch list")
                    await _wait_until(lambda: bool(output), what="watch slash completion")
                    if check_io:
                        assert not reads, "/watch list performed a lifecycle stat on the UI loop"
                    else:
                        assert all(key in output[0] and state in output[0] for key, state in expected.items()), output
                        assert hidden not in output[0]
                        await _wait_for_screen(app, "watch_no_capacity", "detached watch card")
            finally:
                app.request_exit()
                await await_or_fail(task, what="TUI shutdown")
    finally:
        opened.store.close()


@pytest.mark.parametrize("switch_owner", [False, True])
async def test_terminal_cannot_publish_old_watch_read_last(tmp_path, monkeypatch, offline_grant, switch_owner, request):
    home = initialize_storage_home(tmp_path / "home")
    opened = await asyncio.to_thread(SessionManager(home).create, provider="claude", model="offline", cwd=tmp_path)
    request.addfinalizer(opened.store.close)
    run, expected, _ = await asyncio.to_thread(_seed_detached, opened.store)
    blocked = next(key for key, state in expected.items() if state == "watch_no_capacity")
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    old_read = ContextVar("old watch read", default=False)
    read_captured, release = Event(), Event()
    real_list = service.WatchService.project

    def list_with_gate(watches, render):
        rows = real_list(watches, render)
        if old_read.get():
            read_captured.set()
            assert release.wait(hang_guard()), "test did not release the old watch read"
        return rows

    def reopen_admission():
        lease = opened.store._storage_lease
        owner = WatchOwner(current_owner(lease.home, opened.store.session_id), run)
        with owner.open(lease) as ledger:
            [row] = ledger.records(lambda row: row.watch_id == blocked)
            assert ledger.set_admission(row, None) is not None

    monkeypatch.setattr(service.WatchService, "project", list_with_gate)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        old = None
        try:
            await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "watch_no_capacity", "initial refusal card")
            token = old_read.set(True)
            old = asyncio.create_task(app._refresh_viewed_watch_projection())
            old_read.reset(token)
            await _wait_until(read_captured.is_set, what="old snapshot captured")
            await asyncio.to_thread(reopen_admission)
            if switch_owner:
                await _return_to_root(app, pipe)
                await _enter_child(app, pipe, child_id="1")
            await await_or_fail(app._refresh_viewed_watch_projection(), what="new watch snapshot")
            session.app.invalidate()
            assert "watch_no_capacity" not in await _terminal_text(app)
            release.set()
            await await_or_fail(old, what="old watch snapshot completed last")
            session.app.invalidate()
            assert "watch_no_capacity" not in await _terminal_text(app), "older snapshot republished the cleared refusal"
        finally:
            release.set()
            if old is not None:
                await await_or_fail(asyncio.gather(old, return_exceptions=True), what="old read cleanup")
            app.request_exit()
            await await_or_fail(task, what="TUI shutdown")
