from __future__ import annotations

import asyncio
import os
import sys
from contextlib import nullcontext
from contextvars import ContextVar
from io import StringIO
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output

from tests.support.fake_backend import FakeBackend, ScriptedTurn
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
from zeta.protocol.types import (
    MessageOrigin,
    StreamEventType,
    TextContent,
    ToolCall,
    user_message_for_turn,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.handlers.registry import watch as serve_watch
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

    def admitted(lease, session_id, run_id, *, resident=None, effects=None):
        effects = WatchEffects(lambda owner, spec: provider.issuer if owner.run == run_id and spec == ATTEMPT else None)
        return project(lease, session_id, run_id, resident=resident, effects=effects)

    # test-contract: seam supply fixture authority at the protected watch-side entry.
    monkeypatch.setattr(reader, "_project_owner", admitted)
    return provider


@pytest.mark.platform
async def test_serve_lists_detached_exact_owner_without_mutation(tmp_path, offline_grant):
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


def _external_watch_data(session_id: str, incarnation_id: str, run_id: str | None, watch_id: str) -> tuple[dict, dict]:
    spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
    grant = {"principal": "host", "audience": "host_owner", "github": RUN_GRANT.binding()}
    result = {
        **spec, "head_sha": "a" * 40, "conclusion": "failure",
        "first_failing_test": "unavailable", "jobs": [],
    }
    data = {
        "kind": "watch_result", "origin": "notification", "result_id": watch_id,
        "owner": {"session_id": session_id, "incarnation_id": incarnation_id, "run_id": run_id},
        "scope": grant, "result": result,
    }
    return data, result


def _seed_detached_child(store: ConversationStore, segments: tuple[int, ...]) -> tuple[str, dict[str, str], str]:
    session_id = store.session_id
    run = ":".join((session_id, *(str(part) for part in segments)))
    parent_dir = store.session_dir
    for part in segments[:-1]:
        parent_dir = parent_dir / "agents" / str(part)
    agents_dir = parent_dir / "agents"
    leaf = str(segments[-1])
    with ConversationStore(agents_dir, session_id=leaf) as child:
        child.start_agent_lifecycle(
            handle=run, started_at="2026-01-01T00:00:00+00:00", depth=len(segments),
            agent_type="general", description=f"detached {run}", model="offline",
        )
        child.append_message(user_message_for_turn(f"detached transcript {run}", origin=MessageOrigin.USER))
    lease = store._storage_lease
    root = current_owner(lease.home, session_id)
    assert root is not None
    owner = WatchOwner(root, run)
    spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
    pending = {"selector": "child", "handle": f"{run}:1"}
    grant = {"principal": "host", "audience": "host_owner", "github": RUN_GRANT.binding()}
    result = {
        **spec, "head_sha": "a" * 40, "conclusion": "failure",
        "first_failing_test": "unavailable", "jobs": [],
    }
    with owner.open(lease) as ledger:
        child_row, = ledger.register(new_operation_id(), (pending,), {"principal": "host"}, publish_refs=lambda _: None)
        awaiting, = ledger.register(new_operation_id(), (spec,), grant, publish_refs=lambda _: None)
        assert ledger.settle(awaiting, result)
        hidden, = ledger.register(new_operation_id(), (spec,), {**grant, "github": {}}, publish_refs=lambda _: None)
        assert ledger.settle(hidden, result)
    return run, {child_row.watch_id: "pending", awaiting.watch_id: "awaiting_admission"}, hidden.watch_id


async def test_terminal_change_notice_invalidates_blocked_scheduled_watch_read(
    tmp_path, monkeypatch, offline_grant, request,
):
    home = initialize_storage_home(tmp_path / "home")
    opened = await asyncio.to_thread(SessionManager(home).create, provider="claude", model="offline", cwd=tmp_path)
    request.addfinalizer(opened.store.close)
    run, expected, _ = await asyncio.to_thread(_seed_detached, opened.store)
    blocked = next(key for key, state in expected.items() if state == "watch_no_capacity")
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)

    old_read_blocked, release_old_read = Event(), Event()
    replacement_started, release_replacement = Event(), Event()
    call_count = 0
    real_list = service.WatchService.project

    def gated_list(watches, render):
        nonlocal call_count
        if watches.owner.run == run:
            call_count += 1
            current_call = call_count
            if current_call == 1:
                rows = real_list(watches, render)
                old_read_blocked.set()
                assert release_old_read.wait(hang_guard()), "test did not release blocked scheduled read"
                return rows
            if current_call == 2:
                replacement_started.set()
                assert release_replacement.wait(hang_guard()), "test did not release replacement read"
        return real_list(watches, render)

    def reopen_admission():
        lease = opened.store._storage_lease
        owner = WatchOwner(current_owner(lease.home, opened.store.session_id), run)
        with owner.open(lease) as ledger:
            [row] = ledger.records(lambda row: row.watch_id == blocked)
            assert ledger.set_admission(row, None) is not None

    observed_states: list[str] = []
    real_invalidate = app._invalidate_prompt

    def record_invalidate():
        for row in app._viewed_watch_rows():
            observed_states.append(row["state"])
        real_invalidate()

    monkeypatch.setattr(service.WatchService, "project", gated_list)
    # test-contract: seam observe every prompt invalidation for published watch states.
    monkeypatch.setattr(app, "_invalidate_prompt", record_invalidate)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
            await _enter_child(app, pipe, child_id="1")
            await _wait_until(old_read_blocked.is_set, what="scheduled watch read blocked")
            assert call_count == 1
            assert app._watch_projection_task is not None and not app._watch_projection_task.done()
            assert "watch_no_capacity" not in await _terminal_text(app)

            await asyncio.to_thread(reopen_admission)
            # Change notice arrives while the scheduled read is still blocked and
            # before the replacement read has started.
            loop._background_owner.watch_changed()
            release_old_read.set()
            await _wait_until(replacement_started.is_set, what="replacement watch read started")

            session.app.invalidate()
            assert "watch_no_capacity" not in await _terminal_text(app), (
                "blocked old read published refusal after change notice"
            )
            assert "watch_no_capacity" not in observed_states, (
                "blocked old read triggered a refusal paint before replacement finished"
            )

            release_replacement.set()
            await _wait_until(
                lambda: any(
                    row["watch_id"] == blocked and row["state"] == "awaiting_admission"
                    for row in app._viewed_watch_rows()
                ),
                what="replacement watch projection published",
            )
            session.app.invalidate()
            assert "watch_no_capacity" not in await _terminal_text(app)
            assert "watch_no_capacity" not in observed_states
        finally:
            release_old_read.set()
            release_replacement.set()
            app.request_exit()
            await await_or_fail(task, what="TUI shutdown")


async def test_model_watch_tool_lists_detached_child_without_mutation_route(tmp_path):
    home = initialize_storage_home(tmp_path / "home")
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="claude", model="offline", cwd=tmp_path)
    other = await asyncio.to_thread(manager.create, provider="claude", model="offline", cwd=tmp_path)
    try:
        run, expected, hidden = await asyncio.to_thread(_seed_detached, opened.store)
        sibling, _, _ = await asyncio.to_thread(_seed_detached_child, opened.store, (2,))
        grandchild, grandchild_expected, grandchild_hidden = await asyncio.to_thread(
            _seed_detached_child, opened.store, (2, 1),
        )
        pending_id = next(key for key, state in expected.items() if state == "pending")
        refused_id = next(key for key, state in expected.items() if state == "watch_no_capacity")
        grandchild_pending = next(key for key, state in grandchild_expected.items() if state == "pending")

        root_backend = FakeBackend([
            ScriptedTurn(tool_calls=[
                ToolCall(id="list-child", name="watch", arguments={"action": "list", "child_run_id": run}),
                ToolCall(id="list-root", name="watch", arguments={"action": "list"}),
                ToolCall(
                    id="cancel-child", name="watch",
                    arguments={"action": "cancel", "child_run_id": run, "watch_id": pending_id},
                ),
                ToolCall(
                    id="retry-child", name="watch",
                    arguments={"action": "retry", "child_run_id": run, "watch_id": refused_id},
                ),
                ToolCall(
                    id="register-child", name="watch",
                    arguments={
                        "action": "register", "child_run_id": run,
                        "spec": {"selector": "child", "handle": f"{run}:9"},
                    },
                ),
                ToolCall(
                    id="list-foreign", name="watch",
                    arguments={"action": "list", "child_run_id": f"{other.metadata.session_id}:1"},
                ),
                ToolCall(
                    id="list-missing", name="watch",
                    arguments={"action": "list", "child_run_id": f"{opened.metadata.session_id}:999"},
                ),
            ]),
            ScriptedTurn(content=[TextContent("checked watches")]),
        ])
        loop = AgentLoop(root_backend, opened.store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        try:
            assert loop._background_owner.loop_for_run(run) is None
            events = [event async for event in loop.run_turn("check child watches", origin=MessageOrigin.USER)]
            results = {
                event.tool_result.tool_call_id: event.tool_result
                for event in events
                if event.type == StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None
            }
            assert len(root_backend.calls) >= 1
            [watch_schema] = [schema for schema in root_backend.calls[0][1] if schema.get("name") == "watch"]
            assert "child_run_id" in watch_schema["parameters"]["properties"]

            listed = results["list-child"]
            assert not listed.is_error, listed.content
            rows = listed.structured_content["watches"]
            assert {row["watch_id"]: row["state"] for row in rows} == {
                key: state for key, state in expected.items() if state in {"pending", "settled"}
            }
            assert hidden not in {row["watch_id"] for row in rows}
            assert all(set(row) <= {"watch_id", "spec", "state", "result_id"} for row in rows)
            assert loop._background_owner.loop_for_run(run) is None

            root_listed = results["list-root"]
            assert not root_listed.is_error
            assert root_listed.structured_content["watches"] == []

            for refused_call in ("cancel-child", "retry-child", "register-child", "list-foreign", "list-missing"):
                assert results[refused_call].is_error, f"{refused_call} should be refused"

            def read_child_ledger(target_run: str):
                lease = opened.store._storage_lease
                owner = WatchOwner(current_owner(lease.home, opened.store.session_id), target_run)
                with owner.open(lease) as ledger:
                    return {row.watch_id: (row.state, row.admission) for row in ledger.records(lambda _: True)}

            after_root = await asyncio.to_thread(read_child_ledger, run)
            assert after_root[pending_id] == ("pending", None)
            assert after_root[refused_id] == ("settled", "watch_no_capacity")
            assert len(after_root) == len(expected) + 1  # expected + hidden, no new registration

            # Child loop bound through actual model tool: can list detached descendant,
            # cannot list sibling or mutate descendant.
            child_store = await asyncio.to_thread(
                ConversationStore, opened.store.session_dir / "agents", session_id="2", _must_exist=True,
            )
            try:
                child_backend = FakeBackend([
                    ScriptedTurn(tool_calls=[
                        ToolCall(id="child-list-sibling", name="watch", arguments={"action": "list", "child_run_id": run}),
                        ToolCall(
                            id="child-list-grandchild", name="watch",
                            arguments={"action": "list", "child_run_id": grandchild},
                        ),
                        ToolCall(
                            id="child-cancel-grandchild", name="watch",
                            arguments={"action": "cancel", "child_run_id": grandchild, "watch_id": grandchild_pending},
                        ),
                    ]),
                    ScriptedTurn(content=[TextContent("child checked")]),
                ])
                child_loop = AgentLoop(
                    child_backend, child_store, skill_catalog=SkillCatalog.empty(),
                    skip_mcp_mount=True, agent_depth=1, agent_instance_id=sibling,
                    background_owner=loop._background_owner,
                )
                try:
                    child_events = [
                        event async for event in child_loop.run_turn("check descendant watches", origin=MessageOrigin.USER)
                    ]
                    child_results = {
                        event.tool_result.tool_call_id: event.tool_result
                        for event in child_events
                        if event.type == StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None
                    }
                    assert child_results["child-list-sibling"].is_error
                    assert child_results["child-cancel-grandchild"].is_error
                    desc = child_results["child-list-grandchild"]
                    assert not desc.is_error, desc.content
                    desc_rows = desc.structured_content["watches"]
                    assert {row["watch_id"]: row["state"] for row in desc_rows} == {grandchild_pending: "pending"}
                    assert grandchild_hidden not in {row["watch_id"] for row in desc_rows}
                    grandchild_ledger = await asyncio.to_thread(read_child_ledger, grandchild)
                    assert grandchild_ledger[grandchild_pending] == ("pending", None)
                finally:
                    await child_loop.close()
            finally:
                child_store.close()
        finally:
            await loop.close()
    finally:
        other.store.close()
        opened.store.close()


async def test_live_watch_status_uses_resident_fold_without_transcript_replay(
    tmp_path, monkeypatch, offline_grant, request,
):
    home = initialize_storage_home(tmp_path / "home")
    opened = await asyncio.to_thread(SessionManager(home).create, provider="claude", model="offline", cwd=tmp_path)
    request.addfinalizer(opened.store.close)
    session_id = opened.metadata.session_id
    lease = opened.store._storage_lease
    root = current_owner(home, session_id)
    assert root is not None

    def seed_root_watches():
        owner = WatchOwner(root, None)
        spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
        grant = {"principal": "host", "audience": "host_owner", "github": RUN_GRANT.binding()}
        result = {
            **spec, "head_sha": "a" * 40, "conclusion": "failure",
            "first_failing_test": "unavailable", "jobs": [],
        }
        with owner.open(lease) as ledger:
            first, = ledger.register(new_operation_id(), (spec,), grant, publish_refs=lambda _: None)
            assert ledger.settle(first, result)
            second, = ledger.register(new_operation_id(), (spec,), grant, publish_refs=lambda _: None)
            assert ledger.settle(second, result)
        return first.watch_id, second.watch_id

    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
    controller = SimpleNamespace(runtime=SimpleNamespace(loop=loop, session_id=session_id))
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)

    replays: list[object] = []
    real_sync = ConversationStore._sync_observer_snapshot

    def counted_sync(store, *args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == "accepted_watch_ids":
                replays.append(store.session_dir)
                break
            frame = frame.f_back
        return real_sync(store, *args, **kwargs)

    # test-contract: seam count observer transcript replays triggered by watch status reads.
    monkeypatch.setattr(ConversationStore, "_sync_observer_snapshot", counted_sync)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
            # Seed after startup reconcile so both watches remain awaiting_admission until committed below.
            first_id, second_id = await asyncio.to_thread(seed_root_watches)
            for _ in range(3):
                await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI live refresh")
                serve_rows = (await serve_watch(None, None, {"action": "list"}, controller))["watches"]
                tui_rows = app._viewed_watch_rows()
                assert {row["watch_id"]: row["state"] for row in tui_rows} == {
                    first_id: "awaiting_admission", second_id: "awaiting_admission",
                }
                assert {row["watch_id"]: row["state"] for row in serve_rows} == {
                    first_id: "awaiting_admission", second_id: "awaiting_admission",
                }
            slash_before = await app.slash_watch("list")
            assert f"{first_id}  awaiting_admission" in slash_before
            assert len(replays) == 0, f"live resident status replayed transcript {len(replays)} times"

            # Commit acceptance on the live resident store: both surfaces update with zero replays.
            data1, result1 = _external_watch_data(session_id, root.source_incarnation_id, None, first_id)
            await opened.store.commit_delivery_input(AdmittedWatchInput(
                data1, result_message(first_id, result1), ("codex", "offline"),
                opened.store.conversation_generation, nullcontext,
            ))
            for _ in range(2):
                await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI live refresh after commit")
                serve_rows = (await serve_watch(None, None, {"action": "list"}, controller))["watches"]
                tui_rows = app._viewed_watch_rows()
                assert {row["watch_id"]: row["state"] for row in tui_rows} == {
                    first_id: "accepted", second_id: "awaiting_admission",
                }
                assert {row["watch_id"]: row["state"] for row in serve_rows} == {
                    first_id: "accepted", second_id: "awaiting_admission",
                }
            assert any(row["watch_id"] == first_id and row.get("result_id") == first_id for row in serve_rows)
            assert len(replays) == 0, f"live resident commit still replayed transcript {len(replays)} times"

            # An external commit landing on disk before the resident store refreshes must still project.
            data2, result2 = _external_watch_data(session_id, root.source_incarnation_id, None, second_id)

            def commit_externally():
                with ConversationStore(
                    opened.store.root_dir, session_id=session_id, _storage_lease=lease,
                    _execution_lease=opened.store.execution_lease,
                    _must_exist=True, _mutation_target=True,
                ) as external:
                    external._commit_delivery_input(AdmittedWatchInput(
                        data2, result_message(second_id, result2), ("codex", "offline"),
                        external.conversation_generation, nullcontext,
                    ))

            await asyncio.to_thread(commit_externally)
            await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI refresh after external commit")
            serve_after = (await serve_watch(None, None, {"action": "list"}, controller))["watches"]
            assert {row["watch_id"]: row["state"] for row in app._viewed_watch_rows()} == {
                first_id: "accepted", second_id: "accepted",
            }
            assert {row["watch_id"]: row["state"] for row in serve_after} == {
                first_id: "accepted", second_id: "accepted",
            }
            assert len(replays) == 1, f"expected single detached validation for external commit, got {len(replays)}"

            # Live child loop registered on BackgroundAgentOwner also uses its exact resident fold without replay.
            child_run, child_expected, _ = await asyncio.to_thread(_seed_detached_child, opened.store, (1,))
            child_awaiting = next(key for key, state in child_expected.items() if state == "awaiting_admission")
            child_store = await asyncio.to_thread(
                ConversationStore, opened.store.session_dir / "agents", session_id="1", _must_exist=True,
            )
            child_loop = AgentLoop(
                FakeBackend([]), child_store, skill_catalog=SkillCatalog.empty(),
                skip_mcp_mount=True, agent_depth=1, agent_instance_id=child_run,
                background_owner=loop._background_owner,
            )
            loop._background_owner.attach_loop(child_loop)
            try:
                for _ in range(2):
                    child_serve = (
                        await serve_watch(None, None, {"action": "list", "child_run_id": child_run}, controller)
                    )["watches"]
                    assert {row["watch_id"]: row["state"] for row in child_serve} == child_expected
                assert len(replays) == 1, f"live child resident status replayed transcript: {len(replays)}"

                child_data, child_result = _external_watch_data(
                    session_id, root.source_incarnation_id, child_run, child_awaiting,
                )
                await child_store.commit_delivery_input(AdmittedWatchInput(
                    child_data, result_message(child_awaiting, child_result), ("codex", "offline"),
                    child_store.conversation_generation, nullcontext,
                ))
                child_serve_after = (
                    await serve_watch(None, None, {"action": "list", "child_run_id": child_run}, controller)
                )["watches"]
                expected_child_after = {**child_expected, child_awaiting: "accepted"}
                assert {row["watch_id"]: row["state"] for row in child_serve_after} == expected_child_after
                assert len(replays) == 1, f"live child resident commit replayed transcript: {len(replays)}"
            finally:
                loop._background_owner.unregister(child_run)
                await child_loop.close()
                child_store.close()
        finally:
            app.request_exit()
            await await_or_fail(task, what="TUI shutdown")


async def test_detached_watch_status_reuses_projection_and_invalidates_on_commit(
    tmp_path, monkeypatch, offline_grant, request,
):
    home = initialize_storage_home(tmp_path / "home")
    opened = await asyncio.to_thread(SessionManager(home).create, provider="claude", model="offline", cwd=tmp_path)
    request.addfinalizer(opened.store.close)
    session_id = opened.metadata.session_id
    run, expected, _ = await asyncio.to_thread(_seed_detached, opened.store)
    awaiting_id = next(key for key, state in expected.items() if state == "awaiting_admission")
    child_dir = opened.store.session_dir / "agents" / "1"
    conv_path = child_dir / "conversation.jsonl"

    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
    controller = SimpleNamespace(runtime=SimpleNamespace(loop=loop, session_id=session_id))
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)

    replays: list[object] = []
    real_sync = ConversationStore._sync_observer_snapshot

    def counted_sync(store, *args, **kwargs):
        if store.session_dir == child_dir:
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code.co_name == "accepted_watch_ids":
                    replays.append(store.session_dir)
                    break
                frame = frame.f_back
        return real_sync(store, *args, **kwargs)

    # test-contract: seam count observer transcript replays triggered by watch status reads.
    monkeypatch.setattr(ConversationStore, "_sync_observer_snapshot", counted_sync)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "watch_no_capacity", "initial detached watch card")
            assert loop._background_owner.loop_for_run(run) is None

            for _ in range(3):
                await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI detached refresh")
                serve_rows = (
                    await serve_watch(None, None, {"action": "list", "child_run_id": run}, controller)
                )["watches"]
                assert {row["watch_id"]: row["state"] for row in app._viewed_watch_rows()} == expected
                assert {row["watch_id"]: row["state"] for row in serve_rows} == expected
            slash_output = await app.slash_watch("list")
            assert f"{awaiting_id}  awaiting_admission" in slash_output
            assert len(replays) == 1, f"repeated detached refreshes replayed transcript {len(replays)} times"

            before_bytes = conv_path.read_bytes()
            root = current_owner(home, session_id)
            assert root is not None
            data, result = _external_watch_data(session_id, root.source_incarnation_id, run, awaiting_id)

            def commit_detached_acceptance():
                with ConversationStore(opened.store.session_dir / "agents", session_id="1", _must_exist=True) as child:
                    child._commit_delivery_input(AdmittedWatchInput(
                        data, result_message(awaiting_id, result), ("codex", "offline"),
                        child.conversation_generation, nullcontext,
                    ))

            await asyncio.to_thread(commit_detached_acceptance)
            expected_accepted = {**expected, awaiting_id: "accepted"}
            for _ in range(3):
                await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI refresh after detached commit")
                serve_rows = (
                    await serve_watch(None, None, {"action": "list", "child_run_id": run}, controller)
                )["watches"]
                assert {row["watch_id"]: row["state"] for row in app._viewed_watch_rows()} == expected_accepted
                assert {row["watch_id"]: row["state"] for row in serve_rows} == expected_accepted
            assert any(row["watch_id"] == awaiting_id and row.get("result_id") == awaiting_id for row in serve_rows)
            assert len(replays) == 2, f"expected one replay after detached commit, got {len(replays)}"

            # Same-size, same-inode, forged-mtime rewrite must still invalidate the cached projection.
            def rewrite_same_size_same_mtime():
                committed_stat = os.stat(conv_path)
                target_size = committed_stat.st_size
                pad = 16
                for _ in range(4):
                    conv_path.write_bytes(before_bytes)
                    with ConversationStore(opened.store.session_dir / "agents", session_id="1", _must_exist=True) as child:
                        child.append_message(user_message_for_turn("x" * pad, origin=MessageOrigin.USER))
                    delta = target_size - conv_path.stat().st_size
                    if delta == 0:
                        break
                    pad += delta
                    assert pad > 0
                rewritten = conv_path.read_bytes()
                assert len(rewritten) == target_size
                # Keep the same inode by truncating/writing in place, then restore exact mtime.
                with open(conv_path, "r+b") as handle:
                    handle.seek(0)
                    handle.write(rewritten)
                    handle.truncate(target_size)
                os.utime(conv_path, ns=(committed_stat.st_atime_ns, committed_stat.st_mtime_ns))
                after_stat = os.stat(conv_path)
                assert (after_stat.st_dev, after_stat.st_ino, after_stat.st_size, after_stat.st_mtime_ns) == (
                    committed_stat.st_dev, committed_stat.st_ino, committed_stat.st_size, committed_stat.st_mtime_ns,
                )

            await asyncio.to_thread(rewrite_same_size_same_mtime)
            await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI refresh after forged-mtime rewrite")
            serve_after = (
                await serve_watch(None, None, {"action": "list", "child_run_id": run}, controller)
            )["watches"]
            assert {row["watch_id"]: row["state"] for row in app._viewed_watch_rows()} == expected
            assert {row["watch_id"]: row["state"] for row in serve_after} == expected
            assert len(replays) == 3, f"expected invalidation on forged-mtime rewrite, got {len(replays)}"

            # A cached acceptance lookup must not bypass the current grant.
            offline_grant.current = False
            offline_grant.issuer.invalidate()
            await await_or_fail(app._refresh_viewed_watch_projection(), what="TUI refresh after grant revocation")
            serve_revoked = (
                await serve_watch(None, None, {"action": "list", "child_run_id": run}, controller)
            )["watches"]
            children = {key: state for key, state in expected.items() if state in {"pending", "settled"}}
            assert {row["watch_id"]: row["state"] for row in app._viewed_watch_rows()} == children
            assert {row["watch_id"]: row["state"] for row in serve_revoked} == children
            assert len(replays) == 3

        finally:
            app.request_exit()
            await await_or_fail(task, what="TUI shutdown")
