from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import sys
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, close_owned_app
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from zeta.acp.session import NEON_CHOICES, ACPSession
from zeta.agent import runner
from zeta.agent.child_run_owner import ChildRunTransitionOwner
from zeta.core import session_files
from zeta.core.approval import ApprovalDecision, BashApprovalBatch
from zeta.core.session_tree_budget import BudgetLimits, SessionTreeBudget
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.providers.completion import owned_completion
from zeta.storage_format import advance
from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability
from zeta.tui.app import TUIApp
from zeta.tui.fork_session import OwnedApproval, _approval_card
from zeta.tui.render import render_event

pytest_plugins = ("tests.support.socket_fixtures",)
_FEATURES = ("agent_run_catalog_v1", "child_run_control_v1", "child_run_events", "child_run_history", "child_runs")


class _GatedChild:
    model = "offline"

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.backend = FakeBackend([
            ScriptedTurn(tool_calls=[ToolCall("finish-child", "finish", {
                "status": "done", "summary": "child finished",
            })]),
            ScriptedTurn([TextContent("parent noted completion")]),
        ])

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.started.set()
        await await_or_fail(self.release.wait(), what="release child completion")
        async for event in FakeBackend.complete.__wrapped__(self.backend, messages, tool_schemas):
            yield event


class _AnsweredBackend(FakeBackend):
    def __init__(self, turns):
        super().__init__(turns)
        self.answered = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        try:
            async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
                yield event
        finally:  # the consumer closes the stream after MESSAGE_END
            self.answered.set()


@asynccontextmanager
async def _session(tmp_path, backend):
    server = replay_server(tmp_path, "unix", lambda *_args: (backend, "offline"))
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        await negotiate(client, extra=_FEATURES, protocol_version="1.2")
        result = await client.request(2, "new_session", {"provider": "codex"})
        assert "result" in result, result
        yield server, client, result["result"]["session"]["session_id"]


@pytest.mark.asyncio
async def test_child_control_rejects_observer_and_invalid_inputs_before_persistence(tmp_path):
    backend = FakeBackend([])
    async with _session(tmp_path, backend) as (server, controller, session_id):
        store = server.controllers.attached().runtime.loop.store
        head = store.active_branch_head_id()
        observer = await connect_replay(server, "unix")
        try:
            await negotiate(observer, observer=True, extra=_FEATURES, protocol_version="1.2")
            for index, method in enumerate(("child_run_spawn", "child_run_cancel"), 3):
                reply = await observer.request(index, method, {"unknown": "invalid"})
                assert reply["error"]["code"] == -32008
                assert reply["error"]["data"] == {
                    "code": "observer_read_only", "reason": "observer_read_only", "method": method,
                }
        finally:
            await observer.close()

        args = {"session_id": session_id, "agent_type": "general", "task": "test spawn"}
        for index, change in enumerate((
            {"agent_type": "unknown-preset"}, {"cwd": str(tmp_path / "missing")},
            {"model": "gemini-4-neon-high"}, {"tools": []}, {"background": False},
        ), 10):
            reply = await controller.request(index, "child_run_spawn", {**args, **change})
            assert reply["error"]["code"] == -32602
        for index, (method, params) in enumerate((
            ("child_run_spawn", args), ("child_run_cancel", {"run_id": f"{session_id}:1"}),
        ), 20):
            reply = await controller.request(index, method, {**params, "session_id": "other-session"})
            assert reply["error"]["code"] == -32003
            assert reply["error"]["data"]["reason"] == "session_mismatch"
        missing = await controller.request(22, "child_run_cancel", {
            "session_id": session_id, "run_id": f"{session_id}:1",
        })
        assert missing["error"]["code"] == -32012
        assert store.active_branch_head_id() == head
        assert not store.agent_children()
        assert not (store.session_dir / "agents").exists()


@pytest.mark.asyncio
async def test_serve_spawn_reports_required_profile_cwd(tmp_path):
    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "implementer.md").write_text(
        "---\nname: implementer\ndescription: implementation\nrequires_cwd: true\n"
        "---\nImplement.\n"
    )
    backend = FakeBackend([ScriptedTurn([TextContent("unexpected spawn")])])
    async with _session(tmp_path, backend) as (server, controller, session_id):
        reply = await controller.request(3, "child_run_spawn", {
            "session_id": session_id, "agent_type": "implementer", "task": "test spawn",
        })
        assert "error" in reply, "serve accepted a profile that requires cwd"
        assert reply["error"]["code"] == -32602
        assert reply["error"]["data"]["detail"] == (
            "agent error: preset 'implementer' requires cwd; pass the intended worktree path"
        )
        store = server.controllers.attached().runtime.loop.store
        assert not (store.session_dir / "agents").exists()
        assert not backend.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("winner", ["completed", "canceled"])
async def test_serve_spawn_lifecycle_and_cancel_race(tmp_path, monkeypatch, winner):
    backend = _GatedChild()
    async with _session(tmp_path, backend) as (server, controller, session_id):
        loop = server.controllers.attached().runtime.loop
        loop.explicit_finish = True
        # test-contract: seam make this run use the real explicit-finish fence
        catalog = loop.tool_registry.agent_catalog
        monkeypatch.setattr(loop.tool_registry, "agent_catalog", replace(catalog, agents=tuple(
            replace(preset, explicit_finish=True) if preset.name == "run" else preset
            for preset in catalog.agents
        )))
        sink = loop._background_event_sink
        output = StringIO()
        tui = TUIApp(loop, provider="codex", model="offline", console=Console(file=output))

        progress = []

        def render(card):
            console = Console(file=StringIO(), width=120)
            with console.capture() as rendered:
                console.print(card)
            return rendered.get()

        def publish(event):
            sink(event)
            tui._handle_background_event(event)

            if event.type is StreamEventType.TOOL_EXECUTION_UPDATE and tui._presenter.tool_region:
                progress.append(render(tui._presenter.tool_region.renderable))

        loop.set_background_event_sink(publish)
        try:
            joined = await controller.request(3, "session_history_and_subscribe", {"session_id": session_id})
            assert "result" in joined, joined
            response = await controller.request(4, "child_run_spawn", {
                "session_id": session_id, "agent_type": "run", "task": "inspect child lifecycle",
                "cwd": str(tmp_path),
            })
            assert "result" in response, response
            run_id = response["result"]["data"]["run_id"]
            assert response["result"] == {"data": {"accepted": True, "run_id": run_id}}
            await await_or_fail(backend.started.wait(), what="child enters model call")
            for kind in ("child_started", "child_progress"):
                frame = await controller.event(kind, {"run_id": run_id})
                assert frame["child"]["run_id"] == run_id
            listed = await controller.request(8, "child_run_list", {"session_id": session_id})
            assert [row["run_id"] for row in listed["result"]["runs"]] == [run_id]
            assert "inspect child lifecycle" in output.getvalue()
            assert "running" in output.getvalue()
            unit, = tui._presenter._tool_region_units.values()
            assert any("thinking" in snapshot for snapshot in progress)
            # test-contract: seam force finish to complete while cancellation is at the run owner
            original_cancel = ChildRunTransitionOwner.cancel

            async def finish_before_cancel(owner, reason):
                backend.release.set()
                await await_or_fail(loop._background_owner.wait(), what="finish wins")
                return await original_cancel(owner, reason)

            if winner == "completed":
                monkeypatch.setattr(ChildRunTransitionOwner, "cancel", finish_before_cancel)
            params = {"session_id": session_id, "run_id": run_id, "reason": "user_cancelled"}
            cancelled = await controller.request(5, "child_run_cancel", params)
            assert cancelled["result"]["data"]["state"] == (
                "completed" if winner == "completed" else "cancelling"
            ), cancelled
            ended = await controller.event("child_ended", {"run_id": run_id})
            assert ended["child"]["status"] == winner
            first = await controller.request(6, "child_run_cancel", params)
            second = await controller.request(7, "child_run_cancel", params)
            assert first["result"] == second["result"] == {
                "data": {"accepted": True, "run_id": run_id, "state": winner},
            }
            await await_or_fail(loop._background_owner.wait(), what="publish terminal TUI card")
            assert unit.finished
            # The expanded card shows the child transcript; collapse it for the receipt.
            assert winner in render(unit.card.toggle())
            history = await controller.request(9, "session_history", {"session_id": session_id})
            completion, = [row["notification"] for row in history["result"]["messages"]
                           if row.get("notification", {}).get("child_instance_id") == run_id]
            assert completion.get("harness") is None
            assert "(agy)" not in render(render_event(StreamEvent(
                StreamEventType.AGENT_NOTIFICATION, data=completion,
            )))
        finally:
            backend.release.set()
            loop.set_background_event_sink(sink)
            await close_owned_app(tui)


@pytest.mark.asyncio
async def test_child_follow_ups_recover_registry_without_owned_memory(tmp_path, monkeypatch, caplog):
    # An unbound session in a new home has neither a memory span nor a registry directory.
    monkeypatch.chdir(tmp_path)
    boundary = asyncio.Queue()
    release = asyncio.Queue()
    script = FakeBackend([ScriptedTurn([TextContent("ok")]) for _ in range(3)])
    registry_root = tmp_path / "projects"
    consume = runner.consume_child

    async def pause_at_boundary(child, *args, **kwargs):
        if not registry_root.exists():
            assert child.project_context_health.code == "project_registry_unavailable"
            assert "project_memory" not in child._skill_prompt_base().prompt_components
            registry_root.mkdir(mode=0o700)
        result = await consume(child, *args, **kwargs)
        boundary.put_nowait(child)
        await await_or_fail(release.get(), what="release child turn boundary")
        return result

    # test-contract: seam enqueue follow-ups between full runtime turns, not model calls.
    monkeypatch.setattr(runner, "consume_child", pause_at_boundary)
    async with _session(tmp_path, script) as (server, controller, session_id):
        parent = server.controllers.attached().runtime.loop
        parent.explicit_finish = True
        catalog = parent.tool_registry.agent_catalog
        monkeypatch.setattr(parent.tool_registry, "agent_catalog", replace(catalog, agents=tuple(
            replace(preset, explicit_finish=True) if preset.name == "run" else preset
            for preset in catalog.agents
        )))
        assert "project_memory" not in parent._skill_prompt_base().prompt_components
        assert not registry_root.exists()
        try:
            spawned = await controller.request(3, "child_run_spawn", {
                "session_id": session_id, "agent_type": "run", "task": "inspect fixture",
            })
            run_id = spawned["result"]["data"]["run_id"]
            child = await await_or_fail(boundary.get(), what="initial child turn")
            first, _ = script.calls[0]
            for request_id, task_attr in enumerate((
                "_project_context_read_task", "_project_context_prepare_task",
            ), 4):
                pending = getattr(child, task_attr)
                assert pending is not None
                await await_or_fail(asyncio.wait({pending}), what="child recovery stage")
                text = f"follow-up {request_id}"
                sent = await controller.request(request_id, "child_run_send", {
                    "session_id": session_id, "run_id": run_id, "text": text,
                })
                assert sent["result"] == {"accepted": True, "run_id": run_id}
                release.put_nowait(None)
                await await_or_fail(boundary.get(), what=text)
                messages, _ = script.calls[-1]
                assert any(TextContent(text) in message.content for message in messages)

            assert not any(
                record.getMessage() == "project context preparation failed"
                for record in caplog.records
            )
            assert child.project_context_health is None
            assert child._project_context_pending is None
            assert child._project_context_read_task is child._project_context_prepare_task is None
            assert messages[0] == first[0]
        finally:
            release.put_nowait(None)


@pytest.mark.asyncio
async def test_external_profile_uses_normal_child_controls_and_terminal_card(tmp_path, monkeypatch):
    import json
    import os
    import sys
    from pathlib import Path

    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "agy-fixture.md").write_text(
        "---\nname: agy-fixture\ndescription: offline external profile\nharness: agy\n"
        "accepts_follow_ups: true\n---\nOffline fixture.\n"
    )
    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"
    (tmp_path / "acp.json").write_text(json.dumps({"agents": {
        "agy": {"command": sys.executable, "args": [str(fixture), "follow_up"]},
    }}))

    def unexpected_backend(*args, **kwargs):
        pytest.fail("external child selected a native backend")

    # test-contract: seam a resolver call would violate the external execution contract
    monkeypatch.setattr(runner, "resolve_child_backend", unexpected_backend)
    async with _session(tmp_path, FakeBackend([])) as (server, client, session_id):
        loop = server.controllers.attached().runtime.loop
        sink = loop._background_event_sink
        output = StringIO()
        tui = TUIApp(loop, provider="codex", model="offline", console=Console(file=output))

        def publish(event):
            sink(event)
            tui._handle_background_event(event)

        loop.set_background_event_sink(publish)
        try:
            joined = await client.request(3, "session_history_and_subscribe", {"session_id": session_id})
            assert "result" in joined, joined
            scope = {"session_id": session_id}
            spawned = await client.request(4, "child_run_spawn", {
                **scope, "agent_type": "agy-fixture", "model": "gemini-4-neon-high", "task": "initial probe", "cwd": str(tmp_path),
            })
            assert "result" in spawned, spawned
            run_id = spawned["result"]["data"]["run_id"]
            started = await client.event("child_started", {"run_id": run_id})
            reply = await client.request(5, "child_run_list", scope)
            row, = reply["result"]["runs"]
            assert row["status"] == "running", row
            assert row["run_id"] == run_id and row["accepts_send"], row
            assert (row.get("execution_kind"), row.get("harness")) == ("external", "agy")
            assert (started["child"]["execution_kind"], started["child"]["harness"]) == ("external", "agy")
            journal = tmp_path / "wire.jsonl"

            async def wait_for_prompts(count):
                async with asyncio.timeout(10):
                    while True:
                        text = journal.read_text() if journal.exists() else ""
                        entries = [json.loads(line) for line in text.splitlines(keepends=True)
                                   if line.endswith("\n")]
                        prompts = [entry["frame"] for entry in entries
                                   if entry.get("frame", {}).get("method") == "session/prompt"]
                        if len(prompts) == count:
                            return entries, prompts
                        # test-contract: latency poll the fake's flushed wire journal
                        await asyncio.sleep(0.01)

            first_entries, _ = await wait_for_prompts(1)
            pid, = [entry["pid"] for entry in first_entries if "pid" in entry]
            # test-contract: durability inspect the committed descriptor, not a resident object
            saved = json.loads((loop.store.session_dir / "session_state.json").read_text())
            identity = saved["agent_children"][run_id]["resume"]["process"]
            assert identity["pid"] == identity["pgid"] == identity["sid"] == pid
            assert identity["birth"]
            sent = await client.request(6, "child_run_send", {**scope, "run_id": run_id, "text": "second probe"})
            assert "result" in sent, sent
            (tmp_path / "release-prompt").touch()
            _, prompts = await wait_for_prompts(2)
            assert "second probe" in prompts[-1]["params"]["prompt"][0]["text"]
            canceled = await client.request(7, "child_run_cancel", {**scope, "run_id": run_id})
            assert canceled["result"]["data"]["state"] == "cancelling", canceled
            ended = await client.event("child_ended", {"run_id": run_id})
            assert ended["child"]["status"] == "canceled", ended
            assert (ended["child"]["execution_kind"], ended["child"]["harness"]) == ("external", "agy")
            history = await client.request(8, "session_history_and_subscribe", scope)
            [replayed] = [msg["child"] for msg in history["result"]["messages"] if msg.get("event") == "child_started"]
            assert (replayed["execution_kind"], replayed["harness"]) == ("external", "agy")
            assert "initial probe" in output.getvalue()
            with pytest.raises(ProcessLookupError):
                os.killpg(pid, 0)
        finally:
            loop.set_background_event_sink(sink)
            await close_owned_app(tui)


@pytest.mark.asyncio
async def test_external_spawn_names_missing_dependency_and_fix(tmp_path, monkeypatch):
    from importlib import metadata

    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "agy-fixture.md").write_text(
        "---\nname: agy-fixture\ndescription: offline external profile\nharness: agy\n---\nOffline fixture.\n"
    )
    (tmp_path / "acp.json").write_text(json.dumps({"agents": {"agy": {"command": "false", "args": []}}}))
    # test-contract: seam a tool env installed before pyproject gained agent-client-protocol
    for name in ["acp", *(name for name in sys.modules if name.startswith("acp."))]:
        monkeypatch.setitem(sys.modules, name, None)
    for name in ("zeta.acp.client", "zeta.acp.session"):
        monkeypatch.delitem(sys.modules, name)
    version = metadata.version

    def installed(name):
        if name == "agent-client-protocol":
            raise metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(metadata, "version", installed)
    # the stale dist-info of a tool env installed before the dependency existed
    monkeypatch.setattr(metadata, "requires", lambda name: ["anyio>=4.16"])
    async with _session(tmp_path, FakeBackend([])) as (server, client, session_id):
        loop = server.controllers.attached().runtime.loop
        scope = {"session_id": session_id}
        joined = await client.request(3, "session_history_and_subscribe", scope)
        assert "result" in joined, joined
        spawned = await client.request(4, "child_run_spawn", {
            **scope, "agent_type": "agy-fixture", "model": "gemini-4-neon-high", "task": "probe", "cwd": str(tmp_path),
        })
        assert "result" in spawned, spawned
        ended = await client.event("child_ended", {"run_id": spawned["result"]["data"]["run_id"]})
        fix = f"uv pip install --python {shlex.quote(sys.executable)} 'agent-client-protocol==1.1.0'"
        assert fix in ended["child"]["final_result"], ended
        [notice] = loop.store.agent_notifications(pending_only=False)
        card = StringIO()
        Console(file=card, width=400).print(render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice.data)))
        assert fix in card.getvalue(), card.getvalue()


@pytest.mark.asyncio
async def test_external_agent_prompt_progress_matches_serve_and_tui(tmp_path, monkeypatch):
    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "agy-offline.md").write_text(
        "---\nname: agy-offline\ndescription: offline external profile\nharness: agy\n---\nOffline fixture.\n"
    )
    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"
    (tmp_path / "acp.json").write_text(json.dumps({"agents": {
        "agy": {"command": sys.executable, "args": [str(fixture), "follow_up"]},
    }}))
    model = "gemini-4-neon-low"
    task = "Inspect the offline project"
    call = ToolCall("external-progress", "agent", {
        "preset": "agy-offline", "prompt": task, "description": "offline probe",
        "background": True, "model": model, "cwd": str(tmp_path),
    })
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("delegated")]),
    ])
    dispatch = asyncio.Event()
    prompt = ACPSession.prompt

    async def observe_prompt(session, text, on_tool, on_text, *, sequence):
        dispatch.set()
        return await prompt(session, text, on_tool, on_text, sequence=sequence)

    # test-contract: seam synchronize on the production ACP dispatch boundary; the peer holds its reply
    monkeypatch.setattr(ACPSession, "prompt", observe_prompt)
    async with _session(tmp_path, backend) as (server, client, session_id):
        scope = {"session_id": session_id}
        joined = await client.request(3, "session_history_and_subscribe", scope)
        assert "result" in joined, joined
        loop = server.controllers.attached().runtime.loop
        tui = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), width=160))
        # test-contract: seam select the full-screen render target without starting a prompt session
        monkeypatch.setattr(tui, "_full_screen_active", lambda: True)
        release = tmp_path / "release-prompt"
        painted = asyncio.Event()

        def invalidate() -> None:
            tui._invalidate_background_prompt()
            painted.set()

        # The runtime's own child watch, with no spinner refresh: the parent turn is idle while the child runs.
        stop_watch = tui._presenter.watch_child_activity(session_id, invalidate)
        try:
            async with aclosing(loop.run_turn("delegate", origin=MessageOrigin.USER)) as events:
                async for event in events:
                    tui._handle_tool_event(event)
            await await_or_fail(dispatch.wait(), what="external prompt dispatch")
            started = await client.event("child_started")
            run_id = started["run_id"]
            assert (started["child"]["status"], started["child"]["current_step"]) == ("running", "starting")
            listed = await client.request(4, "child_run_list", scope)
            row, = listed["result"]["runs"]
            assert (row["run_id"], row["status"], row["model"]) == (run_id, "running", model)
            assert row["current_step"] == "turn 1: thinking", "serve must advance at external prompt dispatch"
            progress = await client.event("child_progress", {"run_id": run_id, "child.current_step": row["current_step"]})
            assert progress["child"]["model"] == model
            assert row["elapsed_seconds"] > started["child"]["elapsed_seconds"]
            replay = await client.request(5, "session_history_and_subscribe", scope)
            [snapshot] = [msg for msg in replay["result"]["messages"] if msg.get("event") == "child_progress"]
            assert (snapshot["run_id"], snapshot["child"]["current_step"]) == (run_id, row["current_step"])
            history = await client.request(6, "child_run_history", {**scope, "run_id": run_id})
            assert task in json.dumps(history["result"]["messages"])

            def card() -> list[str]:
                lines = [line.strip(" │") for line in Text.from_ansi(tui._transcript.render(160)).plain.splitlines()]
                header = next((i for i, line in enumerate(lines) if line.endswith(f"{model} · running")), None)
                # The TUI shows the progress age only once it is stale; a slow run may show it.
                body = [] if header is None else lines[header + 1:header + 5]
                return [line for line in body if not re.fullmatch(r"last progress .+ ago", line)][:3]

            # ZETA-95: the external child's durable progress age reaches serve.
            assert type(row["last_progress_at"]) is str and type(row["seconds_since_progress"]) is float, row
            body = [row["current_step"], "user: Offline fixture.", f"user: {task}"]

            while card() != body:
                painted.clear()
                await await_or_fail(painted.wait(), what=lambda: f"running card body {body}, got {card()}")

            release.touch()
            ended = await client.event("child_ended", {"run_id": run_id})
            assert ended["child"]["status"] == "completed"
            assert task in ended["child"]["final_result"]
        finally:
            release.touch()
            stop_watch()
            await close_owned_app(tui)


@asynccontextmanager
async def _external_session(tmp_path, scenario, task="offline probe", *, follow_ups=False, settings=None):
    if settings is not None:
        (tmp_path / "settings.toml").write_text(settings)
    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "external-fixture.md").write_text(
        "---\nname: external-fixture\ndescription: offline fixture\nharness: agy\n"
        + ("accepts_follow_ups: true\n" if follow_ups else "") + "---\nOffline fixture.\n"
    )
    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"
    (tmp_path / "acp.json").write_text(json.dumps({"agents": {
        "agy": {"command": sys.executable, "args": [str(fixture), "acp", scenario]},
    }}))
    backend = FakeBackend([ScriptedTurn([TextContent("noted")]) for _ in range(5)])
    spawn = {"agent_type": "external-fixture", "model": "gemini-4-neon-high", "task": task}
    async with _spawned(tmp_path, backend, spawn) as spawned:
        yield spawned


@asynccontextmanager
async def _spawned(tmp_path, backend, spawn):
    async with _session(tmp_path, backend) as (server, client, session_id):
        scope = {"session_id": session_id}
        joined = await client.request(3, "session_history_and_subscribe", scope)
        assert "result" in joined, joined
        loop = server.controllers.attached().runtime.loop
        output = StringIO()
        sink = loop._background_event_sink
        wake = loop._background_owner._wake_callback
        tui = TUIApp(loop, provider="codex", model="offline", console=Console(file=output, width=160))
        loop._background_owner.set_wake_callback(wake)

        def publish(event):
            sink(event)
            tui._handle_background_event(event)

        loop.set_background_event_sink(publish)
        try:
            result = await client.request(4, "child_run_spawn", {**scope, **spawn, "cwd": str(tmp_path)})
            assert "result" in result, result
            yield server, client, scope, result["result"]["data"]["run_id"], output, tui
        finally:
            loop.set_background_event_sink(sink)
            await close_owned_app(tui)


def _journal(tmp_path):
    path = tmp_path / "wire.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")] if path.exists() else []


_YOLO = "yolo = true\n"
_ENFORCED = "yolo = true\nenforce_approvals = true\n"
_DENY_RULE = '[approval]\ndeny = ["external_operation"]\n'


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "action", "selection", "settings"), [
    ("reordered", "approve", "odd-allow", None),
    ("reordered", "deny", "odd-deny", None),
    ("cancel", None, None, None),
    ("absent", "deny", None, None),
    ("ambiguous", "approve", None, None),
    ("duplicate", "approve", None, None),
    ("always", "approve", None, None),
    ("unknown", None, None, None),
    # allow mode answers the one offered allow_once like a zeta tool: no prompt, no approval record
    ("reordered", "auto", "odd-allow", _YOLO),
    # enforcement forces ask; without a usable allow_once, allow mode prompts and cancels as before
    ("reordered", "approve", "odd-allow", _ENFORCED),
    # a deny rule answers the one offered reject_once in every mode, like a zeta tool: no prompt
    ("reordered", "auto", "odd-deny", _DENY_RULE),
    ("reordered", "auto", "odd-deny", _YOLO + _DENY_RULE),
    ("reordered", "auto", "odd-deny", _ENFORCED + _DENY_RULE),
    # without one unambiguous reject_once, a denied request is cancelled, still without a prompt
    ("absent", "auto", None, _DENY_RULE),
    ("always", "auto", None, _YOLO + _DENY_RULE),
    # an ask rule still asks, even in allow mode
    ("reordered", "deny", "odd-deny", _YOLO + '[approval]\nask = ["external_operation"]\n'),
    # an allow rule allows like a zeta tool's, outside allow mode too
    ("reordered", "auto", "odd-allow", '[approval]\nallow = ["external_operation"]\n'),
    ("absent", "approve", None, _YOLO),
    ("ambiguous", "approve", None, _YOLO),
    ("always", "approve", None, _YOLO),
])
async def test_external_permission_uses_durable_approval(tmp_path, scenario, action, selection, settings):
    async with _external_session(tmp_path, f"controls-{scenario}", settings=settings) as (
        server, client, _scope, run_id, _output, _tui,
    ):
        await client.event("child_started", {"run_id": run_id})
        if action == "auto":
            while (event := await client.event())["event"] not in {"approval_request", "child_ended"}:
                pass
            assert event["event"] == "child_ended", "the operation was decided by the user, not by mode or rule"
            assert not await server.controllers.attached().runtime.loop.tool_registry.approval_policy.pending_requests()
            reply, = [entry["frame"] for entry in _journal(tmp_path) if entry.get("frame", {}).get("id") == 19]
            assert reply["result"]["outcome"] == (
                {"outcome": "selected", "optionId": selection} if selection else {"outcome": "cancelled"}
            )
            return
        if scenario != "unknown":
            approval = await client.event("approval_request")
            assert approval["agent_instance_id"] == run_id
            wire_id = approval["request_id"]
            args = approval["tool_call"]["arguments"]
            assert args["tool_call"]["rawInput"] == {"command": "fake-op"}
            assert args["tool_call"]["locations"] == [{"path": "sample.txt"}]
            assert args["tool_call"]["kind"] == "execute"
            if scenario == "reordered":
                control = server.controllers.attached().control
                request = control._approvals.state.records[control._approvals.core_key(wire_id)].request
                assert request.capability_resolved and request.subject == "Inspect workspace"
                output = StringIO()
                Console(file=output, width=160).print(_approval_card(
                    OwnedApproval(None, request), True, request.label, str(tmp_path),
                ))
                assert f"{run_id} (agy)" in output.getvalue()
                assert approval.get("harness") == "agy"
                assert "Inspect workspace" in output.getvalue()
                assert "always approve" not in output.getvalue()
                assert all(option["name"] in output.getvalue() for option in args["options"])
                assert [option["optionId"] for option in args["options"]] == [
                    "sticky-a", "odd-deny", "odd-allow", "sticky-r",
                ]
            if action:
                result = await client.request(5, action, {"request_id": wire_id})
                assert "result" in result, result
            else:
                (tmp_path / "release-control").touch()
            ended = await client.event("approval_end", {"request_id": wire_id})
            assert ended["data"]["decision"] == {"approve": "allow", "deny": "deny", None: "abort"}[action]
            loop = server.controllers.attached().runtime.loop
            assert not await loop.tool_registry.approval_policy.pending_requests()
        ended = await client.event("child_ended", {"run_id": run_id})
        reply, = [entry["frame"] for entry in _journal(tmp_path) if entry.get("frame", {}).get("id") == 19]
        if scenario == "unknown":
            assert ended["child"]["status"] == "failed"
            assert reply["error"]["code"] == -32602
        else:
            assert reply["result"]["outcome"] == (
                {"outcome": "selected", "optionId": selection} if selection else {"outcome": "cancelled"}
            )


_ALLOW_GIT_STATUS = '[approval]\nallow = ["external_operation(git status*)"]\n'
_DENY_RM = '[approval]\ndeny = ["external_operation(rm*)"]\n'


@pytest.mark.asyncio
@pytest.mark.parametrize(("settings", "command", "selection"), [
    # an allow rule allows an agy command only when every simple command in it matches
    (_ALLOW_GIT_STATUS, "git status", "odd-allow"),
    (_ALLOW_GIT_STATUS, "rm -rf x", None),
    (_ALLOW_GIT_STATUS, "git status; rm -rf x", None),
    # a deny rule denies an agy command when any simple command in it matches
    (_DENY_RM, "rm -rf x", "odd-deny"),
    (_DENY_RM, "ls && rm x", "odd-deny"),
    (_DENY_RM, "ls", None),
])
async def test_external_permission_rules_match_the_command(tmp_path, settings, command, selection):
    (tmp_path / "command-line").write_text(command)
    async with _external_session(tmp_path, "controls-command", settings=settings) as (
        _server, client, _scope, run_id, _output, _tui,
    ):
        await client.event("child_started", {"run_id": run_id})
        while (event := await client.event())["event"] not in {"approval_request", "child_ended"}:
            pass
        if selection is None:
            assert event["event"] == "approval_request", f"{command!r} was decided by a rule, not asked"
            assert event["tool_call"]["arguments"].get("subject") == command, "serve hides the subject"
            result = await client.request(5, "deny", {"request_id": event["request_id"]})
            assert "result" in result, result
            await client.event("child_ended", {"run_id": run_id})
            return
        assert event["event"] == "child_ended", f"{command!r} was asked, not decided by a rule"
        reply, = [entry["frame"] for entry in _journal(tmp_path) if entry.get("frame", {}).get("id") == 19]
        assert reply["result"]["outcome"] == {"outcome": "selected", "optionId": selection}


@pytest.mark.asyncio
async def test_always_on_an_external_command_remembers_only_that_command(tmp_path):
    (tmp_path / "command-line").write_text("git status")
    async with _external_session(tmp_path, "controls-command") as (
        server, client, _scope, run_id, _output, _tui,
    ):
        await client.event("child_started", {"run_id": run_id})
        approval = await client.event("approval_request")
        control = server.controllers.attached().control
        request = control._approvals.state.records[control._approvals.core_key(approval["request_id"])].request
        assert request.capability_resolved, "/always is not offered for a readable agy command"
        assert approval["tool_call"]["arguments"]["subject"] == "git status"
        output = StringIO()
        Console(file=output, width=160).print(_approval_card(
            OwnedApproval(None, request), True, request.label, str(tmp_path),
        ))
        assert "/always (only git status, this session)" in output.getvalue()
        assert "subject='git status'" in output.getvalue()
        policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
        assert str(policy.remember_allow(request)) == "external_operation(git status)"
        result = await client.request(5, "approve", {"request_id": approval["request_id"]})
        assert "result" in result, result
        await client.event("child_ended", {"run_id": run_id})

        # read after the behavior assertions above, so an older base still reaches them
        from zeta.tools.agent.approval import external_operation_subject

        def decide(line):
            call = {"kind": "execute", "title": line, "rawInput": {"CommandLine": line}}
            subject, _ = external_operation_subject({"title": line, "tool_call": call, "options": []})
            return policy.decide(ResolvedCapability(
                "external_operation", None, True, "subject", subject, ApprovalBinding.NONE, None, call,
            ))

        assert decide("git status") is ApprovalDecision.ALLOW
        assert decide("git status -s") is ApprovalDecision.ASK
        assert decide("git status; rm -rf x") is ApprovalDecision.ASK
        # a remembered subject with glob characters matches only itself
        remembered = policy.remember_allow(replace(request, subject="rm -rf *"))
        assert decide("rm -rf *") is ApprovalDecision.ALLOW
        assert decide("rm -rf x") is ApprovalDecision.ASK, f"{remembered} allows other commands"


@pytest.mark.parametrize(("call", "subject", "remembered"), [
    ({"kind": "execute", "title": "ls", "rawInput": {"CommandLine": "ls"}}, "ls", "ls"),
    ({"kind": "execute", "title": "List files", "rawInput": {"CommandLine": " "}}, "List files", "List files"),
    ({"kind": "execute", "title": "x", "rawInput": {"CommandLine": "git status && ls"}}, "git status && ls", None),
    ({"kind": "execute", "title": "x", "rawInput": {"CommandLine": "echo $(rm x)"}}, "echo $(rm x)", None),
    ({"kind": "edit", "title": "src/a.py"}, "edit:src/a.py", "edit:src/a.py"),
    ({"title": "Think"}, "other:Think", "other:Think"),
    # never rewritten: a hidden line or tail leaves the request unresolved
    ({"kind": "execute", "title": "x", "rawInput": {"CommandLine": "git status\nrm -rf x"}}, None, None),
    ({"kind": "execute", "title": "x", "rawInput": {"CommandLine": "ls " + "a" * 1000}}, None, None),
    ({"kind": "execute", "title": "", "rawInput": {}}, None, None),
])
def test_external_operation_subject(call, subject, remembered):
    from zeta.tools.agent.approval import external_operation_subject

    value, kept = external_operation_subject({"title": call["title"] or "external operation", "tool_call": call})
    assert (value.commands[0] if isinstance(value, BashApprovalBatch) else value) == subject
    assert isinstance(value, BashApprovalBatch) == (subject is not None and call.get("kind") == "execute")
    assert kept == remembered


@asynccontextmanager
async def _watched_agy_child(tmp_path, monkeypatch, scenario, settings=None):
    """Start one background agy child from a parent turn, with serve and the TUI card both watching."""
    if settings is not None:
        (tmp_path / "settings.toml").write_text(settings)
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "agy-offline.md").write_text(
        "---\nname: agy-offline\ndescription: offline external profile\nharness: agy\n---\nOffline fixture.\n"
    )
    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"
    (tmp_path / "acp.json").write_text(json.dumps({"agents": {
        "agy": {"command": sys.executable, "args": [str(fixture), scenario]},
    }}))
    call = ToolCall("external-step", "agent", {
        "preset": "agy-offline", "prompt": "Inspect", "description": "offline probe",
        "background": True, "model": "gemini-4-neon-low", "cwd": str(tmp_path),
    })
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("delegated")])])
    async with _session(tmp_path, backend) as (server, client, session_id):
        assert (await client.request(3, "session_history_and_subscribe", {"session_id": session_id}))["result"]
        loop = server.controllers.attached().runtime.loop
        sink = loop._background_event_sink
        tui = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), width=160))

        def publish(event):
            sink(event)
            tui._handle_background_event(event)

        # serve keeps its events (approval requests among them) while the TUI also renders them
        loop.set_background_event_sink(publish)
        # test-contract: seam select the full-screen render target without starting a prompt session
        monkeypatch.setattr(tui, "_full_screen_active", lambda: True)
        painted = asyncio.Event()
        paint = tui._invalidate_prompt

        def painted_prompt() -> None:
            paint()
            painted.set()

        # test-contract: seam observe the coalesced paint that follows the active-card refresh
        monkeypatch.setattr(tui, "_invalidate_prompt", painted_prompt)

        async def wait_card(text: str) -> str:
            while text not in (card := Text.from_ansi(tui._transcript.render(160)).plain):
                painted.clear()
                await await_or_fail(painted.wait(), what=lambda: f"card text {text!r}, got {card}")
            return card

        stop_watch = tui._presenter.watch_child_activity(session_id, tui._invalidate_background_prompt)
        try:
            async with aclosing(loop.run_turn("delegate", origin=MessageOrigin.USER)) as events:
                async for event in events:
                    tui._handle_tool_event(event)
            run_id = (await client.event("child_started"))["run_id"]
            yield server, client, {"session_id": session_id}, run_id, wait_card
        finally:
            for release in ("release-text", "release-step"):
                (tmp_path / release).touch()
            stop_watch()
            loop.set_background_event_sink(sink)
            await close_owned_app(tui)


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "settings", "step"), [
    ("tool-start", None, "turn 1: tool: external_operation Held inspection"),
    # a progress frame over the progress cap is shown cut, and the child still completes
    ("tool-oversize", None, "turn 1: tool: external_operation Held inspection [progress update truncated: 300000 bytes]"),
    # an auto-allowed operation the vendor never announced still shows once
    ("controls-reordered", _YOLO, "turn 1: tool: external_operation Inspect workspace"),
    # an operation a deny rule rejected without a prompt still shows, marked denied
    ("controls-reordered", _DENY_RULE, "turn 1: tool: external_operation Inspect workspace (denied)"),
    ("controls-absent", _DENY_RULE, "turn 1: tool: external_operation Inspect workspace (denied)"),
    # a denied operation the vendor already announced stays one step with its vendor title
    ("controls-announced", _DENY_RULE, "turn 1: tool: external_operation Inspect workspace"),
])
async def test_external_vendor_operation_shows_as_child_tool_step(tmp_path, monkeypatch, scenario, settings, step):
    (tmp_path / "hold-step").touch()
    async with _watched_agy_child(tmp_path, monkeypatch, scenario, settings) as (_server, client, _scope, run_id, wait_card):
        def steps() -> str:
            seen = [frame["params"].get("child", {}).get("current_step") for frame in client.buffered]
            return f"child step {step!r} (asked, not decided?); steps {seen}"

        progress = await await_or_fail(
            client.event("child_progress", {"run_id": run_id, "child.current_step": step}), what=steps,
        )
        assert progress["child"]["tool_count"] == 1
        await wait_card(step)
        (tmp_path / "release-step").touch()
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["status"] == "completed"
        assert ended["child"]["tool_count"] == 1
        assert "untrusted-wire-marker" not in json.dumps(list(client.buffered))


async def _tui_completion_history(tui, output):
    # Serve publishes child_ended when the receipt commits. TUI completion cards
    # appear at a turn boundary or on history load, not on that wire event.
    start = output.tell()
    await tui._rebuild_transcript_async()
    return Text.from_ansi(output.getvalue()[start:]).plain


@pytest.mark.asyncio
@pytest.mark.platform
async def test_external_frame_failure_preserves_partial_work(tmp_path):
    async with _external_session(tmp_path, "partial-frame-failure") as (
        _server, client, scope, run_id, output, tui,
    ):
        child = (await client.event("child_ended", {"run_id": run_id}))["child"]
        assert child["status"] == "failed"
        assert child["turns_used"] == 0
        assert child["tool_count"] == 1
        assert "acp_limit: inbound frame" in child["final_result"]
        assert (tmp_path / "inspection.txt").read_text() == "fixture artifact"
        assert "Inspection reached the artifact." in child["final_result"]
        assert str(tmp_path) in child["final_result"]
        listed = await client.request(5, "child_run_list", scope)
        [row] = listed["result"]["runs"]
        assert (row["run_id"], row["status"]) == (run_id, "failed")
        parent_history = await client.request(6, "session_history", scope)
        receipt = _completion(parent_history, run_id)
        assert "report_status" not in receipt
        card = await _tui_completion_history(tui, output)
        for projected in (child["final_result"], receipt["text"], card):
            assert "Partial report (unconfirmed): Inspection reached the artifact." in projected
            assert "acp_limit: inbound frame" in projected
            assert "[secret omitted]" in projected
            assert "fixturecredentialcanary1234" not in projected
            assert "[OAuth callback redacted]" in projected
            assert "oauthcallbackcanary5678" not in projected
            assert "reply-tail-canary" not in projected
            assert "raw-wire-canary" not in projected
        assert len(child["final_result"].encode()) < 2_000
        history = await client.request(7, "child_run_history", {**scope, "run_id": run_id})
        assert "Inspection reached the artifact." not in json.dumps(history["result"]["messages"])
        pid = next(row["pid"] for row in _journal(tmp_path) if "pid" in row)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.asyncio
@pytest.mark.platform
async def test_external_report_survives_normalized_reply_truncation(tmp_path):
    async with _external_session(tmp_path, "long-report") as (
        server, client, scope, run_id, output, tui,
    ):
        child = (await client.event("child_ended", {"run_id": run_id}))["child"]
        assert child["status"] == "failed"
        assert child["turns_used"] == 1
        assert "Closing report after long output." in child["final_result"]
        assert "Closing report after long output." in await _tui_completion_history(tui, output)
        history = await client.request(5, "child_run_history", {**scope, "run_id": run_id})
        messages = json.dumps(history["result"]["messages"], ensure_ascii=False)
        assert messages.count("Retained opening.") == 1
        assert "... [truncated: 2022 bytes]" in messages
        assert "Closing report after long output." not in messages
        # Serve history applies a second, smaller cap; inspect the durable reply
        # to verify the ACP prefix and its single marker before that projection.
        parent = server.controllers.attached().runtime.loop.store
        child_dir = parent.session_dir / "agents" / run_id.rsplit(":", 1)[-1]
        rows = [json.loads(line) for line in (child_dir / "conversation.jsonl").read_text().splitlines()]
        [reply] = [msg["content"][0]["text"] for row in rows if row["type"] == "message"
                   and (msg := row["data"]["message"])["role"] == "assistant"]
        opening = "Retained opening.\n"
        assert reply == opening + "é" * ((10_000 - len(opening)) // 2) + "\n[ACP reply truncated]"


@pytest.mark.asyncio
async def test_external_agent_text_streams_live_to_serve_and_tui(tmp_path, monkeypatch):
    async with _watched_agy_child(tmp_path, monkeypatch, "text-stream") as (server, client, scope, run_id, wait_card):
        observer = await connect_replay(server, "unix")
        try:
            await negotiate(observer, observer=True, extra=_FEATURES, protocol_version="1.2")
            assert "result" in await observer.request(2, "child_run_events", {**scope, "run_id": run_id})
            (tmp_path / "release-text").touch()
            # the vendor still holds its prompt open: the text is live, not the buffered final reply
            deltas = [
                (await observer.event("assistant_delta", {"agent_instance_id": run_id}))["delta"] for _ in range(2)
            ]
            assert deltas == ["live ", "part"]
            card = await wait_card("live part")
            assert "offline probe (agy) · " in card, card
            (tmp_path / "release-step").touch()
            message = await observer.event("assistant_message", {"agent_instance_id": run_id})
            assert json.dumps(message).count("live part done") == 1, message
        finally:
            await observer.close()
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["status"] == "completed"
        assert ended["child"]["final_result"].startswith("live part done · "), ended
        history = await client.request(5, "child_run_history", {**scope, "run_id": run_id})
        # the stored transcript keeps the reply once, as one message
        assert json.dumps(history["result"]["messages"]).count("live part") == 1, history


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "chunks", "stop", "question"), [
    ("streaming", ["QUES", "TION: Which input?\n"], "end_turn", "Which input?"),
    ("exact", ["QUESTION: Which input?"], "end_turn", "Which input?"),
    ("prefix", ["prose\nQUESTION: no"], "end_turn", None),
    ("suffix", ["QUESTION: no\nprose"], "end_turn", None),
    ("mixed", ["QUESTION: first\nQUESTION: second"], "end_turn", None),
    ("inline", ["QUESTION: first QUESTION: second"], "end_turn", None),
    ("indent", [" QUESTION: no"], "end_turn", None),
    ("extra-space", ["QUESTION:  no"], "end_turn", None),
    ("empty", ["QUESTION: "], "end_turn", None),
    ("incomplete", ["QUESTION:"], "end_turn", None),
    ("prefix-case", ["Question: no"], "end_turn", None),
    ("control", ["QUES\x00TION: no"], "end_turn", None),
    ("separator", ["QUESTION: no\u2028prose"], "end_turn", None),
    ("truncated", ["QUESTION: " + "x" * 10_100], "end_turn", None),
    ("non-final", ["QUESTION: no"], "max_tokens", None),
    ("tool-after", ["QUESTION: no"], "end_turn", None),
])
async def test_external_question_boundary(tmp_path, case, chunks, stop, question):
    async with _external_session(tmp_path, f"question-{case}", json.dumps([chunks, stop]), follow_ups=True) as (
        _server, client, scope, run_id, output, _tui,
    ):
        if case == "streaming":
            async with asyncio.timeout(10):
                while not any(row.get("ready") for row in _journal(tmp_path)):
                    # test-contract: latency poll the fake's flushed wire journal
                    await asyncio.sleep(0.01)
            history = await client.request(5, "session_history", scope)
            assert not _questions(history, run_id)
            assert "child question" not in output.getvalue().lower()
            (tmp_path / "release-question").touch()
        if question:
            event = await client.event("child_question")
            assert event["data"]["child_instance_id"] == run_id
            assert event["data"]["question"] == question
            Console(file=output, width=160, color_system=None).print(render_event(StreamEvent(
                StreamEventType.AGENT_NOTIFICATION, data=event["data"],
            )))
            assert f":{run_id.rsplit(':', 1)[-1]} (agy)" in output.getvalue()
            assert event["data"].get("harness") == "agy"
            assert question in output.getvalue()
            # The reply-prefix instruction (and its question id) is model text; the TUI card omits it.
            assert event["data"]["question_id"] not in output.getvalue()
            queued = await client.request(8, "child_run_send", {
                **scope, "run_id": run_id, "text": "ordinary follow-up",
            })
            assert "result" in queued, queued
            reply = await client.request(6, "child_run_send", {
                **scope, "run_id": run_id, "text": f"Re {event['data']['question_id']}: pick blue",
            })
            assert "result" in reply, reply
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["status"] == ("failed" if case == "non-final" else "completed"), ended
        history = await client.request(7, "session_history_and_subscribe", scope)
        questions = _questions(history, run_id)
        prompts = [row["frame"]["params"] for row in _journal(tmp_path)
                   if row.get("frame", {}).get("method") == "session/prompt"]
        if question:
            durable, = questions
            assert durable["question_id"] == event["data"]["question_id"]
            listed = await client.request(11, "child_run_list", scope)
            [row] = listed["result"]["runs"]
            assert (row["status"], row["execution_kind"], row["harness"]) == ("completed", "external", "agy")

            assert len(prompts) == 3
            assert "ordinary follow-up" in prompts[2]["prompt"][0]["text"]
            assert prompts[0]["sessionId"] == prompts[1]["sessionId"]
            assert "pick blue" in prompts[1]["prompt"][0]["text"]
        elif case == "non-final":
            assert not questions
            assert len(prompts) == 1
            assert ended["child"]["turns_used"] == 0
            assert "acp_limit: agent stopped: max_tokens" in ended["child"]["final_result"]
        else:
            # A complete reply, including a truncated display prefix, can get
            # a finish reminder but must not be mistaken for a question.
            assert not questions
            assert len(prompts) == 2
            assert "zeta-report" in prompts[1]["prompt"][0]["text"]


@pytest.mark.asyncio
async def test_one_shot_external_question_line_is_the_result(tmp_path):
    async with _external_session(tmp_path, "question-exact", json.dumps([["QUESTION: Which input?"], "end_turn"])) as (
        _server, client, scope, run_id, _output, _tui,
    ):
        while (event := await client.event())["event"] not in {"child_question", "child_ended"}:
            pass
        assert event["event"] == "child_ended", "a one-shot child must not hold for a parent answer"
        assert event["child"]["status"] == "completed", event
        assert "QUESTION: Which input?" in event["child"]["final_result"]
        assert not _questions(await client.request(5, "session_history", scope), run_id)


_REPORT = "work done\n\n```zeta-report\nstatus: done\nhead_sha: abc1234\nverdict: pass\nsummary: offline report\nsecond line\n```\n"
_REPORT_FIELDS = {"report_status": "done", "summary": "offline report\nsecond line", "head_sha": "abc1234", "verdict": "pass"}


def _completion(history, run_id):
    completion, = [notice for row in history["result"]["messages"]
                   if (notice := row.get("notification", {})).get("kind") == "agent_completion"
                   and notice.get("child_instance_id") == run_id]
    return completion


def _prompts(tmp_path):
    return [row["frame"]["params"]["prompt"][0]["text"] for row in _journal(tmp_path)
            if row.get("frame", {}).get("method") == "session/prompt"]


@pytest.mark.asyncio
async def test_external_child_idles_until_its_report_block(tmp_path):
    replies = ["first pass", "still working", _REPORT]
    async with _external_session(tmp_path, "script", json.dumps(replies), follow_ups=True) as (
        _server, client, scope, run_id, output, _tui,
    ):
        # the first reply has no report: one reminder turn, then the child waits for its parent
        idle = await client.event("child_idle", {"data.child_instance_id": run_id})
        assert "still working" in idle["data"]["text"], idle
        [row] = (await client.request(5, "child_run_list", scope))["result"]["runs"]
        assert (row["status"], row["accepts_send"]) == ("idle", True), row
        sent = await client.request(6, "child_run_send", {**scope, "run_id": run_id, "text": "please report"})
        assert "result" in sent, sent
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["status"] == "completed", ended
        completion = _completion(await client.request(7, "session_history", scope), run_id)
        assert {key: completion.get(key) for key in _REPORT_FIELDS} == _REPORT_FIELDS, completion
        Console(file=output, width=160, color_system=None).print(render_event(StreamEvent(
            StreamEventType.AGENT_NOTIFICATION, data=completion,
        )))
        assert "offline report" in output.getvalue()
    prompts = _prompts(tmp_path)
    assert len(prompts) == 3, prompts
    assert "zeta-report" in prompts[1] and "please report" in prompts[2]


@pytest.mark.asyncio
async def test_external_invalid_report_block_idles_and_cancel_ends_it(tmp_path):
    invalid = "done\n\n```zeta-report\nstatus: finished\nsummary: offline report\n```"
    async with _external_session(tmp_path, "script", json.dumps([invalid]), follow_ups=True) as (
        _server, client, scope, run_id, _output, _tui,
    ):
        idle = await client.event("child_idle", {"data.child_instance_id": run_id})
        # the parent sees why the block did not end the run
        assert "[zeta-report block invalid: status must be done, blocked, or failed]" in idle["data"]["text"], idle
        reply = await client.request(5, "child_run_cancel", {**scope, "run_id": run_id})
        assert "result" in reply, reply
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["status"] == "canceled", ended
    child = next((tmp_path / "sessions").glob("*/agents/1"))
    stored = (child / "conversation.jsonl").read_text()
    assert "zeta-report block invalid" not in stored, "the stored reply keeps the vendor's own text"


@pytest.mark.asyncio
async def test_one_shot_external_report_block_fills_the_report(tmp_path):
    async with _external_session(tmp_path, "script", json.dumps([_REPORT])) as (
        _server, client, scope, run_id, _output, _tui,
    ):
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["status"] == "completed", ended
        completion = _completion(await client.request(5, "session_history", scope), run_id)
        assert {key: completion.get(key) for key in _REPORT_FIELDS} == _REPORT_FIELDS, completion
    assert len(_prompts(tmp_path)) == 1


# row -> the profile capability every live row reports; terminal rows report false
_FOLLOW_UP_ROWS = {"native-follow-up": True, "native-one-shot": False, "external-one-shot": False, "external-opt-in": True}


@asynccontextmanager
async def _held_child(tmp_path, row):
    """Spawn one background child with its first turn held open."""
    if row.startswith("external"):
        async with _external_session(tmp_path, "follow_up", follow_ups=row == "external-opt-in") as spawned:
            try:
                yield spawned
            finally:
                (tmp_path / "release-prompt").touch()
        return
    gate = _GatedChild()
    gate.backend = FakeBackend([ScriptedTurn([TextContent(text)]) for text in ("child done", *["noted"] * 4)])
    agent_type = "general" if row == "native-follow-up" else "explore"
    async with _spawned(tmp_path, gate, {"agent_type": agent_type, "task": "offline probe"}) as spawned:
        try:
            yield spawned
        finally:
            gate.release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("row", list(_FOLLOW_UP_ROWS))
async def test_accepts_follow_ups_has_one_owner_on_every_surface(tmp_path, row):
    capability = _FOLLOW_UP_ROWS[row]
    async with _held_child(tmp_path, row) as (server, client, scope, run_id, output, tui):
        live = {"child_started": (await client.event("child_started", {"run_id": run_id}))["child"]}
        # every row holds its first model call open after this step
        live["child_progress"] = (await client.event("child_progress", {"run_id": run_id, "child.current_step": "turn 1: thinking"}))["child"]
        [live["child_run_list"]] = (await client.request(5, "child_run_list", scope))["result"]["runs"]
        assert live["child_run_list"]["status"] == "running", live
        assert live["child_run_list"]["accepts_send"] is capability, live
        history = (await client.request(6, "session_history_and_subscribe", scope))["result"]["messages"]
        for index, msg in enumerate(m for m in history if m.get("run_id") == run_id and m.get("event") in {"child_started", "child_progress"}):
            live[f"session_history {msg['event']} {index}"] = msg["child"]
        assert "session_history child_started 0" in live, history
        # child_run_events moves its connection's stream to the child, so it joins on an observer
        # test-contract: seam forget the cached live row so the join projects the durable row
        server.connections.child_runs._rows.pop(run_id)
        observer = await connect_replay(server, "unix")
        try:
            await negotiate(observer, observer=True, extra=_FEATURES, protocol_version="1.2")
            joined = await observer.request(2, "child_run_events", {**scope, "run_id": run_id})
            live["child_run_events.child"] = joined["result"]["child"]
        finally:
            await observer.close()
        catalog = (await client.request(8, "agent_run_catalog", {"root_session_id": scope["session_id"]}))["result"]["data"]["items"]
        [live["agent_run_catalog"]] = [item for item in catalog if item["run_id"] == run_id]
        store = server.controllers.attached().runtime.loop.store
        [marker] = [m for m in store.agent_children().values() if m.get("child_instance_id") == run_id]
        if not capability:
            refused = await client.request(9, "child_run_send", {**scope, "run_id": run_id, "text": "more"})
            assert refused["error"]["code"] == -32005, refused
            folder = server.controllers.attached().runtime.loop.store.session_dir / "agents" / run_id.rsplit(":", 1)[-1]
            if activated := tui._agent_navigation.transcript_control.activate(folder):
                await await_or_fail(activated, what="child view opens")
            assert await asyncio.to_thread(tui._submit_input, "more") is False
            assert "agent does not accept messages" in output.getvalue()
        cancelled = await client.request(10, "child_run_cancel", {**scope, "run_id": run_id, "reason": "user_cancelled"})
        assert "result" in cancelled, cancelled
        ended = {"child_ended": (await client.event("child_ended", {"run_id": run_id}))["child"]}
        for index, params in enumerate(frame["params"] for frame in client.buffered
                                       if frame.get("params", {}).get("event") == "child_progress"
                                       and frame["params"].get("run_id") == run_id):
            (live if params["child"]["status"] == "running" else ended)[f"child_progress {index}"] = params["child"]
        [ended["child_run_list"]] = (await client.request(11, "child_run_list", scope))["result"]["runs"]
        catalog = (await client.request(12, "agent_run_catalog", {"root_session_id": scope["session_id"]}))["result"]["data"]["items"]
        [ended["agent_run_catalog"]] = [item for item in catalog if item["run_id"] == run_id]
        history = (await client.request(13, "session_history_and_subscribe", scope))["result"]["messages"]
        [ended["session_history child_ended"]] = [m["child"] for m in history if m.get("run_id") == run_id and m.get("event") == "child_ended"]
        # a terminal child whose marker survives (parent crash before finish_agent_child) still refuses follow-ups
        store.register_agent_child(
            ToolCall.from_dict(marker["tool_call"]), child_session_path=marker["child_session_path"],
            description=marker["description"], background=True, child_instance_id=run_id, accepts_follow_ups=capability,
        )
        [ended["child_run_list with marker"]] = (await client.request(14, "child_run_list", scope))["result"]["runs"]
    assert {cell: child["accepts_follow_ups"] for cell, child in live.items()} == dict.fromkeys(live, capability)
    assert {cell: child["status"] for cell, child in ended.items()} == dict.fromkeys(ended, "canceled")
    assert {cell: child["accepts_follow_ups"] for cell, child in ended.items()} == dict.fromkeys(ended, False)


@pytest.mark.asyncio
async def test_child_run_events_joins_while_the_lifecycle_lookup_returns_its_replaced_inode(tmp_path, monkeypatch):
    # ZETA-475: Linux path lookup keeps returning a renamed-over file's old inode
    # (link count 0) until the rename finishes, so every retry of a lifecycle
    # read can open the replaced copy while the child's writer is preempted.
    async with _held_child(tmp_path, "native-follow-up") as (server, client, scope, run_id, _output, _tui):
        await client.event("child_progress", {"run_id": run_id, "child.current_step": "turn 1: thinking"})
        replaced: set[int] = set()
        real_open, real_fstat = session_files.open_created, os.fstat

        def open_created(name, *args, **kwargs):
            fd = real_open(name, *args, **kwargs)
            if name == "agent_lifecycle.json":
                replaced.add(fd)
            return fd

        def fstat(fd):
            info = real_fstat(fd)
            if fd not in replaced:
                return info
            replaced.discard(fd)
            values = list(info)
            values[3] = 0  # st_nlink
            return os.stat_result(values, {
                "st_atime_ns": info.st_atime_ns, "st_mtime_ns": info.st_mtime_ns, "st_ctime_ns": info.st_ctime_ns,
            })

        server.connections.child_runs._rows.pop(run_id)
        observer = await connect_replay(server, "unix")
        try:
            await negotiate(observer, observer=True, extra=_FEATURES, protocol_version="1.2")
            monkeypatch.setattr(session_files, "open_created", open_created)
            monkeypatch.setattr(session_files.os, "fstat", fstat)
            try:
                joined = await observer.request(2, "child_run_events", {**scope, "run_id": run_id})
            finally:
                monkeypatch.undo()
        finally:
            await observer.close()
        assert "result" in joined, joined
        assert (joined["result"]["child"]["run_id"], joined["result"]["child"]["status"]) == (run_id, "running"), joined


@pytest.mark.asyncio
async def test_one_shot_external_owner_loss_settles_failed(tmp_path):
    async with _external_session(tmp_path, "follow_up") as (_server, client, scope, run_id, _output, _tui):
        await client.event("child_progress", {"run_id": run_id, "child.current_step": "turn 1: thinking"})
    journal = tmp_path / "wire.jsonl"
    journal.unlink()
    server = replay_server(tmp_path, "unix", lambda *_: (FakeBackend([]), "offline"))
    await server.start()
    client = await connect_replay(server, "unix")
    try:
        await negotiate(client, extra=_FEATURES, protocol_version="1.2")
        assert "result" in await client.request(2, "resume", scope)
        loop = server.controllers.attached().runtime.loop
        await await_or_fail(loop._background_owner.wait(), what="one-shot recovery settles")
        assert not journal.exists(), "a one-shot child must not reopen its vendor session to idle"
        history = await client.request(3, "session_history", scope)
        completion, = [row["notification"] for row in history["result"]["messages"]
                       if row.get("notification", {}).get("child_instance_id") == run_id
                       and row["notification"].get("kind") == "agent_completion"]
        assert completion["status"] == "error" and "external_session_nonrecoverable" in completion["text"], completion
    finally:
        await client.close()
        await server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", ["exhausted", "available", "missing", "hang"])
async def test_external_quota_error_holds_until_reset_or_fails_with_reason(tmp_path, monkeypatch, usage):
    from zeta.acp import _child

    reset = "2030-01-01T03:00:00Z"
    fractions = {"exhausted": (0.4, 0), "available": (0.4, 0.9)}.get(usage, (0, 0))
    (tmp_path / "usage.json").write_text(json.dumps({"command": {"data": {"groups": [{"buckets": [
        {"id": "gemini-weekly", "remaining_fraction": fractions[0], "reset_time": reset},
        {"id": "gemini-5h", "remaining_fraction": fractions[1], "reset_time": reset},
    ]}]}}}))
    if usage == "missing":
        (tmp_path / "usage.json").unlink()
    if usage == "hang":
        (tmp_path / "usage-hang").touch()
        # test-contract: latency shrink the production usage deadline
        monkeypatch.setattr("zeta.acp.quota.USAGE_SECONDS", 0.2)
    waits = []

    def short_wait(until, now):
        waits.append(until)
        return 0.05

    # test-contract: latency the production hold waits until the reset; the test retries at once
    monkeypatch.setattr(_child, "subscription_limit_wait", short_wait, raising=False)
    async with _external_session(tmp_path, "agent-error") as (server, client, scope, run_id, _output, _tui):
        loop = server.controllers.attached().runtime.loop
        ended = await client.event("child_ended", {"run_id": run_id})
        history = await client.request(5, "session_history", scope)
        holds = [row["notification"] for row in history["result"]["messages"]
                 if row.get("notification", {}).get("kind") == "child_hold"]
        prompts = [entry for entry in _journal(tmp_path) if entry.get("frame", {}).get("method") == "session/prompt"]
        probes = [entry for entry in _journal(tmp_path) if entry.get("usage")]
        if usage == "exhausted":
            assert ended["child"]["status"] == "completed", ended
            assert len(prompts) == 2, "the held turn runs again in the same agy session after the reset"
            assert "after reset" in ended["child"]["final_result"], ended
            hold, = holds
            assert (hold["reason"], hold["provider"], hold["child_instance_id"]) == ("subscription_limit", "agy", run_id)
            assert hold["until"] == "2030-01-01T03:00:00+00:00"
            assert waits == [datetime(2030, 1, 1, 3, tzinfo=UTC).timestamp()]
            [notice] = [entry.data for entry in loop.store.agent_notifications(pending_only=False)
                        if entry.data.get("kind") == "child_hold"]
            card = StringIO()
            Console(file=card, width=400).print(render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice)))
            assert "subscription limit" in card.getvalue() and "agy" in card.getvalue(), card.getvalue()
        else:
            assert ended["child"]["status"] == "failed", ended
            assert len(prompts) == 1 and holds == [] and waits == []
            assert "acp_agent_error: code -32603: Internal error RESOURCE_EXHAUSTED" in ended["child"]["final_result"], ended
        assert len(probes) == 1, "one failed prompt runs agy usage once"


def _questions(history, run_id):
    return [notice for row in history["result"]["messages"]
            if (notice := row.get("notification", {})).get("kind") == "child_question"
            and notice["child_instance_id"] == run_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["cancel", "close", "overflow"])
@pytest.mark.parametrize("pending", ["permission", "question"])
async def test_external_pending_controls_settle(tmp_path, stop, pending):
    scenario = "controls-reordered" if pending == "permission" else "question-exact"
    if stop == "overflow":
        scenario = "controls-overflow" if pending == "permission" else "question-overflow"
    task = "offline probe" if pending == "permission" else json.dumps([["QUESTION: Pick?"], "end_turn"])
    async with _external_session(tmp_path, scenario, task, follow_ups=pending == "question") as (
        server, client, scope, run_id, output, _tui,
    ):
        parent = server.controllers.attached().runtime.loop.store
        child_dir = parent.session_dir / "agents" / run_id.rsplit(":", 1)[-1]
        if pending == "permission":
            event = await client.event("approval_request", {"agent_instance_id": run_id})
        else:
            event = await client.event("child_question", {"data.child_instance_id": run_id})
        if stop == "cancel":
            reply = await client.request(9, "child_run_cancel", {**scope, "run_id": run_id})
            assert "result" in reply, reply
            ended = await client.event("child_ended", {"run_id": run_id})
            assert ended["child"]["status"] == "canceled"
        elif stop == "overflow":
            (tmp_path / "release-overflow").touch()
            ended = None
            try:
                async with asyncio.timeout(3):
                    ended = await client.event("child_ended", {"run_id": run_id})
            except TimeoutError:
                pass
            assert ended is not None, "stderr overflow must end the child without parent input"
            assert ended["child"]["status"] == "failed", ended
            history = await client.request(10, "session_history", scope)
            completion, = [notice for row in history["result"]["messages"]
                           if (notice := row.get("notification", {})).get("kind") == "agent_completion"
                           and notice.get("child_instance_id") == run_id]
            assert "acp_limit: aggregate stderr" in completion["text"]
            Console(file=output, width=160).print(render_event(StreamEvent(
                StreamEventType.AGENT_NOTIFICATION, data=completion,
            )))
            assert "acp_limit: aggregate stderr" in output.getvalue()
            assert not (child_dir / "external-process.lock").exists()
        else:
            await server.close()
        rows = [json.loads(line) for line in (child_dir / "conversation.jsonl").read_text().splitlines()]
        if pending == "permission":
            request_id = event["tool_call"]["id"]
            end, = [row["data"] for row in rows if row["type"] == "approval_resolution"
                    and row["data"]["request_id"] == request_id]
            assert end["decision"] == "abort"
        else:
            states = [row["data"]["state"] for row in rows if row["type"] == "child_question_state"
                      and row["data"]["question_id"] == event["data"]["question_id"]]
            assert states == ["pending", "pending", "withdrawn"]


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("restriction", ["unrestricted", "budget", "policy"])
async def test_external_repeated_resume(tmp_path, monkeypatch, restriction):
    budgeted = restriction == "budget"
    if budgeted:
        advance(tmp_path, expected_epoch=0, target_epoch=16)
    def forbidden(*args, **kwargs):
        pytest.fail('native backend selected for external recovery')

    monkeypatch.setattr(runner, 'resolve_child_backend', forbidden)
    profiles = tmp_path / 'agents'
    profiles.mkdir()
    (profiles / 'agy-fixture.md').write_text(
        '---\nname: agy-fixture\ndescription: offline external profile\nharness: agy\n'
        'accepts_follow_ups: true\n---\nOffline fixture.\n'
    )
    fixture = Path(__file__).parent / 'fixtures' / 'acp_agent.py'
    def config(scenario):
        (tmp_path / 'acp.json').write_text(json.dumps({'agents': {
            'agy': {'command': sys.executable, 'args': [str(fixture), scenario]},
        }}))
    config('fixture-cycle')
    fake = _AnsweredBackend([ScriptedTurn([TextContent('noted')]) for _ in range(2)])
    async with _session(tmp_path, fake) as (server, client, sid):
        scope = {'session_id': sid}
        loop = server.controllers.attached().runtime.loop
        args = {
            "preset": "agy-fixture", "prompt": "offline start", "description": "offline start",
            "cwd": str(tmp_path), "background": True, "model": "gemini-4-neon-high",
        }
        call = ToolCall("neon-start", "agent", args)
        receipt = await runner.run_agent_tool(
            loop, call, args, runner.ToolAbortSignal(), None, runner.validated_tool_result, str,
        )
        run_id = receipt.get("structuredContent", {}).get("child_instance_id")
        assert run_id, "the normal agent tool must start the selected Neon child"
        folder = server.controllers.attached().runtime.loop.store.session_dir / 'agents' / run_id.split(':')[-1]
        lifecycle = folder / "agent_lifecycle.json"
        assert json.loads(lifecycle.read_bytes())["model"] == args["model"]
        log = folder / 'conversation.jsonl'
        async with asyncio.timeout(10):
            while not log.exists() or len(log.read_bytes().splitlines()) < 3:
                await asyncio.sleep(0.01)  # test-contract: latency poll the durable fake response
        if restriction == "policy":
            from zeta.core.delivery_tool_policy import PolicyRequest, PolicyRevision

            # Test a corrupt but structurally valid marker. Live spawn cannot make one.
            revision = PolicyRevision("0" * 32, sid, 1, 0, PolicyRequest.from_wire({"tools": []}).admit_send(), "0" * 64)
            loop.store.checkpoint_external_child(run_id, {"delivery_tool_policy": revision.to_stored()})
    source = log.read_bytes()
    assert not (folder / 'external-process.lock').exists()
    config('recover-load')
    journal = tmp_path / 'wire.jsonl'
    if budgeted:
        probe = replay_server(tmp_path, "unix", lambda *_: (fake, "offline"))
        async with AsyncExitStack() as cleanup:
            await probe.start()
            cleanup.push_async_callback(probe.close)
            client = await connect_replay(probe, "unix")
            cleanup.push_async_callback(client.close)
            await negotiate(client, extra=[*_FEATURES, "session_tree_budget_v1"], protocol_version="1.2")
            refused = await client.request(2, "resume", {**scope, "session_tree_budget": {
                "request_limit": 5, "token_limit": 500, "provider_turn_limit": 5,
            }})
            assert refused["error"]["code"] == -32004
            assert refused["error"]["data"] == {"code": "session_tree_budget_enable_busy"}
            assert log.read_bytes() == source
            assert not (folder.parent.parent / "session_tree_budget.json").exists()
        # Direct sidecar construction intentionally bypasses future enable rules.
        owner = SessionTreeBudget(tmp_path, sid, "a" * 32)
        await owner.create(BudgetLimits(5, 500, 5))
        def no_external_work(*args, **kwargs):
            pytest.fail("external selection or recorded-process inspection after refusal")
        from zeta.agent import resume_child
        monkeypatch.setattr(runner._ExternalChild, "select", no_external_work)
        monkeypatch.setattr(resume_child.tool_process_record, "check_interrupted_external_process", no_external_work)
    if restriction == "policy":
        from zeta.agent import resume_child

        def no_external_work(*args, **kwargs):
            pytest.fail("policy-marked recovery reached the external process seam")

        monkeypatch.setattr(runner._ExternalChild, "select", no_external_work)
        monkeypatch.setattr(resume_child.tool_process_record, "check_interrupted_external_process", no_external_work)
    for attempt in range(3 if restriction == "unrestricted" else 1):
        journal.unlink(missing_ok=True)
        server = replay_server(tmp_path, 'unix', lambda *_: (fake, 'offline'))
        await server.start()
        client = await connect_replay(server, 'unix')
        try:
            await negotiate(client, extra=_FEATURES, protocol_version='1.2')
            result = await client.request(2, 'resume', scope)
            assert 'result' in result
            loop = server.controllers.attached().runtime.loop
            if restriction == "policy":
                notices = loop.store.agent_completion_notifications_by_child()
                assert run_id in notices, "refusal must durably notify without a launch"
                completion = notices[run_id]
                assert completion.data["status"] == "error"
                assert completion.data["text"] == (
                    "delivery_tool_policy_external_harness: the external harness cannot be governed by delivery tool policy"
                )
                assert run_id not in loop.store.agent_children()
                assert not journal.exists()
                return
            if budgeted:
                code = "session_tree_budget_external_harness"
                message = "external harness child refused: session tree usage budget is configured"
                completion = loop.store.agent_completion_notifications_by_child()[run_id]
                assert completion.data["text"] == f"{code}: {message}"
                assert not journal.exists()
                receipt = await runner.run_agent_tool(
                    loop, ToolCall("refused-start", "agent", args), args,
                    runner.ToolAbortSignal(), None, runner.validated_tool_result, str,
                )
                assert receipt["structuredContent"]["error_code"] == code
                assert receipt["content"][0]["text"] == message
                assert not journal.exists()
                assert (await owner.snapshot()).used.requests == 0
                return
            listed = await client.request(3, 'child_run_list', scope)
            row, = listed['result']['runs']
            assert row['run_id'] == run_id and row['accepts_send']
            loop = server.controllers.attached().runtime.loop
            app = await asyncio.to_thread(
                TUIApp, loop, provider='codex', model='offline',
                zeta_home=tmp_path, console=Console(file=StringIO(), width=120),
            )
            nav = app._agent_navigation
            try:
                task = nav.transcript_control.activate(folder)
                if task:
                    await asyncio.wait_for(task, 10)
                assert nav.current_path == folder
                assert await asyncio.to_thread(nav.child_instance_id) == run_id
                assert (await asyncio.to_thread(nav._cached_agent_metadata, folder)).get('state') in {'running', 'idle'}
                frames = [line['frame'] for line in map(json.loads, journal.read_text().splitlines()) if 'frame' in line]
                records = sum(1 for _ in folder.rglob('external-process.lock'))
                pager = nav.transcript_control.history_pager
                units = len(app._viewed_transcript().units)
                assert [x['method'] for x in frames] == ['initialize', 'session/load', *['session/set_config_option'] * 2]
                assert [x['params']['value'] for x in frames[2:]] == list(NEON_CHOICES[args['model']])
                assert records == 1 and not fake.calls, "resume must not wake the parent model"
                if attempt == 2:
                    await client.request(4, 'session_history_and_subscribe', scope)
                    # the restored child keeps its report contract: a reply with no report block idles it
                    sent = await client.request(7, 'child_run_send', {**scope, 'run_id': run_id, 'text': 'any news'})
                    assert 'result' in sent, sent
                    while (event := await client.event())['event'] != 'child_ended' and not (
                        event['event'] == 'child_progress' and event['child']['turns_used'] == row['turns_used'] + 2
                        and event['child']['status'] == 'idle'
                    ):
                        pass
                    assert event['event'] == 'child_progress', 'a reply with no report block ended the restored child'
                    prompts = [line['frame']['params']['prompt'][0]['text'] for line in map(json.loads, journal.read_text().splitlines())
                               if line.get('frame', {}).get('method') == 'session/prompt']
                    assert len(prompts) == 2 and 'zeta-report' in prompts[1], prompts
                    # the idle notice wakes the parent once before the cancel below
                    await await_or_fail(fake.answered.wait(), what="idle wake reaches the model")
                    fake.answered.clear()
                    if (turn := app._active_task) is not None:
                        await await_or_fail(turn, what="parent idle wake turn ends")
                    result = await client.request(5, 'child_run_cancel', {**scope, 'run_id': run_id})
                    assert 'result' in result
                    ended = await client.event('child_ended', {'run_id': run_id})
                    assert (ended['child']['status'], ended['child']['model']) == ('canceled', args['model'])
                    assert run_id not in loop.store.agent_children()
                    history = await client.request(6, 'session_history', scope)
                    completion, = [row['notification'] for row in history['result']['messages']
                                   if row.get('notification', {}).get('child_instance_id') == run_id
                                   and row['notification'].get('kind') == 'agent_completion']
                    assert completion['model'] == args['model']
                    rendered = StringIO()
                    Console(file=rendered, width=160).print(render_event(StreamEvent(
                        StreamEventType.AGENT_NOTIFICATION, data=completion,
                    )))
                    assert rendered.getvalue().count(args['model']) == 1
                    # the canceled child's completion is a durable board-only root fact: it owes no parent wake
                    assert completion['child_category'] == 'canceled'
                    assert completion['child_disposition'] == 'board_only'
                    assert not loop.store.agent_notifications(), "a board-only completion must not stay pending"
                    (messages, _), = fake.calls
                    assert not any(completion['text'] in block.text for message in messages
                                   for block in message.content if isinstance(block, TextContent))
                if attempt < 2:
                    assert log.read_bytes() == source
                assert 0 < units <= pager.max_segment_rows and len(pager.pages) == 1
            finally:
                await close_owned_app(app)
        finally:
            await client.close()
            await server.close()
        assert not (folder / 'external-process.lock').exists()


def test_absent_child_model_opens_and_replays_as_harness_default(tmp_path):
    from zeta.core.child_runs import project_agent_status
    from zeta.core.store import ConversationStore

    handle = 'root:1'
    with ConversationStore(tmp_path, session_id='root') as root:
        root.append_agent_notification_if_absent({
            'kind': 'agent_completion', 'child_instance_id': handle,
            'child_session_path': str(tmp_path / '1'), 'description': 'Offline child',
            'status': 'completed', 'text': 'Offline result',
        })
        path = root.session_dir / 'conversation.jsonl'
        original = path.read_bytes()
    lifecycle = {
        'handle': handle, 'state': 'completed', 'started_at': '2026-12-01T00:00:00Z',
        'finished_at': '2026-12-01T00:00:01Z', 'turns_used': 1, 'tool_calls': 0,
        'depth': 1, 'current_step': 'finished', 'agent_type': 'general', 'description': 'Offline child',
    }
    with ConversationStore(tmp_path, session_id='root') as root:
        notice, = root.agent_notifications(pending_only=False)
        row = project_agent_status(lifecycle, handle, notifications=[notice])
        assert 'model' in row and row['model'] is None, 'old absent model projects as harness default'
        output = StringIO()
        Console(file=output).print(render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice.data)))
        assert 'default' in output.getvalue() and 'Offline result' in output.getvalue()
    assert path.read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.platform
async def test_external_child_authoritative_rows_match_without_capture(tmp_path):
    from zeta.telemetry.recorder import ObservationRecorder

    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"
    snapshots = []
    for capture in (False, True):
        home = tmp_path / str(capture)
        home.mkdir(mode=0o700)
        (home / "agents").mkdir()
        (home / "agents" / "agy-fixture.md").write_text(
            "---\nname: agy-fixture\ndescription: offline external profile\nharness: agy\n---\nOffline fixture.\n"
        )
        (home / "acp.json").write_text(json.dumps({"agents": {
            "agy": {"command": sys.executable, "args": [str(fixture), "ordinary"]},
        }}))
        async with _session(home, FakeBackend([])) as (server, client, session_id):
            loop = server.controllers.attached().runtime.loop
            # test-contract: seam enable capture at the existing runtime ownership interface
            loop.capture_recorder = ObservationRecorder.capture(home, session_id) if capture else None
            assert not capture or loop.capture_recorder is not None
            scope = {"session_id": session_id}
            assert "result" in await client.request(3, "session_history_and_subscribe", scope)
            spawned = await client.request(4, "child_run_spawn", {
                **scope, "agent_type": "agy-fixture", "model": "gemini-4-neon-high", "task": "inspect",
                "cwd": str(home),
            })
            run_id = spawned["result"]["data"]["run_id"]
            await client.event("child_ended", {"run_id": run_id})
            [transcript] = list((loop.store.session_dir / "agents").glob("*/conversation.jsonl"))
            rows = [json.loads(line) for line in transcript.read_text().splitlines()]
            snapshots.append(json.dumps(_normalize_external_rows(rows, home), sort_keys=True))
    baseline = Path(__file__).parent / "fixtures" / "external-child-transcript-3701687dd.json"
    assert snapshots[0] == snapshots[1]
    assert snapshots[0] == json.dumps(json.loads(baseline.read_text()), sort_keys=True)


def _normalize_external_rows(rows, home):
    ids = {row["id"]: f"entry-{i}" for i, row in enumerate(rows) if "id" in row}
    for row in rows:
        if row["type"] == "header":
            assert datetime.fromisoformat(row["data"]["created_at"]).tzinfo is not None
            row["data"]["created_at"] = "<timestamp>"
            assert Path(row["data"]["cwd"]).resolve() == home.resolve()
            row["data"]["cwd"] = "<fixture-home>"
        if "id" in row:
            row["id"] = ids[row["id"]]
        if row.get("parent_id") in ids:
            row["parent_id"] = ids[row["parent_id"]]
    return rows


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("held", [False, True])
async def test_socket_delivers_decision_but_never_stages_board_note(tmp_path, monkeypatch, held):
    from zeta.agent.pending_delivery import NotificationInput

    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    backend = FakeBackend([ScriptedTurn([TextContent("decision read")])])
    async with _session(tmp_path, backend) as (server, controller, session_id):
        loop = server.controllers.attached().runtime.loop
        flow = await loop._ensure_step_delivery()
        channel = loop._background_owner.conversation_channel
        common = {
            "child_instance_id": f"{session_id}:1", "child_session_path": str(tmp_path / "child"),
            "description": "worker", "status": "child_idle",
        }
        note = await channel.produce_to(None, NotificationInput(
            "child_idle", {**common, "child_category": "note", "text": "board marker only"},
        ))
        assert not flow.has_pending_edge
        assert not backend.calls
        with monkeypatch.context() as mp:
            if held:
                until = datetime.now(UTC) + timedelta(hours=1)
                # test-contract: seam hold the root account without provider credentials.
                mp.setattr(type(loop._notification_hold), "_held_until", staticmethod(lambda _: until))
            decision = await channel.produce_to(None, NotificationInput(
                "child_idle", {**common, "child_category": "decision", "text": "urgent decision marker"},
            ))
            if held:
                # test-contract: seam the real hold gate must defer the persisted edge.
                assert loop.notification_gated
                assert [row.id for row in loop.store.agent_notifications()] == [decision.entries[0].id]
                assert not backend.calls
        if held:
            loop._wake_consumer()  # account release retries the existing pending wake, not publication
        shown = await controller.event("child_idle", {"data.notification_id": decision.entries[0].id})
        assert shown["data"]["text"] == "urgent decision marker"
        await controller.event("agent_end", {"session_id": session_id})
        (messages, _), = backend.calls
        assert "urgent decision marker" in repr(messages)
        assert "board marker only" not in repr(messages)
        assert note.entries[0].id in {row.id for row in loop.store.agent_notifications(pending_only=False)}
        assert not loop.store.agent_notifications()
