from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from zeta.core.agent_progress import live_agent_lifecycle, publish_live_agent_lifecycle
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.server.server import ZetaServer


class _ObservedChildBackend(PerActorFakeBackend):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.follow_up_started = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        if any(
            isinstance(block, TextContent) and block.text == "continue"
            for message in messages
            for block in message.content
        ):
            self.follow_up_started.set()
        stream = PerActorFakeBackend.complete.__wrapped__(
            self, messages, tool_schemas
        )
        async for event in stream:
            yield event


async def _start_client(server: ZetaServer) -> ServeClient:
    await await_or_fail(server.start(), what="serve start")
    reader, writer = await await_or_fail(
        asyncio.open_unix_connection(str(server.socket_path)),
        what="Unix socket connect",
    )
    return ServeClient(reader=reader, writer=writer)


def _finished_child(
    root: ConversationStore,
    path: Path,
    *,
    local_id: str,
    run_id: str,
    depth: int,
) -> ConversationStore:
    child = ConversationStore(path, session_id=local_id)
    child.start_agent_lifecycle(
        handle=run_id,
        started_at="2026-11-08T00:00:00+00:00",
        depth=depth,
        agent_type="general",
        description=run_id,
    )
    child.finish_agent_lifecycle(
        "completed",
        final_result="done",
        turns_used=1,
        finished_at="2026-11-08T00:00:01+00:00",
    )
    call_id = f"call-{run_id}"
    call = ToolCall(
        call_id,
        "agent",
        {"prompt": "inspect", "description": run_id, "background": True},
    )
    root.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    root.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("done")],
            tool_result=ToolResult(
                call_id,
                "done",
                structured_content={
                    "child_session_path": str(child.session_dir),
                    "child_instance_id": run_id,
                },
            ),
        )
    )
    return child


def test_child_run_rows_keep_top_level_and_parent_identity(tmp_path: Path) -> None:
    from zeta.core.child_runs import child_run_rows

    root = ConversationStore(tmp_path / "sessions", session_id="top")
    direct = _finished_child(
        root,
        root.session_dir / "agents",
        local_id="1",
        run_id="top:1",
        depth=1,
    )
    nested = _finished_child(
        root,
        direct.session_dir / "agents",
        local_id="1",
        run_id="top:1:1",
        depth=2,
    )
    try:
        rows = child_run_rows(root)
        assert [(row["run_id"], row["parent_run_id"]) for row in rows] == [
            ("top:1", None),
            ("top:1:1", "top:1"),
        ]
        assert {row["session_id"] for row in rows} == {"top"}
    finally:
        nested.close()
        direct.close()
        root.close()


def test_child_run_tool_count_is_cumulative_across_follow_up_segments(
    tmp_path: Path,
) -> None:
    from zeta.core.child_runs import child_run_rows

    root = ConversationStore(tmp_path / "sessions", session_id="top")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    child.start_agent_lifecycle(
        handle="top:1",
        started_at="2026-11-08T00:00:00+00:00",
        depth=1,
        agent_type="general",
        description="worker",
    )
    call = ToolCall(
        "call-top:1",
        "agent",
        {"prompt": "inspect", "description": "worker", "background": True},
    )
    root.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    root.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("ok")],
            tool_result=ToolResult(
                "call-top:1",
                "ok",
                structured_content={
                    "child_session_path": str(child.session_dir),
                    "child_instance_id": "top:1",
                },
            ),
        )
    )
    running = frozenset({"top:1"})
    try:
        child.update_agent_lifecycle(
            turns_used=1, tool_calls=2, current_step="first", state="running"
        )
        [first] = child_run_rows(root, running_handles=running)
        assert first["tool_count"] == 2
        # a follow-up segment adds more tool calls; the whole-run total is
        # cumulative and must never decrease across the segment boundary.
        child.update_agent_lifecycle(
            turns_used=2, tool_calls=3, current_step="second", state="running"
        )
        [second] = child_run_rows(root, running_handles=running)
        assert second["tool_count"] == 5
        assert second["tool_count"] >= first["tool_count"]
    finally:
        child.close()
        root.close()


@pytest.mark.asyncio
async def test_child_run_methods_require_negotiated_feature_over_real_transport(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path / "home",
        cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {"protocol_version": "1.2"})
        listed = await client.request(
            "list",
            "child_run_list",
            {"session_id": "unused"},
        )
        sent = await client.request(
            "send",
            "child_run_send",
            {"session_id": "unused", "run_id": "unused:1", "text": "no"},
        )
        assert listed["error"]["code"] == -32601
        assert sent["error"]["code"] == -32601
    finally:
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_child_run_list_and_safe_point_send_over_real_transport(
    tmp_path: Path,
) -> None:
    child_call = ToolCall(
        "child",
        "agent",
        {
            "prompt": "child prompt",
            "description": "waiting child",
            "background": True,
        },
    )
    backend = _ObservedChildBackend(
        [
            ScriptedTurn(tool_calls=[child_call]),
            ScriptedTurn([TextContent("parent done")]),
        ],
        {
            "child prompt": [
                ScriptedTurn([TextContent("first answer")]),
                ScriptedTurn(
                    tool_calls=[
                        ToolCall(
                            "finish",
                            "finish",
                            {"status": "done", "summary": "follow-up received"},
                        )
                    ]
                ),
            ]
        },
        parent_prompt="start child",
        gated_child_call=1,
        parent_waits_for_children=False,
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path / "home",
        cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    client = await _start_client(server)
    observer_reader, observer_writer = await await_or_fail(
        asyncio.open_unix_connection(str(server.socket_path)),
        what="observer Unix socket connect",
    )
    observer = ServeClient(reader=observer_reader, writer=observer_writer)
    try:
        hello = await client.request(
            "hello",
            "hello",
            {"protocol_version": "1.2", "features": ["child_runs"]},
        )
        await observer.request(
            "observer-hello",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers", "child_runs"],
            },
        )
        created = await client.request(
            "new", "new_session", {"provider": "codex"}
        )
        session_id = created["result"]["session"]["session_id"]

        await client.request("start", "send", {"text": "start child"})
        await await_or_fail(
            backend.child_started["child prompt"].wait(),
            what="child model safe point",
        )
        run_id = f"{session_id}:1"
        root = server.controllers.attached().runtime.opened.store
        lifecycle_path = root.session_dir / "agents" / "1" / "agent_lifecycle.json"
        lifecycle = live_agent_lifecycle(lifecycle_path)
        assert lifecycle is not None
        account_status = {
            "account": "codex:first",
            "held": True,
            "usable_alternatives": 1,
            "cached_used_percent": 85.0,
        }
        # test-contract: seam seed a held snapshot while the child is gated
        publish_live_agent_lifecycle(lifecycle_path, {**lifecycle, "account_status": account_status})

        listed = await client.request(
            "list-before",
            "child_run_list",
            {"session_id": session_id},
        )
        observed = await observer.request(
            "observer-list",
            "child_run_list",
            {"session_id": session_id},
        )
        observer_sent = await observer.request(
            "observer-send-child",
            "child_run_send",
            {"session_id": session_id, "run_id": run_id, "text": "continue"},
        )
        sent = await client.request(
            "send-child",
            "child_run_send",
            {"session_id": session_id, "run_id": run_id, "text": "continue"},
        )
        assert "result" in listed and "result" in sent, {
            "list": listed,
            "send": sent,
        }
        assert hello["result"]["capabilities"]["features"] == ["child_runs"]
        assert observed["result"].keys() == listed["result"].keys()
        assert [
            {key: value for key, value in row.items() if key != "elapsed_seconds"}
            for row in observed["result"]["runs"]
        ] == [
            {key: value for key, value in row.items() if key != "elapsed_seconds"}
            for row in listed["result"]["runs"]
        ]
        assert observer_sent["error"] == {
            "code": -32008,
            "message": "method is unavailable to read-only observers",
            "data": {"code": "observer_read_only", "method": "child_run_send"},
        }
        [before] = listed["result"]["runs"]
        assert before["run_id"] == run_id
        assert before["session_id"] == session_id
        assert before["parent_run_id"] is None
        assert before["accepts_follow_ups"] is True
        assert before.get("accepts_send") is True, before
        assert "handle" not in before
        assert before.get("account_status") == account_status, "child_run_list must expose the held account"

        assert sent["result"] == {"accepted": True, "run_id": run_id}
        backend.release_children.set()
        await await_or_fail(
            backend.follow_up_started.wait(),
            what="safe-point child delivery",
        )

        listed_again = await client.request(
            "list-after",
            "child_run_list",
            {"session_id": session_id},
        )
        [after] = listed_again["result"]["runs"]
        assert after["run_id"] == run_id
        assert after["turns_used"] > before["turns_used"]
        assert after["tool_count"] >= before["tool_count"]
        owner = server.controllers.attached().runtime.loop._background_owner
        await await_or_fail(owner.wait(), what="follow-up child finishes")
        await _send_agrees_with_row(client, session_id, run_id, False, "finished-follow-up")
    finally:
        backend.release_children.set()
        await observer.close()
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_suspension_projection_and_recovered_notice_over_serve(tmp_path: Path) -> None:
    from zeta.agent.child_run_owner import ChildRunTransitionOwner
    from zeta.agent.turn_limit import append_child_start
    from zeta.core.agent_progress import post_child_progress
    from zeta.protocol.types import StreamEvent, StreamEventType

    server = ZetaServer(
        provider="codex", home=tmp_path / "home", cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    client = await _start_client(server)
    observer = None
    features = ["child_runs", "child_run_history", "child_run_events", "session_replay_seq"]
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": [*features, "child_recovery"],
        })
        reader, writer = await await_or_fail(asyncio.open_unix_connection(str(server.socket_path)), what="observer connect")
        observer = ServeClient(reader=reader, writer=writer)
        await observer.request("hello", "hello", {
            "protocol_version": "1.2", "role": "observer", "features": [*features, "serve_observers"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        control = server.controllers.attached()
        root = control.runtime.opened.store
        run_id = f"{session_id}:1"

        next_at = "2026-11-08T00:00:05+00:00"
        retry = {"retry_state": "retrying", "retry_started_at": "2026-11-08T00:00:00+00:00",
                     "retry_deadline_at": "2026-11-08T01:00:00+00:00", "retry_probe_at": next_at, "retry_step": 0,
                     "next_retry_at": next_at}

        def check_row(row, status):
            assert row["status"] == status
            assert row.get("next_retry_at") == (next_at if status == "suspended" else None)
            assert row.get("retry_state") == ("retrying" if status == "suspended" else None)

        def seed_child():
            with ConversationStore(root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease) as child:
                child.start_agent_lifecycle(handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1, agent_type="general", description="work")
                if getattr(child, "provider_recovery_enabled", False):
                    child.transition_agent_suspension(provider_retry=retry)
                else:
                    child.transition_agent_suspension(reason="normal_exit")
                return str(child.session_dir)

        path = await asyncio.to_thread(seed_child)
        from zeta.core.store._async_writes import (
            _AppendChildRecoveredCommand,
            _RegisterAgentChildCommand,
        )

        await root._commit_storage_command(_RegisterAgentChildCommand(
            tool_call=ToolCall("agent-call", "agent", {"background": True}),
            child_session_path=path, child_instance_id=run_id, description="work", background=True,
            agent_type="general", accepts_follow_ups=False, explicit_finish=False, turns_used=0,
        ))
        await append_child_start(root, run_id, None, "general", "work", accepts_follow_ups=False)
        peers = [(observer, "running"), (client, "suspended")]
        for peer, expected in peers:
            listed = await peer.request("list", "child_run_list", {"session_id": session_id})
            [row] = listed["result"]["runs"]
            check_row(row, expected)
            assert row.get("accepts_send") is False, row
            history = await peer.request("history", "child_run_events", {"session_id": session_id, "run_id": run_id})
            check_row(history["result"]["child"], expected)
            joined = await peer.request("baseline", "session_history_and_subscribe", {"session_id": session_id})
            [progress] = [row["child"] for row in joined["result"]["messages"] if row.get("event") == "child_progress"]
            check_row(progress, expected)
        # seeded without a live owner; the server refuses even though the row passes the client hint
        refused = await client.request("send-suspended", "child_run_send", {"session_id": session_id, "run_id": run_id, "text": "wake"})
        assert refused["error"]["code"] == -32005, refused

        def queued_prompts():
            with ConversationStore(root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease) as child:
                return child.pending_prompts()

        assert await asyncio.to_thread(queued_prompts) == [], "a refused send must not queue the message"

        def publish_progress():
            with ConversationStore(root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease) as child:
                lifecycle = child.agent_lifecycle()
                assert lifecycle is not None
                post_child_progress(child, lifecycle)

        await asyncio.to_thread(publish_progress)
        for peer, expected in peers:
            progress = await await_or_fail(peer.event("child_progress"), what="live suspended child progress")
            check_row(progress["child"], expected)
        for kind in ("child_suspended", "child_recovered"):
            suspension = {"code": "server_error", "text": "suspended: provider unavailable, retrying", "next_retry_at": next_at}
            notice, _ = await root._commit_storage_command(_AppendChildRecoveredCommand(
                run_id=run_id, episode=1, path=path, description="work",
                suspension=suspension if kind == "child_suspended" else None,
            ))
            await control.control._event(StreamEvent(StreamEventType.AGENT_NOTIFICATION,
                data={"notification_id": notice.id, **notice.data}, row_seq=notice.seq,
            ), session_id=session_id, background=True)
            frame = await await_or_fail(client.event(kind), what=f"serve {kind} notification")
            assert frame["data"]["logical_id"] == f"{kind.replace('_', '-')}:{run_id}:1"
            if kind == "child_suspended":
                assert frame["data"]["next_retry_at"] == next_at
        legacy = await observer.request("after", "session_history_and_subscribe", {"session_id": session_id})
        assert not any(row.get("event") == "child_suspended" for row in legacy["result"]["messages"])

        child = await asyncio.to_thread(
            ConversationStore, root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease,
        )
        try:
            owner = ChildRunTransitionOwner(child, "agent-call", background=True)
            assert await owner.cancel()
        finally:
            await asyncio.to_thread(child.close)
        listed = await client.request("after-cancel", "child_run_list", {"session_id": session_id})
        [row] = listed["result"]["runs"]
        check_row(row, "canceled")
        assert "retrying" not in row["current_step"]
    finally:
        if observer is not None:
            await observer.close()
        await client.close()
        await server.close()


async def _send_agrees_with_row(
    client: ServeClient, session_id: str, run_id: str, expected: bool, tag: str
) -> None:
    """accepts_send on the row must predict exactly what child_run_send does."""
    listed = await client.request(f"{tag}-list", "child_run_list", {"session_id": session_id})
    [row] = [item for item in listed["result"]["runs"] if item["run_id"] == run_id]
    assert row.get("accepts_send") is expected, f"{tag}: row {row}"
    sent = await client.request(
        f"{tag}-send", "child_run_send", {"session_id": session_id, "run_id": run_id, "text": f"follow-up {tag}"}
    )
    assert ("result" in sent) is expected, f"{tag}: accepts_send={expected} but child_run_send returned {sent}"


class _GatedChild:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.started.set()
        await await_or_fail(self.release.wait(), what="release child completion")
        async for event in FakeBackend.complete.__wrapped__(
            FakeBackend([ScriptedTurn([TextContent("done")])]), messages, tool_schemas
        ):
            yield event


@pytest.mark.asyncio
async def test_accepts_send_is_false_for_running_profile_without_follow_ups_and_canceled_run(
    tmp_path: Path,
) -> None:
    backend = _GatedChild()
    server = ZetaServer(
        provider="codex", home=tmp_path / "home", cwd=tmp_path, socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["child_runs", "child_run_control_v1"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        spawned = await client.request("spawn", "child_run_spawn", {
            "session_id": session_id, "agent_type": "explore", "task": "inspect", "cwd": str(tmp_path),
        })
        run_id = spawned["result"]["data"]["run_id"]
        await await_or_fail(backend.started.wait(), what="child enters model call")
        await _send_agrees_with_row(client, session_id, run_id, False, "running-explore")

        cancelled = await client.request("cancel", "child_run_cancel", {
            "session_id": session_id, "run_id": run_id, "reason": "user_cancelled",
        })
        assert "result" in cancelled, cancelled
        owner = server.controllers.attached().runtime.loop._background_owner
        await await_or_fail(owner.wait(), what="canceled child settles")
        await _send_agrees_with_row(client, session_id, run_id, False, "canceled")
    finally:
        backend.release.set()
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_accepts_send_is_true_for_provider_suspended_run_with_live_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_child_provider_recovery import _ManualClock, _RecoveryBackend
    from zeta.agent import runner
    from zeta.core.agent_progress import register_child_run_sink

    clock = _ManualClock()
    child_backend = _RecoveryBackend(clock)
    # test-contract: inject a provider that is offline; the owners and recovery stay real.
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *_a, **_kw: (child_backend, None))
    event_loop = asyncio.get_running_loop()
    suspended = asyncio.Event()

    def observe(kind, run_id, row, revision, child_store):
        if kind == "progress" and row["status"] == "suspended":
            event_loop.call_soon_threadsafe(suspended.set)

    unregister = register_child_run_sink(observe)
    server = ZetaServer(
        provider="codex", home=tmp_path / "home", cwd=tmp_path, socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["child_runs", "child_run_control_v1", "child_recovery"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        owner = server.controllers.attached().runtime.loop._background_owner
        recovery = owner.provider_recovery
        # test-contract: hold the retry clock so the run stays provider-suspended.
        recovery.clock = clock
        spawned = await client.request("spawn", "child_run_spawn", {
            "session_id": session_id, "agent_type": "explore", "task": "inspect", "cwd": str(tmp_path),
        })
        run_id = spawned["result"]["data"]["run_id"]
        await await_or_fail(suspended.wait(), what="child is provider-suspended")
        # explore does not accept follow-ups; provider suspension still takes a send.
        child_backend.offline = False
        await _send_agrees_with_row(client, session_id, run_id, True, "provider-suspended")
        await await_or_fail(owner.wait(), what="activated child finishes")
        await _send_agrees_with_row(client, session_id, run_id, False, "finished")
    finally:
        unregister()
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_accepts_send_is_false_for_restart_suspended_run_with_blocked_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent.presets import GENERAL_PRESET
    from zeta.agent.resume_descriptor import preset_snapshot
    from zeta.core.child_runs import LoadedAgentLifecycle, read_child_lifecycle

    def make_server() -> ZetaServer:
        return ZetaServer(
            provider="codex", home=tmp_path / "home", cwd=tmp_path, socket_path=short_socket_path(tmp_path),
            backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
        )

    first = make_server()
    client = await _start_client(first)
    try:
        await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["child_runs"]})
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        root = first.controllers.attached().runtime.opened.store
        root_dir = root.root_dir
    finally:
        await client.close()
        await first.close()

    run_id = f"{session_id}:1"
    model = "gpt-5.6-luna"

    def seed() -> Path:
        with ConversationStore(root_dir, session_id=session_id, cwd=tmp_path) as store:
            with ConversationStore(store.session_dir / "agents", session_id="1") as child:
                child.start_agent_lifecycle(
                    handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
                    agent_type="general", description="saved work",
                )
                path = child.session_dir
            store.register_agent_child(
                ToolCall("saved-call", "agent", {"model": model, "max_turns": 4}),
                child_session_path=str(path), child_instance_id=run_id, description="saved work",
                background=True, agent_type="general", accepts_follow_ups=True, turns_used=0,
                resume={
                    "preset": preset_snapshot(GENERAL_PRESET), "requested_model": model,
                    "model": model, "provider": "codex", "requested_max_turns": 4,
                    "effective_max_turns": 4, "depth": 1, "cwd": str(tmp_path),
                    "description": "saved work", "background": True, "follow_up": True,
                    "explicit_finish": False, "account_pins": "selected", "selected_accounts": {},
                },
            )
            return path

    path = await asyncio.to_thread(seed)
    # test-contract: the saved model cannot be resolved, so restart recovery blocks.
    monkeypatch.setattr(
        "zeta.agent.resume_child.resolve_child_backend", lambda *_a, **_kw: (None, "model unavailable")
    )
    second = make_server()
    client = await _start_client(second)
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["child_runs", "child_recovery"],
        })
        resumed = await client.request("resume", "resume", {"session_id": session_id})
        assert "result" in resumed, resumed
        loop = second.controllers.attached().runtime.loop
        await await_or_fail(loop._background_owner.wait(), what="blocked recovery settles")
        blocked, _ = read_child_lifecycle(loop.store, path)
        assert isinstance(blocked, LoadedAgentLifecycle)
        assert blocked.value["state"] == "suspended"
        assert blocked.value["recovery_blocked"] == "saved model or account is unavailable"
        await _send_agrees_with_row(client, session_id, run_id, False, "restart-blocked")
    finally:
        await client.close()
        await second.close()


@pytest.mark.asyncio
async def test_external_restart_reports_unproven_once_without_launch(tmp_path, monkeypatch):
    from zeta.core.session import SessionManager
    from zeta.tools._shared import tool_process_record

    home = tmp_path / "home"

    def seed():
        opened = SessionManager(home).create(provider="codex", model="offline", cwd=tmp_path)
        with opened.store as root:
            run_id = f"{root.session_id}:1"
            with ConversationStore(root.session_dir / "agents", session_id="1") as child:
                child.start_agent_lifecycle(
                    handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
                    agent_type="external-review", description="old external run",
                )
                path = child.session_dir
                permission = ToolCall("pending-permission", "external_operation", {"title": "Offline probe"})
                child.append_message_with_approval_requests(
                    Message(MessageRole.ASSISTANT, [ToolUseContent(permission)],
                            metadata={"response_state": ASSISTANT_RESPONSE_SYNTHETIC}),
                    [(permission.id, permission, {"action": None}, {})],
                )
                child.append_many([("child_question_state", {
                    "question_id": "pending-question", "question": "Pick?", "options": [],
                    "state": "pending", "held_at_turn_limit": False, "ancestor_target_ids": [],
                })])
            root.register_agent_child(
                ToolCall("external", "agent", {"preset": "external-review"}),
                child_session_path=str(path), child_instance_id=run_id,
                description="old external run", background=True, agent_type="external-review",
                accepts_follow_ups=True, turns_used=0,
                resume={"harness": "agy", "process": None, "cwd": str(tmp_path),
                        "depth": 1, "description": "old external run"},
            )
            return root.session_id, run_id

    def forbidden(*args, **kwargs):
        pytest.fail("unproven external run attempted a signal or another launch")

    # test-contract: seam observe forbidden process operations during restart
    monkeypatch.setattr(tool_process_record, "stop_external_process", forbidden)
    # test-contract: seam recovery must not even enter the launch gate
    monkeypatch.setattr(tool_process_record.ExternalLaunch, "__enter__", forbidden)
    session_id, run_id = await asyncio.to_thread(seed)
    backend = FakeBackend([])
    server = ZetaServer(
        home=home, cwd=tmp_path, socket_path=short_socket_path(tmp_path), provider="codex",
        backend_factory=lambda *_: (backend, "offline"),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["child_runs"]})
        resumed = await client.request("resume", "resume", {"session_id": session_id})
        assert "result" in resumed, resumed
        reply = await client.request("list", "child_run_list", {"session_id": session_id})
        row, = reply["result"]["runs"]
        assert (row["run_id"], row["status"], row["accepts_send"]) == (run_id, "failed", False)
        history = await client.request("history", "session_history", {"session_id": session_id})
        notices = [row["notification"] for row in history["result"]["messages"]
                   if row.get("notification", {}).get("child_instance_id") == run_id]
        notice, = notices
        assert "external_tree_unproven" in notice["text"]
        child_log = home / "sessions" / session_id / "agents" / "1" / "conversation.jsonl"
        import json

        rows = [json.loads(line) for line in child_log.read_text().splitlines()]
        resolution, = [row["data"] for row in rows if row["type"] == "approval_resolution"]
        assert resolution["request_id"] == "pending-permission"
        assert resolution["decision"] == "abort"
        assert [row["data"]["state"] for row in rows if row["type"] == "child_question_state"] == [
            "pending", "withdrawn",
        ]
    finally:
        await client.close()
        await server.close()
