from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, PerActorFakeBackend, ScriptedTurn
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from zeta.acp.session import NEON_CHOICES
from zeta.core.agent_progress import live_agent_lifecycle, publish_live_agent_lifecycle
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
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
        model="offline", handle=run_id,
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


@pytest.mark.parametrize(
    ("run_id", "recorded_path", "expected"),
    [
        ("top:1", "sessions/top/agents/1", "agents/1"),
        ("top:1", "old/sessions/top/agents/1", "agents/1"),
        ("wrong:1", "sessions/top/agents/1", None),
        ("top:../1", "sessions/top/agents/1", None),
    ],
    ids=("direct", "stale", "wrong-root", "escape"),
)
def test_child_receipt_paths_follow_run_identity(tmp_path, run_id, recorded_path, expected):
    from zeta.core.child_runs import active_agent_receipts

    with ConversationStore(tmp_path / "sessions", session_id="top") as root:
        for call_id in ("first", "duplicate"):
            call = ToolCall(call_id, "agent", {"prompt": "work", "description": "work"})
            root.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
            root.append_message(Message(
                MessageRole.TOOL_RESULT, [TextContent("done")],
                tool_result=ToolResult(call_id, "done", structured_content={
                    "child_instance_id": run_id,
                    "child_session_path": str(tmp_path / recorded_path),
                }),
            ))
        assert active_agent_receipts(root) == (
            {run_id: root.session_dir / expected} if expected is not None else {}
        )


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
        model="offline", handle="top:1",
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
@pytest.mark.parametrize(
    ("method", "feature", "reader"),
    [
        ("child_run_list", "child_runs", "zeta.server.handlers.child_runs.child_run_rows"),
        ("run_work_list", "run_work", "zeta.server.handlers.run_work.run_work_snapshot"),
    ],
)
async def test_session_list_read_holds_its_record_until_the_worker_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, feature: str, reader: str
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path / "home",
        cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    entered, release = threading.Event(), threading.Event()
    order: list[str] = []

    def blocked_read(*_args: object, **_kwargs: object) -> object:
        entered.set()
        release.wait(10)
        order.append("read returned")
        return []

    client = await _start_client(server)
    listing: asyncio.Task[dict[str, object]] | None = None
    closing: asyncio.Task[None] | None = None
    try:
        await client.request("hello", "hello", {"protocol_version": "1.2", "features": [feature]})
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        runtime = server.controllers.attached().runtime
        close_runtime = runtime.close

        async def recorded_close() -> None:
            order.append("runtime closed")
            await close_runtime()

        # test-contract: seam gate the off-loop read and record when its runtime closes
        monkeypatch.setattr(reader, blocked_read)
        monkeypatch.setattr(runtime, "close", recorded_close)
        listing = asyncio.create_task(client.request("list", method, {"session_id": session_id}))
        assert await asyncio.to_thread(entered.wait, 10), "read worker never started"
        closing = asyncio.create_task(server.close())
        await asyncio.wait({closing}, timeout=0.5)
        release.set()
        await await_or_fail(closing, what="serve close")
        assert order == ["read returned", "runtime closed"], "record closed under a running read"
    finally:
        release.set()
        if listing is not None:
            listing.cancel()
            await asyncio.wait_for(asyncio.gather(listing, return_exceptions=True), 10)
        await client.close()
        if closing is None:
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
        # both ages are measured at read time, so they differ between two reads
        AGE_KEYS = {"elapsed_seconds", "seconds_since_progress"}
        assert [
            {key: value for key, value in row.items() if key not in AGE_KEYS}
            for row in observed["result"]["runs"]
        ] == [
            {key: value for key, value in row.items() if key not in AGE_KEYS}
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
        assert (before["execution_kind"], before["harness"]) == ("native", None)
        assert before.get("account_status") == account_status, "child_run_list must expose the held account"
        assert before["child_count"] == 0

        # test-contract: seam a nested run of the live child; one branch lists from its lifecycle files
        nested_slot = root.session_dir / "agents" / "1" / "agents" / "1"
        nested_slot.mkdir(parents=True)
        (nested_slot / "agent_lifecycle.json").write_text(json.dumps({
            **lifecycle, "handle": f"{run_id}:1", "depth": 2, "description": "nested child",
        }))
        relisted = await observer.request("observer-relist", "child_run_list", {"session_id": session_id})
        assert [row["child_count"] for row in relisted["result"]["runs"]] == [1], relisted
        for reader in (client, observer):
            branch = await reader.request("branch", "child_run_list", {"session_id": session_id, "parent_run_id": run_id})
            assert [(row["run_id"], row["parent_run_id"], row["description"], row["accepts_send"], row["child_count"])
                    for row in branch["result"]["runs"]] == [(f"{run_id}:1", run_id, "nested child", False, 0)], branch
        for parent, code in ((f"{session_id}:9", -32012), (f"{run_id}:1:x", -32602), ("other:1", -32602)):
            refused = await client.request("branch-refused", "child_run_list", {"session_id": session_id, "parent_run_id": parent})
            assert refused["error"]["code"] == code, (parent, refused)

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
    from zeta.core.agent_progress import post_child_progress, publish_child_started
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
                child.start_agent_lifecycle(model="offline", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1, agent_type="general", description="work")
                if getattr(child, "provider_recovery_enabled", False):
                    child.transition_agent_suspension(provider_retry=retry)
                else:
                    child.transition_agent_suspension(reason="normal_exit")
                return str(child.session_dir), child.agent_lifecycle()

        path, lifecycle = await asyncio.to_thread(seed_child)
        assert lifecycle is not None
        from zeta.core.store._async_writes import (
            _AppendChildRecoveredCommand,
            _RegisterAgentChildCommand,
        )

        await root._commit_storage_command(_RegisterAgentChildCommand(
            tool_call=ToolCall("agent-call", "agent", {"background": True}),
            child_session_path=path, child_instance_id=run_id, description="work", background=True,
            agent_type="general", accepts_follow_ups=False, explicit_finish=False, turns_used=0,
        ))
        entry = await root.append_child_run_started_async(
            run_id, None, "general", "work", "2026-11-08T00:00:00+00:00"
        )
        publish_child_started(run_id, entry.seq, entry.data, lifecycle=lifecycle, accepts_follow_ups=False)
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
            data = {**notification_payloads()[kind], "child_instance_id": run_id,
                    "logical_id": f"{kind.replace('_', '-')}:{run_id}:1", "child_session_path": path,
                    **(suspension if kind == "child_suspended" else {})}
            notice, _ = await root._commit_storage_command(_AppendChildRecoveredCommand(data=data))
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
            assert await owner.cancel("unspecified")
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


@pytest.mark.asyncio
async def test_pinned_child_row_carries_provider_switch_over_serve(tmp_path: Path) -> None:
    from zeta.core.agent_progress import publish_child_started
    from zeta.core.store._async_writes import _RegisterAgentChildCommand

    server = ZetaServer(
        provider="codex", home=tmp_path / "home", cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["child_runs", "child_run_history", "child_run_events", "session_replay_seq"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        root = server.controllers.attached().runtime.opened.store
        run_id = f"{session_id}:1"

        def seed_child():
            with ConversationStore(root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease) as child:
                child.record_agent_lifecycle_start(
                    model="offline", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
                    agent_type="general", description="work",
                )
                # an older writer's pinned record stays readable
                child.record_agent_provider_switch(model="offline", selected_accounts={}, record={"state": "pinned"})
                return str(child.session_dir), child.agent_lifecycle()

        path, lifecycle = await asyncio.to_thread(seed_child)
        assert lifecycle is not None
        await root._commit_storage_command(_RegisterAgentChildCommand(
            tool_call=ToolCall("agent-call", "agent", {"background": True}),
            child_session_path=path, child_instance_id=run_id, description="work", background=True,
            agent_type="general", accepts_follow_ups=False, explicit_finish=False, turns_used=0,
        ))
        entry = await root.append_child_run_started_async(
            run_id, None, "general", "work", "2026-11-08T00:00:00+00:00"
        )
        publish_child_started(run_id, entry.seq, entry.data, lifecycle=lifecycle, accepts_follow_ups=False)
        listed = await client.request("list", "child_run_list", {"session_id": session_id})
        [row] = listed["result"]["runs"]
        assert row["model"] == "offline"
        assert row["provider_switch"] == {"state": "pinned"}
        history = await client.request("history", "child_run_events", {"session_id": session_id, "run_id": run_id})
        assert history["result"]["child"]["provider_switch"] == {"state": "pinned"}
    finally:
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
    model = "offline"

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
async def test_child_run_spawn_reports_busy_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.accounts import AccountCredentialLockTimeoutError, AccountId

    class LockedCredentials:
        def read(self):
            raise AccountCredentialLockTimeoutError(AccountId("codex", "private-name"))

    monkeypatch.setattr("zeta.agent.child_context.credential_store", lambda *a, **kw: LockedCredentials())
    parent = FakeBackend([])
    child = FakeBackend([ScriptedTurn([TextContent("done")])])
    monkeypatch.setattr("zeta.agent.child_context.build_backend", lambda provider, model, **kw: (child, model))
    home = tmp_path / "home"
    home.mkdir(mode=0o700, exist_ok=True)
    (home / "agents").mkdir()
    (home / "agents" / "alternate.md").write_text(
        "---\nname: alternate\ndescription: inspect\nmodel: gpt-5.6-luna\n---\nInspect.\n"
    )
    server = ZetaServer(
        provider="codex", home=home, cwd=tmp_path, socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (parent, model or "offline"),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["child_runs", "child_run_control_v1"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        response = await client.request("spawn", "child_run_spawn", {
            "session_id": session_id, "agent_type": "alternate", "task": "inspect",
        })
        assert "error" in response, "serve admitted a child with busy credentials"
        error = response["error"]
        assert error["code"] == -32004
        assert error["data"] == {"code": "operation_busy", "reason": "operation_busy"}
        assert "private-name" not in error["message"]
        assert not server.controllers.attached().runtime.loop.store.agent_children()
        assert child.calls == []
    finally:
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_accepts_send_is_false_for_running_profile_without_follow_ups_and_canceled_run(
    tmp_path: Path,
) -> None:
    from tests.test_server_idempotent_child_spawn import _init_repo
    from zeta import storage_format

    repo = tmp_path / "repo"
    base_sha = _init_repo(repo, remote=tmp_path / "remote.git")
    home = tmp_path / "home"
    # epoch 35 records the cancel reason and the kept worktree's HEAD
    storage_format.advance(home, expected_epoch=0, target_epoch=35)
    backend = _GatedChild()
    server = ZetaServer(
        provider="codex", home=home, cwd=repo, socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    client = await _start_client(server)
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2",
            "features": ["child_runs", "child_run_control_v1", "idempotent_child_run_spawn_v1"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        spawned = await client.request("spawn", "child_run_spawn", {
            "session_id": session_id, "agent_type": "explore", "task": "inspect",
            "worktree": {"name": "w1", "base": "main"}, "operation_id": "op-cancel-1",
        })
        assert "result" in spawned, spawned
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
        [row] = (await client.request("list", "child_run_list", {"session_id": session_id}))["result"]["runs"]
        worktree = repo / ".worktrees/w1"
        assert row["status"] == "canceled" and row["cancel_reason"] == "user_cancelled", row
        assert worktree.is_dir(), "a canceled child's worktree is kept"
        # the child made no commit, so its kept HEAD is the base it started from
        assert (row["worktree"]["head"], row["worktree"]["dirty"], row["worktree"]["state"]) == (
            base_sha, False, "kept: canceled",
        ), row
    finally:
        backend.release.set()
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_accepts_send_is_true_for_provider_suspended_run_with_live_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.completion import ManualDeadlineClock
    from tests.test_child_provider_recovery import _RecoveryBackend
    from zeta.agent import runner
    from zeta.core.agent_progress import register_child_run_sink

    clock = ManualDeadlineClock()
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
                    model="offline", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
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
        [row] = (await client.request("blocked-list", "child_run_list", {"session_id": session_id}))["result"]["runs"]
        projected = second.connections.child_runs.current(run_id)
        assert projected is not None and row["accepts_follow_ups"] is True, (row, projected)
        assert projected[0]["accepts_follow_ups"] is True, f"the blocked recovery row must match child_run_list: {projected}"
    finally:
        await client.close()
        await second.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "lock_only", "checkpoint_only", "both", "corrupt_lock",
])
async def test_external_restart_reports_unproven_once_without_launch(tmp_path, monkeypatch, case):
    from io import StringIO

    from rich.console import Console

    from zeta.core.session import SessionManager
    from zeta.storage_format import ACCEPTED_KEY_SETS
    from zeta.tools._shared import _external_identity, tool_process_record
    from zeta.tui.render import render_agent_notification

    home = tmp_path / "home"

    pid = 1234

    def seed():
        opened = SessionManager(home).create(provider="codex", model="offline", cwd=tmp_path)
        with opened.store as root:
            run_id = f"{root.session_id}:1"
            with ConversationStore(root.session_dir / "agents", session_id="1") as child:
                child.start_agent_lifecycle(
                    model="gemini-4-neon-high", harness="agy", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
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
            process = {"run_id": run_id, "harness": "agy", "pid": pid, "pgid": pid, "sid": pid, "birth": [10]}
            record = path / "external-process.lock"
            raw = b"{corrupt" if case == "corrupt_lock" else json.dumps(process).encode()
            if case != "checkpoint_only":
                record.write_bytes(raw)
            saved = {"harness": "agy", "process": None if case == "lock_only" else process,
                     "cwd": str(tmp_path), "depth": 1, "description": "old external run"}
            saved.update({k: v for k, v in {"session_id": "fake-recovery", "prompt_seq": 0,
                                            "prompt_state": None, "effective_max_turns": None}.items()
                          if k in ACCEPTED_KEY_SETS["external_child_resume"]})
            root.register_agent_child(
                ToolCall("external", "agent", {"preset": "external-review"}),
                child_session_path=str(path), child_instance_id=run_id,
                description="old external run", background=True, agent_type="external-review",
                accepts_follow_ups=True, turns_used=0,
                resume=saved,
            )
            return root.session_id, run_id, record, raw

    def forbidden(*args, **kwargs):
        pytest.fail("recovery attempted a PID query, signal, or replacement launch")

    # test-contract: seam recovery has no process authority, even for matching descriptors
    monkeypatch.setattr(_external_identity, "identity", forbidden)
    monkeypatch.setattr(tool_process_record.os, "killpg", forbidden)
    monkeypatch.setattr(tool_process_record.os, "kill", forbidden)
    # test-contract: seam recovery must never start a replacement external launch
    monkeypatch.setattr(tool_process_record.ExternalLaunch, "__enter__", forbidden)
    session_id, run_id, record, raw = await asyncio.to_thread(seed)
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
        assert (row["execution_kind"], row["harness"]) == ("external", "agy")
        assert (row["run_id"], row["status"], row["accepts_send"]) == (run_id, "failed", False)
        history = await client.request("history", "session_history", {"session_id": session_id})
        notices = [row["notification"] for row in history["result"]["messages"]
                   if row.get("notification", {}).get("child_instance_id") == run_id]
        notice, = notices
        assert notice["text"].startswith("state_unavailable: external_tree_unproven:")
        assert notice.get("harness") == "agy"
        if case == "checkpoint_only":
            assert not record.exists()
        else:
            assert record.read_bytes() == raw
        assert not (tmp_path / "wire.jsonl").exists()
        output = StringIO()
        Console(file=output, width=180, color_system=None).print(render_agent_notification(
            StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice),
        ))
        assert "reason: state_unavailable: external_tree_unproven:" in output.getvalue()
        child_log = home / "sessions" / session_id / "agents" / "1" / "conversation.jsonl"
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


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["resume", "load", "invalid"])
async def test_external_restart_restores_context_without_replay(tmp_path, scenario):
    import sys

    from zeta.core.session import SessionManager
    from zeta.storage_format import ACCEPTED_KEY_SETS

    home = tmp_path / "home"
    manager = SessionManager(home)
    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"

    def seed():
        with manager.create(provider="codex", model="offline", cwd=tmp_path).store as root:
            run_id = f"{root.session_id}:1"
            with ConversationStore(root.session_dir / "agents", session_id="1") as child:
                child.start_agent_lifecycle(
                    model="gemini-4-neon-high", harness="agy", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
                    agent_type="external-review", description="Offline recovery",
                )
                for role, text in [(MessageRole.USER, "durable prompt"), (MessageRole.ASSISTANT, "durable answer"),
                                   (MessageRole.USER, "interrupted prompt")]:
                    child.append_message(Message(role, [TextContent(text)], metadata=(
                        {MESSAGE_ORIGIN_METADATA: MessageOrigin.AGENT_PROMPT.value} if role == MessageRole.USER else {}
                    )))
                path = child.session_dir
            saved = {"harness": "agy", "process": None, "cwd": str(tmp_path),
                     "depth": 1, "description": "Offline recovery"}
            # Use the exact writer shape on both revisions so the old behavior is reachable.
            saved.update({k: v for k, v in {"session_id": "fake-recovery", "prompt_seq": 2,
                                            "prompt_state": "pending", "effective_max_turns": None}.items()
                          if k in ACCEPTED_KEY_SETS["external_child_resume"]})
            root.register_agent_child(
                ToolCall("external", "agent", {"preset": "external-review"}),
                child_session_path=str(path), child_instance_id=run_id, description="Offline recovery",
                background=True, agent_type="external-review", accepts_follow_ups=True, turns_used=1, resume=saved,
            )
            return root.session_id, run_id, path

    session_id, run_id, path = await asyncio.to_thread(seed)
    (home / "acp.json").write_text(json.dumps({"agents": {
        "agy": {"command": sys.executable, "args": [str(fixture), f"recover-{scenario}"]},
    }}))
    transcript = path / "conversation.jsonl"
    before = transcript.read_bytes()
    backend = FakeBackend([])
    server = ZetaServer(home=home, cwd=tmp_path, socket_path=short_socket_path(tmp_path),
                        provider="codex", backend_factory=lambda *_: (backend, "offline"))
    client = None
    try:
        client = await _start_client(server)
        await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["child_runs"]})
        scope = {"session_id": session_id}
        resumed = await client.request("resume", "resume", scope)
        assert "result" in resumed, resumed
        wire = tmp_path / "wire.jsonl"
        assert wire.exists(), "a clean process checkpoint must permit external session restore"
        assert transcript.read_bytes() == before, "replay and interruption settlement must not rewrite history"
        frames = [frame for line in wire.read_text().splitlines() if (frame := json.loads(line).get("frame"))]
        if scenario != "invalid":
            assert [frame["params"]["value"] for frame in frames[2:]] == list(NEON_CHOICES["gemini-4-neon-high"])
        assert [frame["method"] for frame in frames] == [
            "initialize", "session/resume" if scenario == "resume" else "session/load",
            *([] if scenario == "invalid" else ["session/set_config_option"] * 2),
        ], "never resend the pending prompt"
        listed = await client.request("list", "child_run_list", scope)
        row, = listed["result"]["runs"]
        assert (row["execution_kind"], row["harness"]) == ("external", "agy")
        if scenario == "invalid":
            assert row["status"] == "failed"
            history = await client.request("history", "session_history", scope)
            assert "external_session_nonrecoverable" in json.dumps(history["result"])
            return
        history = await client.request("recovery-history", "session_history", scope)
        recovered, = [message["notification"] for message in history["result"]["messages"]
                      if message.get("notification", {}).get("kind") == "child_recovered"]
        assert (recovered["child_instance_id"], recovered["harness"]) == (run_id, "agy")
        assert row["accepts_send"] is True
        saved = json.loads((path.parent.parent / "session_state.json").read_text())["agent_children"][run_id]["resume"]
        assert (saved["prompt_seq"], saved["prompt_state"]) == (2, "interrupted")
        sent = await client.request("send", "child_run_send", {**scope, "run_id": run_id, "text": "new instruction"})
        assert "result" in sent, sent
        async with asyncio.timeout(5):
            while b"first live answer" not in transcript.read_bytes():
                await asyncio.sleep(0.01)  # test-contract: latency poll for the durable live reply
        after = transcript.read_bytes()
        assert after.startswith(before)
        assert after.count(b"first live answer") == 1
        assert after.count(b"interrupted prompt") == 1
        frames = [frame for line in wire.read_text().splitlines() if (frame := json.loads(line).get("frame"))]
        prompt, = [frame for frame in frames if frame["method"] == "session/prompt"]
        assert prompt["params"]["prompt"] == [{"type": "text", "text": "new instruction"}]
    finally:
        if client is not None:
            await client.close()
        await server.close()

@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "harness", "boundary", "failure"), [
    *((kind, "agy", None, None) for kind in (
        "suspended", "recovered", "idle", "note", "decision", "blocker", "hold", "withdrawn", "completed", "canceled", "error", "turn_limit",
    )),
    ("completed", None, None, None), ("historical", None, None, None),
    ("restart", "agy", None, None),
    ("recovered", "agy", "commit", "cancel"),
    ("recovered", "agy", "commit", "error"),
    ("recovered", "agy", "after_commit", "cancel"),
    ("recovered", "agy", "live", "error"),
    ("completed", "agy", "commit", "cancel"),
    ("completed", "agy", "commit", "error"),
    ("completed", "agy", "ended", "error"),
    ("nested", "agy", "mirror", "cancel"),
    ("nested", "agy", "mirror", "error"),
    ("nested", "agy", "commit", "cancel"),
    ("nested", "agy", "commit", "error"),
    ("withdrawn", "agy", "fact", "cancel"),
    ("withdrawn", "agy", "commit", "cancel"),
    ("withdrawn", "agy", "target", "cancel"),
])
async def test_child_lifecycle_notice_identity(tmp_path, monkeypatch, scenario, harness, boundary, failure):
    from io import StringIO

    from rich.console import Console

    from zeta.agent import conversation_channel
    from zeta.agent.child_run_owner import ChildRunTransitionOwner
    from zeta.agent.pending_delivery import StepDeliveryFlow
    from zeta.agent.receipt import build_agent_receipt
    from zeta.agent.turn_limit import build_turn_limit_result
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.tui.render import render_event

    backend = FakeBackend([ScriptedTurn([TextContent("acknowledged")]) for _ in range(3)])
    server = ZetaServer(
        provider="codex", home=tmp_path / "home", cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda *_: (backend, "offline"),
    )
    client = await _start_client(server)
    child = parent = None
    try:
        await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["child_runs", "child_recovery", "child_run_history", "session_replay_seq"],
        })
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        scope = {"session_id": session_id}
        joined = await client.request("subscribe", "session_history_and_subscribe", scope)
        assert "result" in joined, joined
        loop = server.controllers.attached().runtime.loop
        root = loop.store
        tree = loop._background_owner
        channel = tree.conversation_channel
        run_id = f"{session_id}:1"

        def seed():
            child = ConversationStore(root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease)
            child.start_agent_lifecycle(
                model="gemini-4-neon-high" if ("agy" if scenario == "historical" else harness) == "agy" else "offline", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
                agent_type="general", description="work", harness="agy" if scenario == "historical" else harness,
            )
            return child

        child = await asyncio.to_thread(seed)
        if scenario == "note":
            from zeta.core.store._async_writes import _RegisterAgentChildCommand

            await root._commit_storage_command(_RegisterAgentChildCommand(
                tool_call=ToolCall("agent-call", "agent", {"description": "work"}),
                child_session_path=str(child.session_dir), description="work", agent_type="general",
                background=True, child_instance_id=run_id, accepts_follow_ups=False,
                explicit_finish=False, turns_used=0,
            ))
        if scenario == "restart":
            await asyncio.to_thread(child.close)
            child = await asyncio.to_thread(ConversationStore, root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease)
        if scenario == "nested":
            parent = await asyncio.to_thread(ConversationStore, root.session_dir / "agents", session_id="2", _storage_lease=root._storage_lease)
            channel.register_delivery_flow("parent", StepDeliveryFlow(parent))
            channel.register_loop("parent")
            done = asyncio.get_running_loop().create_future()
            done.set_result(None)
            tree.register(run_id, lambda: None, done, parent_store=parent, parent_instance_id="parent")

        async def publish(action):
            if boundary is None:
                await action()
                return
            parked = asyncio.Event()

            async def cut():
                if failure == "error":
                    raise OSError("publication interrupted")
                parked.set()
                # test-contract: latency wait until the caller cancels at this write.
                await await_or_fail(asyncio.Event().wait(), what="cancel lifecycle publication")

            with monkeypatch.context() as faults:
                async def intercept(original, *args, **kwargs):
                    if boundary == "after_commit":
                        await original(*args, **kwargs)
                    await cut()

                if boundary in {"live", "ended"}:
                    def fail(*args, **kwargs):
                        raise OSError("publication interrupted")

                    if boundary == "live":
                        # test-contract: seam fail the synchronous live publish after the durable write.
                        faults.setattr(loop, "_publish_background_event", fail)
                        # Recovery notices publish through the tree's root sink.
                        faults.setattr(tree, "publish_event", fail)
                    else:
                        # test-contract: seam fail child_ended after the parent receipt commits.
                        faults.setattr(conversation_channel, "publish_child_ended", fail)
                elif boundary in {"fact", "target"}:
                    original = owner.write_questions
                    async def question_write(*rows):
                        if bool(rows[0]["ancestor_target_ids"]) == (boundary == "target"):
                            await cut()
                        await original(*rows)
                    faults.setattr(owner, "write_questions", question_write)
                else:
                    target = parent if parent is not None and boundary == "commit" else root
                    method = "_commit_storage_command" if scenario == "recovered" else "commit_delivery_input"
                    from functools import partial

                    faults.setattr(target, method, partial(intercept, getattr(target, method)))
                if failure == "error":
                    with pytest.raises(OSError, match="publication interrupted"):
                        await action()
                else:
                    task = asyncio.create_task(action())
                    try:
                        await await_or_fail(parked.wait(), what="park lifecycle publication")
                    finally:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await await_or_fail(task, what="cancel lifecycle publication")
            for store in (root, parent):
                if store is not None:
                    assert all(row.data["harness"] == "agy" for row in store.agent_notifications(pending_only=False))
            await action()
        owner = ChildRunTransitionOwner(child, "agent-call", background=True)
        owner._tree = tree
        owner.run_id = run_id
        # test-contract: seam supply the live transition owner without executing a child prompt.
        monkeypatch.setattr(tree, "run_transition", {run_id: owner}.get)
        path = str(child.session_dir)
        args = {"child_instance_id": run_id, "child_session_path": path, "description": "work"}

        async def check(kind, *, live=True):
            [notice] = [row for row in root.agent_notifications(pending_only=False) if row.data["kind"] == kind]
            # a compact root mirror keeps the identity in the receipt it points at
            stored = root.completion_mirror_payload(notice.data)
            assert stored.get("harness") == harness, f"canonical {kind} must keep the external lifecycle identity"
            assert ("harness" in stored) == (harness is not None)
            history = await client.request("history", "session_history", scope)
            [data] = [row["notification"] for row in history["result"]["messages"] if row.get("id") == notice.id]
            assert data.get("harness") == harness
            if "mirror_of" in notice.data:
                # serve shows a compact root mirror as the full row it replaced
                assert "mirror_of" not in data and data["text"] == stored["text"]
            if live:
                wire = "sub_agent_receipt" if kind == "agent_completion" else kind
                frame = await await_or_fail(client.event(wire), what=f"live {kind}")
                assert frame["data"]["notification_id"] == notice.id
                assert {key: frame["data"][key] for key in data} == data
            card = render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=data))
            if (data.get("display_only") and kind != "child_idle") or kind in {"child_suspended", "child_recovered", "child_question_withdrawn"}:
                assert card is None
            else:
                assert card is not None
                output = StringIO()
                Console(file=output, width=120, color_system=None).print(card)
                assert "unavailable" not in output.getvalue()
                assert ("(agy)" in output.getvalue()) == (harness == "agy")
            return notice

        kind = f"child_{scenario}"
        if scenario in {"suspended", "recovered", "restart"}:
            if scenario == "restart":
                kind = "child_recovered"
            suspension = {"code": "server_error", "text": "provider unavailable"} if scenario == "suspended" else None
            await publish(lambda: owner.publish_suspension_notice(1, suspension))
            first = await check(kind, live=boundary not in {"live", "after_commit"})
            await owner.publish_suspension_notice(1, suspension)
            assert root.agent_notifications(pending_only=False)[-1].id == first.id
            assert root.agent_notifications(pending_only=False)[-1].data == first.data
            if scenario != "restart":
                return
            kind = "agent_completion"
        if scenario == "idle":
            await channel.publish_idle(**args, text="idle")
        elif scenario in {"note", "decision", "blocker"}:
            kind = "child_idle"
            await channel.publish_note(
                child_instance_id=run_id, child_session_path=path, note="still working", note_kind=scenario,
            )
        elif scenario == "hold":
            await channel.publish_hold(**args, hold={"provider": "codex", "until": 1800000000, "retry_after": 30}, account=None)
        elif scenario == "withdrawn":
            kind = "child_question_withdrawn"
            await publish(lambda: channel.publish_question(child_instance_id=run_id, question_id="question1", question="Continue?", options=None))
            first = await check("child_question")
            await channel.publish_question(child_instance_id=run_id, question_id="question1", question="Duplicate?", options=None)
            assert [row for row in root.agent_notifications(pending_only=False) if row.data["kind"] == "child_question"] == [first]
            await owner.withdraw_questions()
            loop.notify_background_persisted()
        elif scenario == "historical":
            kind = "child_recovered"
            data = {**notification_payloads()[kind], "child_instance_id": run_id, "child_session_path": path,
                    "logical_id": f"child-recovered:{run_id}:1"}
            from zeta.core.store._async_writes import _AppendChildRecoveredCommand

            await root._commit_storage_command(_AppendChildRecoveredCommand(data=data))
            before = await asyncio.to_thread(root.path.read_bytes)
            await check(kind, live=False)
            assert await asyncio.to_thread(root.path.read_bytes) == before
            return
        else:
            kind = "agent_completion"
            text = "done"
            if scenario == "turn_limit":
                receipt = build_agent_receipt("completed", text, {"turns_used": 1, "elapsed": 0.1, "tool_calls": 0})
                text = build_turn_limit_result(receipt["content"][0]["text"], path)
            facts = dict(
                **args, marker_key="agent-call", status=scenario if scenario in {"canceled", "error"} else "completed",
                stats=None, killed_task_ids=None, killed_task_count=None, killed_task_ids_truncated=False,
            )
            await publish(lambda: channel.publish_completion(**facts, text=text))
            first = await check(kind, live=parent is None)
            if parent is None:
                # Only an urgent completion reaches the root model; success and cancel are board-only.
                assert any(
                    item.get("notification_id") == first.id and item["status"] == facts["status"]
                    for request, _ in backend.calls for message in request
                    for item in message.metadata.get("notifications", ())
                ) == (scenario == "error")
                assert (first.data.get("child_disposition") == "board_only") == (scenario != "error")
            await channel.publish_completion(**facts, text="duplicate")
            assert [row for row in root.agent_notifications(pending_only=False) if row.data["kind"] == kind] == [first]
            if parent is not None:
                [receipt] = parent.agent_notifications(pending_only=False)
                # Only root admission differs: the lead's receipt is delivered, the root mirror is board-only.
                assert first.data.get("child_disposition") == "board_only" and "child_disposition" not in receipt.data
                assert "text" not in first.data and first.data["mirror_of"]["id"] == receipt.id
                assert {**receipt.data, "display_only": True} == {
                    key: value for key, value in root.completion_mirror_payload(first.data).items()
                    if key != "child_disposition"
                }
            return
        notice = await check(kind)
        if scenario == "note":
            assert notice.data["display_only"] is True
            assert not backend.calls
            listed = await client.request("runs", "child_run_list", scope)
            [row] = listed["result"]["runs"]
            assert row["latest_update"] == notice.data["text"]
            sent = await client.request("send", "send", {**scope, "text": "check progress"})
            assert "result" in sent, sent
            await await_or_fail(client.event("turn_end"), what="digest turn end")
            (request,) = backend.request_bytes
            # A root note is board-only: it never reaches the model, not even as a digest.
            assert notice.data["child_disposition"] == "board_only"
            assert b"Ordinary child updates" not in request and notice.data["text"].encode() not in request
            assert notice.id not in root.delivery_fold.active_notifications
            after = await client.request("runs-after", "child_run_list", scope)
            [after_row] = after["result"]["runs"]
            assert after_row["latest_update"] == row["latest_update"]
            assert after_row.keys() == row.keys()
            viewed = await client.request("child-history", "child_run_history", {**scope, "run_id": run_id})
            assert notice.data["text"] not in json.dumps(viewed["result"]["messages"])
            reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
            peer = ServeClient(reader=reader, writer=writer)
            try:
                hello = await peer.request("hello", "hello", {
                    "protocol_version": "1.1", "role": "observer",
                    "features": ["serve_observers", "content_read"],
                })
                assert "result" in hello, hello
                replay = await peer.request("history", "session_history", scope)
                [stored] = [row for row in replay["result"]["messages"] if row.get("id") == notice.id]
                assert stored["notification"]["text"] == notice.data["text"]
            finally:
                await peer.close()
        elif scenario in {"decision", "blocker"}:
            assert "display_only" not in notice.data
            assert any(notice.data["text"] in request.decode() for request in backend.request_bytes)
    finally:
        if parent is not None:
            await asyncio.to_thread(parent.close)
        if child is not None:
            await asyncio.to_thread(child.close)
        await client.close()
        await server.close()
