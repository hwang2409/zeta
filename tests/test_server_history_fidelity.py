
"""End-to-end serve history fidelity coverage."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from tests.support.branch_reads import branch_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_client import approve_and_collect_grant, event, request
from tests.support.sockets import short_socket_path as _socket_path
from zeta.accounts import AccountId
from zeta.agent.receipt import build_agent_receipt
from zeta.agent.turn_limit import ChildTurnControl, build_turn_limit_result
from zeta.core.approval import ApprovalDecision
from zeta.protocol.types import (
    CompletionBackend,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
    with_message_origin,
)
from zeta.providers.anthropic_errors import http_error
from zeta.providers.completion import owned_completion
from zeta.server import ZetaServer

pytest_plugins = ("tests.support.socket_fixtures",)


async def _open(
    tmp_path: Path,
    backend: CompletionBackend | None = None,
    *,
    features: list[str] | None = None,
):
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=(
            (lambda provider, model, home: (backend, model or "offline"))
            if backend is not None
            else None
        ),
        approval_reconnect_grace=0,
    )
    await server.start()
    reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
    await request(
        reader,
        writer,
        1,
        "hello",
        {
            "protocol_version": "1.2",
            "features": features or ["session_history_fidelity"],
        },
    )
    session_id = (
        await request(reader, writer, 2, "new_session", {"provider": "codex"})
    )[-1]["result"]["session"]["session_id"]
    return server, reader, writer, session_id


async def _history(reader, writer, session_id: str):
    return (
        await request(reader, writer, 90, "session_history", {"session_id": session_id})
    )[-1]["result"]["messages"]


class _BlockingBackend(CompletionBackend):
    def __init__(self) -> None:
        self.started = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.started.set()
        await asyncio.Event().wait()
        if False:
            yield StreamEvent(StreamEventType.MESSAGE_START)


class _FailingBackend(CompletionBackend):
    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        raise RuntimeError("provider failed")
        if False:
            yield StreamEvent(StreamEventType.MESSAGE_START)


class _HeldBackend(CompletionBackend):
    """Every attempt hits a recorded extra-usage 400; the hold waits until the client stops it."""

    def __init__(self) -> None:
        self.held = asyncio.Event()

    async def _completion_wait(self, delay: float) -> None:
        del delay
        self.held.set()
        # test-contract: seam only the client's abort ends this wait
        await asyncio.Event().wait()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        body = (
            b'{"type":"error","error":{"type":"invalid_request_error","message":'
            b'"You\'re out of extra usage. Add more at claude.ai/settings/usage and keep going."},'
            b'"request_id":"req_011Test"}'
        )
        raise http_error(400, body, account=AccountId("anthropic", "first"))
        if False:
            yield StreamEvent(StreamEventType.MESSAGE_START)


@pytest.mark.asyncio
async def test_stopped_hold_keeps_a_failed_row_before_the_user_stop_turn_end(
    tmp_path: Path,
) -> None:
    backend = _HeldBackend()
    server, reader, writer, session_id = await _open(
        tmp_path, backend, features=["served_turn_end", "session_history_fidelity"]
    )
    finalized = asyncio.Event()
    original_finalize = server.controllers.attached().control.deliveries.finalize_turn

    async def track_finalize(*args, **kwargs) -> None:
        await original_finalize(*args, **kwargs)
        finalized.set()

    server.controllers.attached().control.deliveries.finalize_turn = track_finalize
    try:
        await request(reader, writer, 11, "send", {"text": "hello"})
        await event(reader, "turn_start")
        await await_or_fail(backend.held.wait(), what="subscription hold")
        await request(reader, writer, 12, "abort")
        await event(reader, "turn_aborted")
        await await_or_fail(finalized.wait(), what="served turn end")
        status = (await request(reader, writer, 14, "status"))[-1]["result"]
        rows = await _history(reader, writer, session_id)
    finally:
        await close_serve(server, writer)

    assert status["last_turn_outcome"]["reason"] == "user_stop"
    failed = [index for index, row in enumerate(rows) if "failed_turn" in row]
    assert len(failed) == 1, "the stopped hold must leave one provider-failure record"
    record = rows[failed[0]]["failed_turn"]
    assert record["code"] == "subscription_limit", "a held usage limit is not a model-access failure"
    assert record["provider_error"] is True
    assert record["message"].startswith("anthropic:first · 1 held attempt, ")
    assert "req_011Test" in record["message"]
    assert [row.get("event") for row in rows[failed[0] + 1:]] == ["served_turn_end"]
    assert rows[-1]["data"]["reason"] == "user_stop"


@pytest.mark.asyncio
async def test_session_history_fidelity_projects_bounded_tool_data_over_socket(
    tmp_path: Path,
) -> None:
    server, reader, writer, session_id = await _open(tmp_path)
    try:
        store = server.controllers.attached().runtime.opened.store
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("bash-1", "bash", {"command": "x" * 9_000}))],
            )
        )
        store.append_message(
            with_message_origin(
                Message(
                    MessageRole.USER,
                    tool_result=ToolResult(
                        "bash-1",
                        "rendered output",
                        is_error=True,
                        structured_content={
                            "exit_code": 7,
                            "stdout": "out",
                            "stderr": "err" * 3_000,
                            "stdout_truncated": False,
                            "stderr_truncated": False,
                        },
                    ),
                ),
                MessageOrigin.USER,
            )
        )
        for call_id, stdout_truncated, stderr_truncated in (
            ("bash-complete", False, False),
            ("bash-source-capped", True, False),
        ):
            store.append_message(
                with_message_origin(
                    Message(
                        MessageRole.USER,
                        tool_result=ToolResult(
                            call_id,
                            "retained",
                            structured_content={
                                "exit_code": 0,
                                "stdout": "retained",
                                "stderr": "",
                                "stdout_truncated": stdout_truncated,
                                "stderr_truncated": stderr_truncated,
                            },
                        ),
                    ),
                    MessageOrigin.USER,
                )
            )
        store.append_message(
            with_message_origin(
                Message(
                    MessageRole.USER,
                    tool_result=ToolResult(
                        "bash-old",
                        "old",
                        structured_content={
                            "exit_code": 0,
                            "stdout": "old",
                            "stderr": "",
                        },
                    ),
                ),
                MessageOrigin.USER,
            )
        )

        rows = await _history(reader, writer, session_id)
        call = rows[0]["content"][0]["tool_call"]
        assert call["arguments_truncated"] is True
        assert call["arguments"]["command"].endswith("[truncated: 1000 bytes]")
        result = rows[1]["tool_result"]
        assert result["structured_content"]["exit_code"] == 7
        assert result["structured_content"]["stdout"] == "out"
        assert result["structured_content"]["stderr"].endswith(
            "[truncated: 1000 bytes]"
        )
        assert result["structured_content"]["stdout_truncated"] is False
        assert result["structured_content"]["stderr_truncated"] is False
        assert result["structured_content_truncated"] is True
        assert rows[2]["tool_result"]["structured_content_truncated"] is False
        assert rows[3]["tool_result"]["structured_content_truncated"] is True
        assert rows[4]["tool_result"]["structured_content_truncated"] is None
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_history_carries_follow_up_receipts(tmp_path: Path) -> None:
    server, reader, writer, session_id = await _open(tmp_path)
    follow_ups = {
        "counts": {"settled": 1, "queued": 1},
        "recent": [
            {"prompt_id": "p-1", "state": "settled"},
            {"prompt_id": "p-2", "state": "queued"},
        ],
    }
    try:
        store = server.controllers.attached().runtime.opened.store
        for name, structured in (
            ("agent_send", {"child_instance_id": "root:1", "prompt_id": "p-2"}),
            ("agent_status", {"children": [{"handle": "root:1", "follow_ups": follow_ups}]}),
        ):
            store.append_message(
                Message(MessageRole.ASSISTANT, [ToolUseContent(ToolCall(name, name, {}))])
            )
            store.append_message(
                Message(
                    MessageRole.TOOL_RESULT,
                    [TextContent("ok")],
                    tool_result=ToolResult(name, "ok", structured_content=structured),
                )
            )

        rows = await _history(reader, writer, session_id)
        assert rows[1]["tool_result"]["structured_content"]["prompt_id"] == "p-2"
        child = rows[3]["tool_result"]["structured_content"]["children"][0]
        assert child["follow_ups"] == follow_ups
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_replay_maps_turn_limit_receipt(tmp_path: Path) -> None:
    server, reader, writer, session_id = await _open(tmp_path)
    try:
        child_path = tmp_path / "child"
        receipt = build_agent_receipt(
            "completed",
            "limited child stopped",
            {"turns_used": 2, "elapsed": 0.0, "tool_calls": 0},
            structured_content={"status": "completed"},
        )["content"][0]["text"]
        server.controllers.attached().runtime.opened.store.append_message(
            with_message_origin(
                Message(
                    MessageRole.USER,
                    tool_result=ToolResult(
                        "agent-1",
                        build_turn_limit_result(receipt, child_path),
                        structured_content={
                            "status": "completed",
                            "child_session_path": str(child_path),
                        },
                    ),
                ),
                MessageOrigin.USER,
            )
        )

        rows = await _history(reader, writer, session_id)
        projected = rows[0]["tool_result"]["structured_content"]
        assert projected["status"] == "turn_limit"
        assert projected["handoff_path"] == str(child_path / "turn-limit-handoff.md")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_history_maps_child_turn_limit_notice_once(tmp_path: Path) -> None:
    server, reader, writer, session_id = await _open(tmp_path)
    try:
        control = ChildTurnControl(10, str(server.controllers.attached().runtime.opened.store.session_dir))
        warning = None
        for _ in range(9):
            warning = control.begin_completion() or warning
            control.finish_completion()
        assert warning is not None
        server.controllers.attached().runtime.opened.store.append_message(warning)

        rows = await _history(reader, writer, session_id)
        text = "\n".join(
            block["text"]
            for row in rows
            for block in row["content"]
            if block["type"] == "text"
        )
        assert text.count("child turn limit") == 1
        assert text.count("2 model completion(s) remain, including this one") == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_history_fidelity_projects_tool_image_stubs_over_socket(
    tmp_path: Path,
) -> None:
    server, reader, writer, session_id = await _open(tmp_path)
    try:
        image = {
            "type": "image",
            "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAHnOcQAAAAABJRU5ErkJggg==",
            "mimeType": "image/png",
        }
        store = server.controllers.attached().runtime.opened.store
        store.append_message(
            with_message_origin(
                Message(
                    MessageRole.USER,
                    tool_result=ToolResult(
                        "image-tool",
                        "images",
                        content_blocks=[dict(image), dict(image), dict(image)],
                    ),
                ),
                MessageOrigin.USER,
            )
        )
        last_ref = store.resident_refs()[-1]
        blocks = store.entry(last_ref).data["message"]["tool_result"]["content_blocks"]
        blocks[0].update({"size": 99, "caption": "known"})
        blocks[1]["data"] = "YWJj"
        blocks[1].update({"width": 2, "height": 3})
        del blocks[2]["data"]
        blocks[2].update({"path": "/private/image.png", "annotations": {}})

        rows = await _history(reader, writer, session_id)
        assert rows[0]["tool_result"]["content_blocks"] == [
            {
                "type": "image",
                "mimeType": "image/png",
                "caption": "known",
                "size": 99,
                "data_omitted": True,
            },
            {
                "type": "image",
                "mimeType": "image/png",
                "width": 2,
                "height": 3,
                "size": 3,
                "data_omitted": True,
            },
            {
                "type": "image",
                "mimeType": "image/png",
                "data_omitted": True,
            },
        ]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_dropped_steer_is_published_then_replayed_with_terminal_status(
    tmp_path: Path,
) -> None:
    # the steer arrives while the provider streams, so it waits for the next
    # tool boundary; the abort ends the turn first and drops it.
    backend = _BlockingBackend()
    # the live delivery_status event needs delivery_id as well as fidelity
    server, reader, writer, session_id = await _open(
        tmp_path, backend, features=["session_history_fidelity", "delivery_id"]
    )
    try:
        await request(reader, writer, 3, "send", {"text": "read"})
        await await_or_fail(backend.started.wait(), what="provider start")
        await request(reader, writer, 4, "steer", {"text": "also inspect tests"})
        await request(reader, writer, 5, "abort")
        live = await event(reader, "delivery_status")
        assert live["status"] == "dropped"
        assert live["reason"] == "abort"
        assert live["content"] == [{"type": "text", "text": "also inspect tests"}]
        status = (await request(reader, writer, 6, "status"))[-1]["result"]
        assert status["state"] == "idle"

        rows = await _history(reader, writer, session_id)
        replayed = next(row for row in rows if row.get("event") == "delivery_status")
        assert {
            key: value for key, value in live.items() if key != "session_id"
        } == replayed
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_served_turn_end_is_distinct_and_negotiated_over_socket(
    tmp_path: Path,
) -> None:
    target = tmp_path / "segment.txt"
    target.write_text("ok")
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("read-segment", "read", {"path": str(target)})]
            ),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    server, reader, writer, session_id = await _open(
        tmp_path,
        backend,
        features=[
            "session_history_fidelity",
            "served_turn_end",
            "tool_approval_origin",
        ],
    )
    try:
        status = (await request(reader, writer, 2, "status"))[-1]["result"]
        assert "last_turn_outcome" in status
        assert status["last_turn_outcome"] is None
        await request(reader, writer, 3, "send", {"text": "hello"})
        first_start = await event(reader, "turn_start")
        await event(reader, "approval_request")
        await request(
            reader,
            writer,
            4,
            "approve",
            {"request_id": "read-segment", "scope": "once"},
        )
        tool_start = await event(reader, "tool_start")
        assert tool_start["tool_call"]["approval_origin"] == "user"
        provider_end = await event(reader, "turn_end")
        assert set(provider_end["data"]) >= {"turn", "tool_calls"}
        assert "reason" not in provider_end["data"]
        second_start = await event(reader, "turn_start")
        second_provider_end = await event(reader, "turn_end")
        assert set(second_provider_end["data"]) >= {"turn", "tool_calls"}
        await event(reader, "agent_end")

        rows = await _history(reader, writer, session_id)
        served = [row for row in rows if row.get("event") == "served_turn_end"]
        assert len(served) == 1
        replayed_call = next(
            block["tool_call"]
            for row in rows
            for block in row.get("content", [])
            if block.get("type") == "tool_use"
            and block["tool_call"]["id"] == "read-segment"
        )
        assert replayed_call["approval_origin"] == "user"
        live_turn_id = first_start["data"].get("turn_id")
        assert isinstance(live_turn_id, str)
        assert second_start["data"].get("turn_id") == live_turn_id
        assert served[0]["data"] == {
            "turn_id": live_turn_id,
            "reason": "completed",
        }

        writer.close()
        await writer.wait_closed()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        hello = await request(
            reader,
            writer,
            10,
            "hello",
            {"protocol_version": "1.2", "features": ["session_history_fidelity"]},
        )
        assert "served_turn_end" not in hello[-1]["result"]["capabilities"]["features"]
        rows = await _history(reader, writer, session_id)
        assert not any(row.get("event") == "served_turn_end" for row in rows)
        replayed_call = next(
            block["tool_call"]
            for row in rows
            for block in row.get("content", [])
            if block.get("type") == "tool_use"
            and block["tool_call"]["id"] == "read-segment"
        )
        assert "approval_origin" not in replayed_call
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_automatic_approval_origin_is_live_and_replayed_over_socket(
    tmp_path: Path,
) -> None:
    target = tmp_path / "automatic.txt"
    target.write_text("ok")
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("automatic-read", "read", {"path": str(target)})]
            ),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    server, reader, writer, session_id = await _open(
        tmp_path,
        backend,
        features=["session_history_fidelity", "tool_approval_origin"],
    )
    try:
        policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
        assert policy is not None
        policy.default = ApprovalDecision.ALLOW
        await request(reader, writer, 3, "send", {"text": "hello"})
        started = await event(reader, "tool_start")
        assert started["tool_call"]["approval_origin"] == "automatic"
        assert "approval_origin" not in started["data"]
        await event(reader, "agent_end")

        store = server.controllers.attached().runtime.opened.store
        old_call = ToolCall("old-call", "read", {"path": str(target)})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(old_call)]))
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("old")],
                tool_result=ToolResult(old_call.id, "old"),
            )
        )

        rows = await _history(reader, writer, session_id)
        calls = {
            block["tool_call"]["id"]: block["tool_call"]
            for row in rows
            for block in row.get("content", [])
            if block.get("type") == "tool_use"
        }
        assert calls["automatic-read"]["approval_origin"] == "automatic"
        assert "approval_origin" not in calls["old-call"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_origin_survives_replay_join(tmp_path: Path) -> None:
    target = tmp_path / "automatic.txt"
    target.write_text("ok")
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("automatic-read", "read", {"path": str(target)})]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    server, reader, writer, session_id = await _open(
        tmp_path,
        backend,
        features=["session_history_fidelity", "tool_approval_origin", "session_replay_seq"],
    )
    try:
        policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
        assert policy is not None
        policy.default = ApprovalDecision.ALLOW
        await request(reader, writer, 3, "send", {"text": "hello"})
        await event(reader, "agent_end")
        joined = (await request(
            reader, writer, 4, "session_history_and_subscribe", {"session_id": session_id}
        ))[-1]["result"]
        [call] = [
            block["tool_call"]
            for row in joined["messages"]
            for block in row.get("content", [])
            if block.get("type") == "tool_use"
        ]
        assert call.get("approval_origin") == "automatic", "replay join dropped approval_origin"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_always_grant_is_user_then_automatic_over_socket(tmp_path: Path) -> None:
    target = tmp_path / "grant.txt"
    target.write_text("ok")
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("grant-first", "read", {"path": str(target)})]
            ),
            ScriptedTurn([TextContent("first done")]),
            ScriptedTurn(
                tool_calls=[ToolCall("grant-second", "read", {"path": str(target)})]
            ),
            ScriptedTurn([TextContent("second done")]),
        ]
    )
    server, reader, writer, _session_id = await _open(
        tmp_path,
        backend,
        features=[
            "session_grants",
            "session_history_fidelity",
            "tool_approval_origin",
        ],
    )
    try:
        await request(reader, writer, 3, "send", {"text": "first"})
        await event(reader, "approval_request")
        await approve_and_collect_grant(
            reader, writer, 4, "grant-first", "always_tool", ["read"]
        )
        first = await event(reader, "tool_start")
        assert first["tool_call"]["approval_origin"] == "user"
        await event(reader, "agent_end")

        await request(reader, writer, 5, "send", {"text": "second"})
        second = await event(reader, "tool_start")
        assert second["tool_call"]["approval_origin"] == "automatic"
        await event(reader, "agent_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_denied_call_has_no_approval_origin_in_history(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[ToolCall("denied-read", "read", {"path": "x"})])]
    )
    server, reader, writer, session_id = await _open(
        tmp_path,
        backend,
        features=["session_history_fidelity", "tool_approval_origin"],
    )
    try:
        await request(reader, writer, 3, "send", {"text": "deny"})
        approval = await event(reader, "approval_request")
        await request(
            reader,
            writer,
            4,
            "deny",
            {"request_id": approval["request_id"]},
        )
        await event(reader, "agent_end")
        rows = await _history(reader, writer, session_id)
        denied = next(
            block["tool_call"]
            for row in rows
            for block in row.get("content", [])
            if block.get("type") == "tool_use"
            and block["tool_call"]["id"] == "denied-read"
        )
        assert "approval_origin" not in denied
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_sequential_served_turns_have_distinct_correlated_ids(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first")]),
            ScriptedTurn([TextContent("second")]),
        ]
    )
    server, reader, writer, session_id = await _open(
        tmp_path, backend, features=["served_turn_end"]
    )
    try:
        live: list[tuple[int, object]] = []
        for request_id, text in ((3, "first"), (4, "second")):
            await request(reader, writer, request_id, "send", {"text": text})
            started = await event(reader, "turn_start")
            live.append((started["data"]["turn"], started["data"].get("turn_id")))
            await event(reader, "agent_end")

        rows = await _history(reader, writer, session_id)
        history_ids = [
            row["data"].get("turn_id")
            for row in rows
            if row.get("event") == "served_turn_end"
        ]
        assert [turn for turn, _ in live] == [1, 1]
        assert all(isinstance(turn_id, str) for _, turn_id in live)
        assert live[0][1] != live[1][1]
        assert history_ids == [turn_id for _, turn_id in live]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_legacy_turn_start_omits_turn_id(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server, reader, writer, _ = await _open(tmp_path, backend, features=[])
    try:
        before = (await request(reader, writer, 20, "status"))[-1]["result"]
        assert "last_turn_outcome" not in before
        await request(reader, writer, 3, "send", {"text": "hello"})
        started = await event(reader, "turn_start")
        assert started["data"].get("turn_id") is None
        await event(reader, "agent_end")
        after = (await request(reader, writer, 21, "status"))[-1]["result"]
        assert "last_turn_outcome" not in after
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize(
    ("reason", "terminal"),
    [
        ("completed", "agent_end"),
        ("user_stop", "turn_aborted"),
        ("error", "error"),
        ("disconnect", None),
    ],
)
@pytest.mark.asyncio
async def test_real_served_turn_finalizers_persist_closed_outcomes(
    tmp_path: Path,
    reason: str,
    terminal: str | None,
) -> None:
    backend: CompletionBackend
    if reason in {"user_stop", "disconnect"}:
        backend = _BlockingBackend()
    elif reason == "error":
        backend = _FailingBackend()
    else:
        backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server, reader, writer, session_id = await _open(
        tmp_path, backend, features=["served_turn_end"]
    )
    finalized = asyncio.Event()
    original_finalize = server.controllers.attached().control.deliveries.finalize_turn

    async def track_finalize(*args, **kwargs) -> None:
        await original_finalize(*args, **kwargs)
        finalized.set()

    server.controllers.attached().control.deliveries.finalize_turn = track_finalize
    try:
        writer.close()
        await writer.wait_closed()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        hello = await request(
            reader,
            writer,
            10,
            "hello",
            {"protocol_version": "1.2", "features": ["served_turn_end"]},
        )
        assert "served_turn_end" in hello[-1]["result"]["capabilities"]["features"]
        await request(reader, writer, 11, "send", {"text": "finish"})
        started = await event(reader, "turn_start")
        live_turn_id = started["data"].get("turn_id")
        assert isinstance(live_turn_id, str)
        if isinstance(backend, _BlockingBackend):
            await asyncio.wait_for(backend.started.wait(), 10)
        if reason == "user_stop":
            await request(reader, writer, 12, "abort")
        elif reason == "disconnect":
            writer.close()
            await writer.wait_closed()
        if terminal is not None:
            await event(reader, terminal)
        await asyncio.wait_for(finalized.wait(), 10)

        if reason != "disconnect":
            writer.close()
            await writer.wait_closed()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        await request(
            reader,
            writer,
            13,
            "hello",
            {"protocol_version": "1.2", "features": ["served_turn_end"]},
        )
        status = (await request(reader, writer, 14, "status"))[-1]["result"]
        assert status["last_turn_outcome"] == {
            "turn_id": live_turn_id,
            "reason": reason,
        }
        rows = await _history(reader, writer, session_id)
        served = [row for row in rows if row.get("event") == "served_turn_end"]
        assert [row["data"]["reason"] for row in served] == [reason]
        assert served[0]["data"].get("turn_id") == live_turn_id
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("finalizer", ["notification", "resumed_tool"])
@pytest.mark.asyncio
async def test_background_finalizers_persist_served_turn_end(
    tmp_path: Path, finalizer: str
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("notification handled")])])
    server, reader, writer, session_id = await _open(
        tmp_path, backend, features=["served_turn_end"]
    )
    finalized = asyncio.Event()
    original_finalize = server.controllers.attached().control.deliveries.finalize_turn

    async def track_finalize(*args, **kwargs) -> None:
        await original_finalize(*args, **kwargs)
        finalized.set()

    server.controllers.attached().control.deliveries.finalize_turn = track_finalize
    try:
        writer.close()
        await writer.wait_closed()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        hello = await request(
            reader,
            writer,
            10,
            "hello",
            {"protocol_version": "1.2", "features": ["served_turn_end"]},
        )
        assert "served_turn_end" in hello[-1]["result"]["capabilities"]["features"]
        store = server.controllers.attached().runtime.opened.store
        if finalizer == "notification":
            seed_completion(store,
                "child",
                child_session_path="/tmp/child",
                description="child",
                status="completed",
                text="done",
            )
            server.controllers.attached().control._schedule_background_wake(session_id)
        else:
            target = tmp_path / "resumed-tool.txt"
            target.write_text("ready")
            call = ToolCall("resumed-read", "read", {"path": str(target)})
            store.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            await request(
                reader,
                writer,
                11,
                "approve",
                {"request_id": call.id, "scope": "once"},
            )
        live_turn_id = None
        if finalizer == "notification":
            started = await event(reader, "turn_start")
            live_turn_id = started["data"].get("turn_id")
            assert isinstance(live_turn_id, str)
        await asyncio.wait_for(finalized.wait(), 10)

        rows = await _history(reader, writer, session_id)
        served = [row for row in rows if row.get("event") == "served_turn_end"]
        assert [row["data"]["reason"] for row in served] == ["completed"]
        stored_turn_id = served[0]["data"].get("turn_id")
        assert isinstance(stored_turn_id, str)
        if live_turn_id is not None:
            assert stored_turn_id == live_turn_id
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_turn_end_commit_precedes_cleanup_and_agent_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server, reader, writer, session_id = await _open(
        tmp_path, backend, features=["served_turn_end"]
    )
    store = server.controllers.attached().runtime.opened.store
    original_durable_write = type(store)._run_committed_mutation
    committed = threading.Event()
    release = threading.Event()

    def gate_after_commit(self, command, expected_generation, cancelled_before_write):
        result = original_durable_write(
            self, command, expected_generation, cancelled_before_write
        )
        if (
            type(command).__name__ == "_AppendTurnEndCommand"
            and command.data.get("reason") == "completed"
            and isinstance(command.data.get("turn_id"), str)
        ):
            committed.set()
            assert release.wait(timeout=5)
        return result

    # test-contract: durability pauses after commit to prove publication ordering
    monkeypatch.setattr(type(store), "_run_committed_mutation", gate_after_commit)
    announcement: asyncio.Task[dict] | None = None
    try:
        writer.close()
        await writer.wait_closed()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        hello = await request(
            reader,
            writer,
            10,
            "hello",
            {"protocol_version": "1.2", "features": ["served_turn_end"]},
        )
        assert "served_turn_end" in hello[-1]["result"]["capabilities"]["features"]
        await request(reader, writer, 11, "send", {"text": "finish"})
        announcement = asyncio.create_task(event(reader, "agent_end"))
        assert await asyncio.to_thread(committed.wait, 5)

        def reopened_rows():
            from zeta.core.store import ConversationStore

            reopened = ConversationStore(
                store.root_dir, session_id=session_id, _must_exist=True
            )
            try:
                return branch_entries(reopened)
            finally:
                reopened.close()

        durable_rows = await asyncio.to_thread(reopened_rows)
        assert any(
            row.type == "turn_end"
            and row.data.get("reason") == "completed"
            and isinstance(row.data.get("turn_id"), str)
            for row in durable_rows
        )
        assert server.controllers.attached().runtime.state.status == "running"
        assert not announcement.done()

        release.set()
        await await_or_fail(announcement, what="test await")
        rows = await _history(reader, writer, session_id)
        assert [
            row["data"]["reason"]
            for row in rows
            if row.get("event") == "served_turn_end"
        ] == ["completed"]
    finally:
        release.set()
        if announcement is not None and not announcement.done():
            announcement.cancel()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_history_projects_all_closed_served_turn_end_reasons(
    tmp_path: Path,
) -> None:
    server, reader, writer, session_id = await _open(
        tmp_path, features=["served_turn_end"]
    )
    try:
        store = server.controllers.attached().runtime.opened.store
        for index, reason in enumerate(
            ("completed", "user_stop", "error", "disconnect")
        ):
            try:
                store._append_row(
                    "turn_end", {"turn_id": f"{index:032x}", "reason": reason}
                )
            except ValueError:
                pass

        rows = await _history(reader, writer, session_id)
        assert [
            row["data"]["reason"]
            for row in rows
            if row.get("event") == "served_turn_end"
        ] == ["completed", "user_stop", "error", "disconnect"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_history_without_fidelity_keeps_legacy_empty_arguments(
    tmp_path: Path,
) -> None:
    server, reader, writer, session_id = await _open(tmp_path)
    try:
        server.controllers.attached().runtime.opened.store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("call-1", "read", {"path": "/secret"}))],
            )
        )
        writer.close()
        await writer.wait_closed()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        await request(reader, writer, 10, "hello", {"protocol_version": "1.2"})
        rows = await _history(reader, writer, session_id)
        assert rows[0]["content"][0]["tool_call"]["arguments"] == {}
        assert "arguments_truncated" not in rows[0]["content"][0]["tool_call"]
    finally:
        await close_serve(server, writer)
