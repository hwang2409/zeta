import asyncio
import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from tests.support.agent_lifecycle import wait_background_owner
from tests.support.completion import completion_control
from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, request
from tests.support.sockets import short_socket_path
from zeta.agent import run_consumer
from zeta.codex import CodexAuthError, CodexHTTPError
from zeta.core.store import ConversationStore
from zeta.protocol.terminal_error import read_terminal_error
from zeta.protocol.types import (
    FAILED_TURN_ERROR,
    ErrorInfo,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.providers.codex import CodexBackend
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.agent_card import AgentNavigation
from zeta.tui.render import render_event


class _NoCredentials:
    def __init__(self, path):
        self.path = path

    async def access_token(self, _client):
        return ""

    def auth_headers(self, _unused):
        return {}


@pytest.fixture
async def codex_response(tmp_path):
    class Stream(httpx.AsyncByteStream):
        def __init__(self, chunks):
            self.chunks = chunks

        async def __aiter__(self):
            for chunk in self.chunks:
                yield chunk

    def make(status, chunks):
        def handler(request):
            assert "authorization" not in request.headers
            return httpx.Response(status, stream=Stream(chunks))

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        backend = CodexBackend(model="gpt-5.6-sol", token_store=_NoCredentials(tmp_path / "unused"), client=client)
        resources.append((backend, client))
        return backend

    resources = []
    try:
        yield make
    finally:
        for backend, client in resources:
            await backend.aclose()
            await client.aclose()


@pytest.mark.asyncio
async def test_terminal_error_wins_over_earlier_segment_reports(tmp_path):
    async def consume(_loop, _prompt, *, record_report, **kwargs):
        record_report("old progress 1")
        record_report("old progress 2")
        return {
            "content": [{"type": "text", "text": "agent error: cyber_policy: stream error"}],
            "isError": True,
        }

    with ConversationStore(tmp_path, session_id="run") as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        try:
            result = await await_or_fail(
                run_consumer.consume_run(
                    consume, loop, "work", child_store=store, receipt_components={}
                ),
                what="child terminal receipt",
            )
            assert result["isError"] is True
            assert result["content"][0]["text"].startswith(
                "agent error: cyber_policy: stream error"
            ), result["content"][0]["text"]
        finally:
            await loop.close()


@pytest.mark.parametrize(("epoch", "http_status", "subreason"), [
    (26, 400, "model_not_in_accessible_catalog"),
    (27, 404, "provider-invented-subreason"),
    (27, 400, "model_not_in_accessible_catalog"),
    (26, None, None),  # existing terminal refusal control
])
@pytest.mark.asyncio
async def test_child_terminal_error_preserves_codex_catalog_refusal(
    tmp_path, epoch, http_status, subreason, codex_response,
):
    (tmp_path / "storage-format.json").write_text(json.dumps({"writer_epoch": epoch}))
    if http_status is None:
        code, reason = "cyber_policy", None
        diagnostic = "provider refused (cyber_policy); not retryable"
    else:
        code = "model_not_found"
        reason = subreason if subreason == "model_not_in_accessible_catalog" else None
        label = f"{code} ({reason})" if reason else code
        diagnostic = f"{label}: this account cannot use the requested model; choose another model"
    structured = http_status is None or epoch >= 27
    call = ToolCall("spawn", "agent", {
        "prompt": "child job", "description": "worker", "background": True,
    })
    parent = FakeBackend([
        ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("started")]),
        ScriptedTurn([TextContent("received")]),
    ])
    release_child = asyncio.Event()
    private = "example private text: this model is not supported with this account"
    refusal = None
    if http_status is not None:
        refusal = codex_response(http_status, [json.dumps({"error": {
            "code": "model_not_found", "subreason": subreason, "message": private,
        }}).encode()])

    class Backend(OfflineBackend):
        @owned_completion
        async def complete(self, messages, schemas):
            if any(TextContent("child job") in message.content for message in messages):
                await await_or_fail(release_child.wait(), what="parent turn to finish")
                if refusal is not None:
                    async for event in refusal.complete(messages, schemas, control=completion_control()):
                        yield event
                else:
                    yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo("cyber_policy", private))
                return
            async for event in parent.complete(messages, schemas, control=completion_control()):
                yield event

    server = ZetaServer(
        home=tmp_path, socket_path=short_socket_path(tmp_path), provider="codex",
        backend_factory=lambda _provider, model, _home: (Backend(), model or "offline"),
    )
    navigation = None
    writer = observer = None
    try:
        await await_or_fail(server.start(), what="serve startup")
        reader, writer = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)), what="serve connection",
        )
        hello = (await request(reader, writer, 1, "hello", {
            "protocol_version": "1.2",
            "features": ["child_runs"],
        }))[-1]["result"]
        assert "child_runs" in hello["capabilities"]["features"]
        created = (await request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        observer_reader, observer = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)), what="observer connection",
        )
        await request(observer_reader, observer, 1, "hello", {
            "protocol_version": "1.2", "role": "observer", "features": ["serve_observers", "session_replay_seq"],
        })
        joined = (await request(observer_reader, observer, 2, "session_history_and_subscribe", {
            "session_id": session_id,
        }))[-1]
        assert "result" in joined, joined
        frames = await request(reader, writer, 3, "send", {"text": "start"})
        assert "result" in frames[-1], frames
        await await_or_fail(frames_until_event(reader, "agent_end"), what="parent turn")
        release_child.set()

        controller = server.controllers.attached()
        store = controller.runtime.opened.store
        loop = controller.runtime.loop
        await wait_background_owner(loop)
        # The drain does not fence the parent's wake: its delivery turn can ack
        # the receipt before a pending-only read, so read after that turn.
        await await_or_fail(frames_until_event(reader, "agent_end"), what="parent receipt delivery turn")
        notice, = store.agent_notifications(pending_only=False)
        assert not store.is_agent_notification_active(notice.id)
        assert notice.data["text"].startswith(f"agent error: {diagnostic}")
        frames = await await_or_fail(
            frames_until_event(observer_reader, "sub_agent_receipt"), what="live child receipt",
        )
        live = frames[-1]["params"]["data"]
        delivery, = [
            payload for message in parent.calls[-1][0]
            for payload in message.metadata.get("notifications", [])
        ]
        assert diagnostic in delivery["summary"]
        assert live["text"] == notice.data["text"]
        reply = (await request(reader, writer, 4, "session_history", {
            "session_id": store.session_id,
        }))[-1]["result"]
        wire_notice = next(row["notification"] for row in reply["messages"] if row.get("notification"))

        assert wire_notice["text"] == notice.data["text"]
        assert notice.data["status"] == "error"
        assert notice.data["stats"]["error"] is True
        error = {
            "kind": "provider", "code": code, "retryable": False, "message": diagnostic,
        }
        if reason is not None:
            error["reason"] = reason
        child_path = Path(notice.data["child_session_path"])
        lifecycle = json.loads((child_path / "agent_lifecycle.json").read_text())
        if http_status is not None:
            transcript = (child_path / "conversation.jsonl").read_text()
            failures = [
                row["data"]["message"]["metadata"][FAILED_TURN_ERROR]
                for line in transcript.splitlines()
                if (row := json.loads(line))["type"] == "message"
                and FAILED_TURN_ERROR in row["data"]["message"].get("metadata", {})
            ]
            assert failures == [{
                "code": code, "message": diagnostic, "status_code": http_status, "provider_error": True,
            }]
            assert "private text" not in transcript
            assert "provider-invented-subreason" not in transcript
        status = await loop.tool_registry.execute(ToolCall(
            "status", "agent_status", {"handle": notice.data["child_instance_id"]},
        ))
        child, = status["structuredContent"]["children"]
        assert child["state"] == lifecycle["state"] == "failed"
        assert child["final_result"] == lifecycle["final_result"] == notice.data["text"]
        runs = (await request(reader, writer, 5, "child_run_list", {
            "session_id": store.session_id,
        }))[-1]["result"]["runs"]
        run, = runs
        assert run["status"] == "failed"
        for projection in (child, lifecycle, notice.data, wire_notice, live, run):
            if structured:
                assert projection["terminal_error"] == error
            else:
                assert "terminal_error" not in projection
            encoded = json.dumps(projection)
            assert "private text" not in encoded
            assert "provider-invented-subreason" not in encoded
        rendered = render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice.data))
        assert rendered is not None
        output = StringIO()
        Console(file=output, width=160, color_system=None).print(rendered)
        assert diagnostic in " ".join(output.getvalue().split())

        navigation = await asyncio.to_thread(AgentNavigation, store)
        task = navigation.transcript_control.activate(child_path)
        assert task is not None
        await await_or_fail(task, what="opening failed child's transcript")
        assert navigation.child_view_active
        breadcrumb = "".join(text for _, text in navigation._breadcrumb_fragments())
        assert breadcrumb.endswith(f" · failed: {diagnostic}")
    finally:
        if navigation is not None:
            await navigation.close()
        release_child.set()
        await close_serve(server, *(peer for peer in (writer, observer) if peer is not None))


def test_terminal_error_written_with_older_wording_reads_with_current_message():
    stored = {"kind": "provider", "code": "cyber_policy", "retryable": False,
              "message": "cyber_policy: stream error"}
    assert read_terminal_error(stored) == {**stored, "message": "provider refused (cyber_policy); not retryable"}
    assert read_terminal_error({**stored, "extra": 1}) is None
    assert read_terminal_error({**stored, "message": None}) is None
    assert read_terminal_error({**stored, "message": "sk-secret"}) is None
    assert read_terminal_error({**stored, "code": "sk-x"}) is None


@pytest.mark.parametrize(("status", "code", "subreason", "label"), [
    (400, "model_not_found", "model_not_in_accessible_catalog", "model_not_found (model_not_in_accessible_catalog)"),
    (404, "model_not_found", "unrecognized", "model_not_found"),
    (404, "resource_not_found", None, None),
    (403, "model_not_found", None, None),
])
@pytest.mark.asyncio
async def test_codex_catalog_refusal_http_error(codex_response, status, code, subreason, label):
    body = json.dumps({"error": {
        "code": code, "subreason": subreason, "message": "synthetic provider detail",
    }}).encode()
    backend = codex_response(status, [body])
    with pytest.raises((CodexAuthError, CodexHTTPError)) as caught:
        async for _ in backend.complete([], [], control=completion_control()):
            pass
    error = caught.value
    assert error.status_code == status
    if label is None:
        assert error.code == ("auth_error" if status == 403 else "http_error")
    else:
        assert error.code == "model_not_found"
        assert str(error) == f"{label}: this account cannot use the requested model; choose another model"
        assert error.response_body is None
        assert error.retryable is False


@pytest.mark.parametrize("complete_json", [False, True])
@pytest.mark.asyncio
async def test_codex_catalog_response_at_transport_limit(codex_response, complete_json):
    # Put a real nested code before the cap. An incomplete document must not be
    # guessed from the prefix: later JSON could change or invalidate its meaning.
    payload = b'{"error":{"code":"model_not_found","message":"synthetic provider detail'
    if complete_json:
        payload += b'"}}'
    chunks = [payload, b" " * 8192]
    if not complete_json:
        chunks.append(b'"}}')
    backend = codex_response(400, chunks)
    with pytest.raises(CodexHTTPError) as caught:
        async for _ in backend.complete([], [], control=completion_control()):
            pass
    error = caught.value
    assert error.response_body is None
    if complete_json:
        assert error.code == "model_not_found"
        assert str(error) == "model_not_found: this account cannot use the requested model; choose another model"
    else:
        assert error.code == "http_error"
        assert str(error) == "Codex HTTP request failed (400)"


def test_terminal_error_catalog_reason_and_message_are_closed():
    error = {
        "kind": "provider", "code": "model_not_found", "retryable": False,
        "reason": "model_not_in_accessible_catalog",
        "message": "model_not_found (model_not_in_accessible_catalog): "
                   "this account cannot use the requested model; choose another model",
    }
    assert read_terminal_error(error) == error
    assert read_terminal_error({**error, "reason": "unrecognized"}) is None
    assert read_terminal_error({**error, "message": "model_not_found: stream error"}) is None
    assert read_terminal_error({**error, "code": "http_error", "message": "http_error: stream error"}) is None
