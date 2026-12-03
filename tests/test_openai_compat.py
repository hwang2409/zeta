"""Chat Completions wire fixtures through the public completion owner."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.completion import completion_control
from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeClient
from tests.support.server_client import tcp_token
from zeta.core.store import ConversationStore
from zeta.models.catalog import OpenAIModelMetadata
from zeta.protocol.types import (
    ImageContent,
    Message,
    MessageRole,
    OwnedCompletionBackend,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolResult,
)
from zeta.providers.openai_compat import OpenAICompatBackend
from zeta.providers.openai_errors import OpenAICompatError
from zeta.server import ZetaServer
from zeta.tui.render import render_event

MODEL = "openai:fixture/vendor/model"
BASE = "https://fixture.invalid/v1"
TOOLS = [{"name": "read", "input_schema": {"type": "object"}}]
STREAM = OpenAIModelMetadata(
    input_modalities=("text", "image"), tools=True,
    supported_parameters=("stream", "stream_options", "tools", "tool_choice", "parallel_tool_calls"),
)
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg=="


def chunk(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def sse(*frames):
    return "".join(
        frame if isinstance(frame, str) else f"data: {json.dumps(frame, ensure_ascii=False)}\r\n\r\n"
        for frame in frames
    ).encode()


def tool(index, arguments, *, id=None, name=None, **extra):
    return {"index": index, "id": id, "function": {"name": name, "arguments": arguments}, **extra}


class Fragmented(httpx.AsyncByteStream):
    def __init__(self, body, *, blocked=False):
        self.body = body
        self.blocked = blocked
        self.reading = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self):
        for offset in range(0, len(self.body), 7):
            yield self.body[offset:offset + 7]
        if self.blocked:
            self.reading.set()
            await await_or_fail(self.release.wait(), what="release HTTP stream")

    async def aclose(self):
        self.closed.set()


@asynccontextmanager
async def backend(handler, *, model=MODEL, base=BASE, capabilities=STREAM):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = OpenAICompatBackend(model=model, base_url=base, capabilities=capabilities, client=client)
        try:
            yield service
        finally:
            await service.aclose()
            assert not client.is_closed


async def collect(service, messages=(), schemas=(), *, attempts=1):
    control = completion_control()
    control.budget.max_attempts = attempts
    run = service.complete(messages, schemas, control=control)
    try:
        return [event async for event in run]
    finally:
        await run.aclose()


@pytest.mark.asyncio
async def test_openrouter_fragmented_parallel_tools_images_and_trailing_usage():
    details = [{"type": "reasoning.encrypted", "data": "opaque", "index": 0}]
    usage = {"prompt_tokens": 9, "completion_tokens": 5, "cost": 0.001, "cost_details": {"upstream_inference_cost": 0.0009}, "completion_tokens_details": {"reasoning_tokens": 3}}
    stream = Fragmented(sse(
        ": OPENROUTER PROCESSING\r\n\r\n", "data: {\"choices\":\r\ndata: []}\r\n\r\n",
        chunk({"reasoning": "check", "reasoning_details": details}),
        chunk({"content": "café", "tool_calls": [tool(1, '{"path":', id="b", name="read")]}),
        chunk({"tool_calls": [tool(0, '{"p', id="a", name="re"), tool(1, '"b"}')]}),
        chunk({"tool_calls": [tool(0, 'ath":"a"}', name="ad")]}),
        chunk(finish="tool_calls"), {"choices": [], "usage": usage},
        "data: [DONE]\r\n\r\ndata: unparseable\r\n\r\n",
    ))

    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == f"{BASE}/chat/completions"
        assert "authorization" not in request.headers
        payload = json.loads(request.content)
        assert payload == {
            "model": "vendor/model", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
            ]}], "stream": True, "stream_options": {"include_usage": True},
            "tools": [{"type": "function", "function": {"name": "read", "description": "", "parameters": {"type": "object"}}}],
            "tool_choice": "auto", "parallel_tool_calls": True,
        }
        return httpx.Response(200, stream=stream)

    message = Message(MessageRole.USER, [TextContent("look"), ImageContent(PNG, "image/png")])
    async with backend(handler) as service:
        assert isinstance(service, OwnedCompletionBackend)
        events = await collect(service, [message], TOOLS)
    assert stream.closed.is_set()
    assert [e.delta for e in events if e.delta] == ["café"]
    assert [e.content for e in events if e.content] == [ThinkingContent("check")]
    assert [(e.tool_call.id, e.tool_call.name, e.tool_call.arguments) for e in events if e.tool_call] == [
        ("a", "read", {"path": "a"}), ("b", "read", {"path": "b"}),
    ]
    end, = [e for e in events if e.type is StreamEventType.MESSAGE_END]
    assert end.data == {"stop_reason": "tool_use", "usage": {
        **usage, "input_tokens": 9, "output_tokens": 5, "reasoning_output_tokens": 3,
    }}


@pytest.mark.asyncio
async def test_gemini_opaque_tool_signature_survives_disk_and_stays_private(tmp_path):
    signature = {"google": {"thought_signature": "opaque-gemini-marker"}}
    details = [{"type": "reasoning.encrypted", "data": "opaque-router-marker"}]
    caps = OpenAIModelMetadata(tools=True, supported_parameters=("stream",))
    body = sse(
        chunk({"reasoning_content": "safe summary", "reasoning_details": details}),
        chunk({"tool_calls": [tool(0, "{}", id="one", name="read", extra_content=signature)]}),
        chunk(finish="tool_calls"), "data: [DONE]\n\n",
    )
    async with backend(lambda _: httpx.Response(200, content=body), capabilities=caps) as service:
        events = await collect(service, schemas=TOOLS)
    end = events[-1]
    store = ConversationStore(tmp_path)
    try:
        session_id = store.session_id
        store.append_message(end.message)
        store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("one", "found")))
    finally:
        store.close()
    reopened = ConversationStore(tmp_path, session_id=session_id)
    try:
        history = branch_messages(reopened)
    finally:
        reopened.close()
    for model, base, same in ((MODEL, BASE, True), ("openai:other/vendor/model", BASE, False),
                              ("openai:fixture/vendor/other", BASE, False), (MODEL, "https://other.invalid/v1", False)):
        def handler(request, same=same):
            payload = json.loads(request.content)
            assert "stream_options" not in payload and "parallel_tool_calls" not in payload
            row, result = payload["messages"]
            assert result == {"role": "tool", "tool_call_id": "one", "content": "found"}
            assert row["reasoning_details"] == details if same else "reasoning_details" not in row
            call, = row["tool_calls"]
            assert call["extra_content"] == signature if same else "extra_content" not in call
            return httpx.Response(200, content=sse(chunk({"content": "ok"}, "stop")))

        async with backend(handler, model=model, base=base, capabilities=caps) as service:
            assert (await collect(service, history, TOOLS))[-1].message.content == [TextContent("ok")]
    console = Console()
    with console.capture() as render:
        for event in events:
            rendered = render_event(event)
            if rendered is not None:
                console.print(rendered)
    assert "safe summary" in render.get() and "opaque-" not in render.get()


@pytest.mark.asyncio
async def test_vllm_null_fields_and_reasoning_content_without_done_marker():
    body = sse(
        chunk({"role": "assistant", "content": "", "tool_calls": []}),
        chunk({"content": None, "reasoning_content": "trace", "tool_calls": None}),
        chunk({"content": "answer", "reasoning_content": None}, "stop"),
    )
    async with backend(lambda _: httpx.Response(200, content=body)) as service:
        events = await collect(service)
    assert events[-1].message.content == [ThinkingContent("trace"), TextContent("answer")]


@pytest.mark.asyncio
async def test_unknown_capabilities_use_json_without_optional_fields_and_reject_images_before_io():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    async with backend(handler, capabilities=OpenAIModelMetadata()) as service:
        message = Message(MessageRole.USER, [ImageContent(PNG, "image/png")])
        with pytest.raises(OpenAICompatError, match="does not support image"):
            await collect(service, [message], TOOLS)
        assert requests == []
        events = await collect(service, [Message(MessageRole.USER, [TextContent("hi")])], TOOLS)
    assert events[-1].message.content == [TextContent("ok")]
    assert requests == [{"model": "vendor/model", "messages": [{"role": "user", "content": "hi"}]}]


@pytest.mark.asyncio
async def test_compaction_summary_is_sent_as_user_history():
    def handler(request):
        assert json.loads(request.content)["messages"] == [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "compacted history"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "continue"},
        ]
        return httpx.Response(200, content=sse(chunk({"content": "next answer"}, "stop")))

    history = [
        Message(MessageRole.SYSTEM, [TextContent("instructions")]),
        Message(MessageRole.COMPACTION, [TextContent("compacted history")]),
        Message(MessageRole.ASSISTANT, [TextContent("earlier answer")]),
        Message(MessageRole.USER, [TextContent("continue")]),
    ]
    async with backend(handler) as service:
        events = await collect(service, history)
    assert events[-1].message.content == [TextContent("next answer")]


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['{', '[]', '{} {}', '{"a":NaN}', '{"a":1,"a":2}'])
async def test_invalid_tool_arguments_cannot_publish_a_parallel_batch(arguments):
    stream = sse(chunk({"tool_calls": [tool(0, "{}", id="a", name="read"), tool(1, arguments, id="b", name="read")]}, "tool_calls"))
    async with backend(lambda _: httpx.Response(200, content=stream)) as service:
        run = service.complete([], [], control=completion_control())
        received = []
        try:
            with pytest.raises(OpenAICompatError, match="tool arguments"):
                async for event in run:
                    received.append(event)
        finally:
            await run.aclose()
    assert all(not e.tool_call and e.type is not StreamEventType.MESSAGE_END for e in received)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [float("nan"), "x" * 65536])
async def test_invalid_or_oversize_opaque_reasoning_fails_safely(value):
    body = sse(chunk({"reasoning_details": [{"data": value}]}, "stop"))
    async with backend(lambda _: httpx.Response(200, content=body)) as service:
        with pytest.raises(OpenAICompatError, match="reasoning metadata"):
            await collect(service)


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", [
    {"error": {"code": 502, "message": "do not display", "metadata": {"provider_name": "private upstream"}}},
    {"choices": [{"error": {"code": "server_is_overloaded", "message": "do not display"}}]},
    'event: error\ndata: {"code":"server_error","message":"do not display"}\n\n',
])
async def test_midstream_failure_is_safe_and_does_not_retry_after_output(frame):
    attempts = 0

    def handler(_):
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, content=sse(chunk({"content": "partial"}), frame))

    async with backend(handler) as service:
        with pytest.raises(OpenAICompatError, match="temporarily unavailable") as caught:
            await collect(service, attempts=2)
    assert caught.value.status_code in {500, 502, 529}
    assert "do not display" not in str(caught.value) and attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "code", "retryable"), [
    (400, "invalid_request", False), (401, "auth_error", False),
    (402, "insufficient_credits", False), (403, "permission_denied", False),
    (404, "invalid_request", False), (408, "http_error", True), (409, "http_error", True),
    (422, "invalid_request", False), (425, "http_error", True), (429, "rate_limit_error", True),
    *((status, "server_error", True) for status in (500, 502, 503, 504, 520, 521, 522, 523, 524, 529)),
])
async def test_http_status_error_matrix(status, code, retryable):
    def handler(_):
        return httpx.Response(status, json={"error": {"message": "sensitive provider body"}})

    async with backend(handler) as service:
        with pytest.raises(OpenAICompatError) as caught:
            await collect(service)
    error = caught.value
    assert (error.status_code, error.code, error.retryable, error.retry_after) == (status, code, retryable, None)
    assert "sensitive" not in str(error)


@pytest.mark.asyncio
async def test_retry_after_date_and_402_hold():
    date = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    responses = iter([httpx.Response(402, headers={"Retry-After": "90"}), httpx.Response(429, headers={"Retry-After": date})])
    async with backend(lambda _: next(responses)) as service:
        run = service.complete([], [], control=completion_control())
        try:
            hold = await anext(run)
            assert hold.data["kind"] == "provider_rate_limit_hold"
            assert hold.data["retry_after"] == 90
        finally:
            await run.aclose()
        with pytest.raises(OpenAICompatError) as caught:
            await collect(service)
    assert 0 < caught.value.retry_after <= 30


@pytest.mark.asyncio
async def test_timeout_is_mapped_without_transport_details():
    def handler(_):
        raise httpx.ReadTimeout("sensitive transport text")

    async with backend(handler) as service:
        with pytest.raises(OpenAICompatError, match="timed out") as caught:
            await collect(service)
    assert caught.value.retryable and caught.value.code == "timeout" and caught.value.__cause__ is None


@pytest.mark.asyncio
async def test_cancel_stream_drains_response_and_retired_backend_refuses_new_work():
    stream = Fragmented(sse(chunk({"content": "partial"})), blocked=True)
    async with backend(lambda _: httpx.Response(200, stream=stream)) as service:
        task = asyncio.create_task(collect(service))
        try:
            await await_or_fail(stream.reading.wait(), what="read first chunk")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="cancel completion")
            assert stream.closed.is_set()
            await service.aclose()
            with pytest.raises(RuntimeError, match="retired"):
                await collect(service)
        finally:
            stream.release.set()
            if not task.done():
                task.cancel()
                await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain cancelled test task")


@pytest.mark.asyncio
async def test_serve_projects_visible_reasoning_and_usage_but_not_opaque_metadata(tmp_path, monkeypatch):
    (tmp_path / "settings.toml").write_text(f'''
[openai.endpoints.fixture]
base_url = "{BASE}"
auth = "none"
''')
    marker = "opaque-private-replay-data"
    requests = []

    def handler(request):
        assert request.url.host == "fixture.invalid"
        assert "authorization" not in request.headers
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json={"data": [{"id": "vendor/model"}]})
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {
                "content": "answer", "reasoning_content": "visible trace",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": marker}],
            }}], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001},
        })

    transport = httpx.MockTransport(handler)
    real_sync, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="openai")
    await server.start()
    try:
        client = ServeClient(*await asyncio.open_connection("127.0.0.1", server.port))
        try:
            await client.request("hello", "hello", {
                "protocol_version": "1.2", "features": ["session_history_fidelity"],
                "token": tcp_token(tmp_path, server.port),
            })
            created = await client.request("new", "new_session", {"model": MODEL, "provider": "openai"})
            assert "result" in created, created
            session = created["result"]["session"]["session_id"]
            sent = await client.request("send", "send", {"text": "hello"})
            assert "result" in sent, sent
            trace = await client.event("assistant_delta")
            assert trace["delta"] == "visible trace"
            usage = (await client.event("usage"))["usage"]
            assert (usage["input_tokens"], usage["output_tokens"], usage["cost"]) == (10, 2, 0.001)
            message = await client.event("assistant_message")
            assert "answer" in json.dumps(message) and marker not in json.dumps(message)
            await client.event("agent_end")
            history = await client.request("history", "session_history", {"session_id": session})
            assert "result" in history and marker not in json.dumps(history)
        finally:
            await client.close()
    finally:
        await server.close()
    assert len(requests) == 1 and requests[0]["model"] == "vendor/model"


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "code", "message"), [
    (401, "auth_error", ("account openai:work is unavailable; sign in again or run "
     "'zeta login openai --account work --paste --replace'")),
    (402, "insufficient_credits", "OpenAI-compatible endpoint has insufficient credits"),
])
async def test_serve_openai_http_error_is_safe(tmp_path, monkeypatch, status, code, message):
    from zeta.accounts.login import import_openai_key

    key, body = "fixture-auth-secret", "sensitive provider body"
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    (tmp_path / "settings.toml").write_text(f'''
[openai.endpoints.fixture]
base_url = "{BASE}"
auth = "key"
account = "work"
''')
    await asyncio.to_thread(import_openai_key, tmp_path, "work", key)
    requests = []

    def handler(request):
        if request.method == "GET":
            assert request.url.path == "/v1/models" and "authorization" not in request.headers
            return httpx.Response(200, json={"data": [{"id": "vendor/model"}]})
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {key}"
        requests.append(request)
        return httpx.Response(status, json={"error": {"message": f"{body}: {key}"}})

    transport = httpx.MockTransport(handler)
    real_sync, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="openai")
    await server.start()
    try:
        client = ServeClient(*await asyncio.open_connection("127.0.0.1", server.port))
        try:
            await client.request("hello", "hello", {
                "protocol_version": "1.2", "features": ["account_list_idle_v1"],
                "token": tcp_token(tmp_path, server.port),
            })
            created = await client.request("new", "new_session", {"model": MODEL, "provider": "openai"})
            assert "result" in created, created
            sent = await client.request("send", "send", {"text": "hello"})
            assert "result" in sent, sent
            error = await await_or_fail(client.event("error"), what="OpenAI error event")
            assert error["error"] == {"code": code, "message": message}
            await await_or_fail(client.event("agent_end"), what="OpenAI turn end")
            catalog = (await client.request("list", "account_list"))["result"]
            account, = catalog["data"]["accounts"]
            assert (account["account"], account["available"]) == ("openai:work", status != 401)
            replies = json.dumps((created, sent, error, catalog))
            assert key not in replies and body not in replies
        finally:
            await client.close()
    finally:
        await server.close()
    assert len(requests) == 1
