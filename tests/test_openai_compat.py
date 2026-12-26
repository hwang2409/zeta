"""Chat Completions wire fixtures through the public completion owner."""

import asyncio
import base64
import json
import os
import runpy
import socket
import tempfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
from rich.console import Console
from rich.text import Text

from tests.support.branch_reads import branch_messages
from tests.support.completion import completion_control
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.serve_contract import ServeClient, ServeContract
from tests.support.server_client import tcp_token
from zeta.cli.main import build_parser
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
from zeta.tui import app as tui_app
from zeta.tui.bootstrap import build_backend, create_app
from zeta.tui.paste_runtime import StagedImage
from zeta.tui.render import render_event, render_thought_live

MODEL = "openai:fixture/vendor/model"
BASE = "https://fixture.invalid/v1"
TOOLS = [{"name": "read", "input_schema": {"type": "object"}}]
STREAM = OpenAIModelMetadata(
    input_modalities=("text", "image"), tools=True,
    supported_parameters=("tools", "tool_choice", "parallel_tool_calls", "reasoning", "temperature"),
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


ROUTER_DETAILS = [{"type": "reasoning.encrypted", "data": "opaque-router-fixture", "index": 0}]
ROUTER_USAGE = {"prompt_tokens": 9, "completion_tokens": 5, "cost": 0.001, "cost_details": {"upstream_inference_cost": 0.0009}, "completion_tokens_details": {"reasoning_tokens": 3}}


def router_stream():
    return sse(
        ": OPENROUTER PROCESSING\r\n\r\n", "data: {\"choices\":\r\ndata: []}\r\n\r\n",
        chunk({"reasoning": "check", "reasoning_details": ROUTER_DETAILS}),
        chunk({"content": "café", "tool_calls": [tool(1, '{"path":', id="b", name="read")]}),
        chunk({"tool_calls": [tool(0, '{"p', id="a", name="re"), tool(1, '"b"}')]}),
        chunk({"tool_calls": [tool(0, 'ath":"a"}', name="ad")]}),
        chunk(finish="tool_calls"), {"choices": [], "usage": ROUTER_USAGE},
        "data: [DONE]\r\n\r\ndata: unparseable\r\n\r\n",
    )


@pytest.mark.asyncio
async def test_openrouter_fragmented_parallel_tools_images_and_trailing_usage():
    stream = Fragmented(router_stream())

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
        **ROUTER_USAGE, "input_tokens": 9, "output_tokens": 5, "reasoning_output_tokens": 3,
    }}


GEMINI_SIGNATURE = {"google": {"thought_signature": "opaque-gemini-marker"}}
GEMINI_DETAILS = [{"type": "reasoning.encrypted", "data": "opaque-router-marker"}]


def gemini_stream():
    return sse(
        chunk({"reasoning_content": "safe summary", "reasoning_details": GEMINI_DETAILS}),
        chunk({"content": "checking files", "tool_calls": [tool(0, '{"path":"a"}', id="one", name="read", extra_content=GEMINI_SIGNATURE)]}),
        chunk(finish="tool_calls"), "data: [DONE]\n\n",
    )


@pytest.mark.asyncio
async def test_gemini_opaque_tool_signature_survives_disk_and_stays_private(tmp_path):
    caps = OpenAIModelMetadata(tools=True)
    body = gemini_stream()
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
            assert payload["stream"] is True and payload["stream_options"] == {"include_usage": True}
            assert "parallel_tool_calls" not in payload
            row, result = payload["messages"]
            assert result == {"role": "tool", "tool_call_id": "one", "content": "found"}
            assert row["reasoning_details"] == GEMINI_DETAILS if same else "reasoning_details" not in row
            call, = row["tool_calls"]
            assert call["extra_content"] == GEMINI_SIGNATURE if same else "extra_content" not in call
            return httpx.Response(200, content=sse(chunk({"content": "ok"}, "stop")))

        async with backend(handler, model=model, base=base, capabilities=caps) as service:
            assert (await collect(service, history, TOOLS))[-1].message.content == [TextContent("ok")]
    console = Console()
    with console.capture() as render:
        for event in events:
            rendered = render_event(event)
            if rendered is not None:
                console.print(rendered)
        # Live thoughts render through the stream's thought renderer.
        for block in end.message.content:
            if isinstance(block, ThinkingContent):
                console.print(render_thought_live(block.text, provider="openai"))
    assert "safe summary" in render.get() and "opaque-" not in render.get()


def vllm_stream():
    return sse(
        chunk({"role": "assistant", "content": "", "tool_calls": []}),
        chunk({"content": None, "reasoning_content": "trace", "tool_calls": None}),
        chunk({"content": "answer", "reasoning_content": None}, "stop"),
    )


@pytest.mark.asyncio
async def test_vllm_null_fields_and_reasoning_content_without_done_marker():
    async with backend(lambda _: httpx.Response(200, content=vllm_stream())) as service:
        events = await collect(service)
    assert events[-1].message.content == [ThinkingContent("trace"), TextContent("answer")]


@pytest.mark.asyncio
async def test_unknown_capabilities_stream_with_usage_without_tools_and_reject_images_before_io():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=sse(chunk({"content": "ok"}, "stop")))

    async with backend(handler, capabilities=OpenAIModelMetadata()) as service:
        message = Message(MessageRole.USER, [ImageContent(PNG, "image/png")])
        with pytest.raises(OpenAICompatError, match="does not support image"):
            await collect(service, [message], TOOLS)
        assert requests == []
        events = await collect(service, [Message(MessageRole.USER, [TextContent("hi")])], TOOLS)
    assert events[-1].message.content == [TextContent("ok")]
    assert requests == [{
        "model": "vendor/model", "messages": [{"role": "user", "content": "hi"}],
        "stream": True, "stream_options": {"include_usage": True},
    }]


@pytest.mark.asyncio
async def test_openrouter_catalog_without_stream_params_streams_and_override_omits_include_usage(tmp_path):
    from zeta.config.settings import validate_home_settings
    from zeta.models.catalog import publish_openai_metadata
    from zeta.providers.openai_catalog import refresh_openai_catalog

    settings = f'''
[openai.endpoints.fixture]
base_url = "{BASE}"
auth = "none"
catalog = "openrouter"

[openai.endpoints.fixture.models."vendor/no-usage"]
stream_usage = false
'''
    endpoints = validate_home_settings(settings.encode(), tmp_path).openai_endpoints
    catalog_reply = {"data": [
        {
            "id": "vendor/model", "context_length": 32768,
            "architecture": {"input_modalities": ["text"]},
            "supported_parameters": ["tools", "tool_choice", "reasoning", "temperature"],
        },
        {
            "id": "vendor/no-usage", "context_length": 32768,
            "architecture": {"input_modalities": ["text"]},
            "supported_parameters": ["tools", "tool_choice", "reasoning", "temperature"],
        },
    ]}
    try:
        published = refresh_openai_catalog(
            tmp_path, endpoints, transport=httpx.MockTransport(lambda _: httpx.Response(200, json=catalog_reply)),
        )
        sent: list[dict] = []

        def handler(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, content=sse(chunk({"content": "ok"}, "stop"), {"choices": [], "usage": ROUTER_USAGE}))

        async with backend(handler, model=MODEL, capabilities=published[MODEL]) as service:
            await collect(service, [Message(MessageRole.USER, [TextContent("hi")])], TOOLS)
        no_usage_model = "openai:fixture/vendor/no-usage"
        async with backend(handler, model=no_usage_model, capabilities=published[no_usage_model]) as service:
            await collect(service, [Message(MessageRole.USER, [TextContent("hi")])], TOOLS)
    finally:
        publish_openai_metadata({})

    assert sent[0]["stream"] is True and sent[0]["stream_options"] == {"include_usage": True}
    assert sent[1]["stream"] is True and "stream_options" not in sent[1]


@pytest.mark.asyncio
async def test_probe_readiness_on_openai_backend_ready_and_retry(tmp_path):
    from zeta.accounts import AccountId, AccountStore
    from zeta.accounts.static import StaticCredentials
    from zeta.providers.recovery_probe import Readiness, probe_readiness

    credential = StaticCredentials(AccountStore(tmp_path), AccountId("openai", "work"))
    await asyncio.to_thread(credential.save, "fixture-probe-key")
    requests: list[tuple[str | None, dict]] = []
    responses = iter([
        httpx.Response(200, content=sse(chunk({"content": "x"}, "stop"))),
        httpx.Response(429, headers={"Retry-After": "12"}),
        httpx.Response(401),
    ])

    def handler(request):
        requests.append((request.headers.get("authorization"), json.loads(request.content)))
        return next(responses)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = OpenAICompatBackend(
            model=MODEL, base_url=BASE, capabilities=OpenAIModelMetadata(), client=client, credential=credential,
        )
        try:
            assert service.token_store is credential
            assert await probe_readiness(service) is Readiness.READY
            assert await probe_readiness(service) is Readiness.RETRY
            assert await probe_readiness(service) is Readiness.STOP
        finally:
            await service.aclose()

    assert len(requests) == 3
    for auth, payload in requests:
        assert auth == "Bearer fixture-probe-key"
        assert payload["stream"] is True and payload["max_tokens"] == 1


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
@pytest.mark.parametrize(("status", "code", "message"), [
    (401, "auth_error", ("account openai:work is unavailable; sign in again or run "
     "'zeta login openai --account work --paste --replace'")),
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


REAL_HTTP = httpx.HTTPTransport.handle_request
REAL_ASYNC_HTTP = httpx.AsyncHTTPTransport.handle_async_request


@pytest.fixture
def loopback_only(tmp_path, monkeypatch):
    # Reuse the bench guard in the child without bypassing pytest's write guard.
    bench = Path(__file__).resolve().parents[1] / "scripts" / "bench" / "replay_primitives.py"
    sandbox = runpy.run_path(str(bench))
    site = tmp_path / "loopback-site"
    site.mkdir()
    pythonpath = os.environ["PYTHONPATH"]
    previous = Path(pythonpath.split(os.pathsep)[0]) / "sitecustomize.py"
    (site / "sitecustomize.py").write_text(
        f"import runpy\nrunpy.run_path({str(previous)!r})\n" + sandbox["GUARD_SOURCE"]
    )
    guard_log = tmp_path / "network-guard.log"
    monkeypatch.setenv("PYTHONPATH", f"{site}{os.pathsep}{pythonpath}")
    monkeypatch.setenv("ZETA_BENCH_GUARD_LOG", str(guard_log))
    for name in tuple(os.environ):
        if sandbox["is_credential_name"](name) or name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    connect, resolve = socket.socket.connect, socket.getaddrinfo

    def check(host):
        if host not in {"127.0.0.1", "localhost", "::1", None}:
            guard_log.write_text(f"non-loopback address: {host!r}")
            raise AssertionError("only loopback is allowed")

    def local_connect(sock, address):
        if isinstance(address, tuple):
            check(address[0])
        return connect(sock, address)

    def local_resolve(host, *args, **kwargs):
        check(host)
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", REAL_HTTP)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", REAL_ASYNC_HTTP)
    monkeypatch.setattr(tui_app, "build_backend", build_backend)
    monkeypatch.setattr(socket.socket, "connect", local_connect)
    monkeypatch.setattr(socket, "getaddrinfo", local_resolve)
    yield
    assert not guard_log.exists(), guard_log.read_text() if guard_log.exists() else ""


@asynccontextmanager
async def offline_endpoint(parameters, bodies, *, pricing=None):
    requests, errors = [], []

    async def respond(reader, writer):
        try:
            headers = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), hang_guard(10))).decode()
            method, url, _ = headers.splitlines()[0].split()
            headers = dict(line.lower().split(":", 1) for line in headers.splitlines()[1:] if line)
            assert "authorization" not in headers
            if (method, url.split("?", 1)[0]) == ("GET", "/v1/models"):
                model_row = {
                    "id": "vendor/model", "context_length": 32768,
                    "architecture": {"input_modalities": ["text", "image"]},
                    "supported_parameters": parameters,
                }
                if pricing is not None:
                    model_row["pricing"] = pricing
                body = json.dumps({"data": [model_row]}).encode()
                media_type = "application/json"
            else:
                assert (method, url) == ("POST", "/v1/chat/completions")
                payload = await asyncio.wait_for(reader.readexactly(int(headers["content-length"])), hang_guard(10))
                body = bodies[len(requests)]
                requests.append(json.loads(payload))
                media_type = "text/event-stream"
            writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: {media_type}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode())
            async for piece in Fragmented(body):
                writer.write(piece)
                await writer.drain()
        except (AssertionError, OSError, ValueError, IndexError, asyncio.IncompleteReadError) as exc:
            errors.append(repr(exc))
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(respond, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        # Only the fixture catalog uses OpenRouter's capability schema. The
        # completion bytes below come from all three Chat Completions dialects.
        yield f'''yolo = true
[openai.endpoints.fixture]
base_url = "http://127.0.0.1:{port}/v1"
auth = "none"
catalog = "openrouter"
''', requests
    assert not errors, errors


async def tui_turn(root, settings, prompt, image, monkeypatch):
    home = root / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(settings)
    with monkeypatch.context() as local:
        local.chdir(root)
        local.setenv("ZETA_HOME", str(home))
        local.setenv("ZETA_ACCOUNT_HOME", str(home))
        local.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
        args = build_parser().parse_args(["--provider", "openai", "--model", MODEL, "--no-auto-memory"])
        app = await asyncio.to_thread(create_app, args)
        async with owned_app(app):
            app._active_session = app._make_session()
            if image:
                path = root / "pixel.png"
                path.write_bytes(base64.b64decode(PNG))
                prompt += " " + app._finish_image_paste(StagedImage(path, ImageContent(PNG, "image/png")))
            await app._handle_prompt_value(prompt)
            assert app._active_task is not None
            await await_or_fail(app._active_task, what="OpenAI TUI turn")
            app._active_session = None
            status = await app._slash_commands.dispatch(app, "/status")
            assert status is not None and " / 32768\n" in status and "fill: [" in status
            assert "fill: [????????????????????] unknown" not in status
            # A finished thought renders folded; open the folds to read its trace.
            app._transcript.toggle_all_folds()
            visible = "\n".join(Text.from_ansi(line).plain for line in app._transcript.lines(120)) + "\n" + status
            stored = json.dumps([message.to_dict() for message in branch_messages(app.loop.store)])
    return visible, stored


async def serve_turn(root, settings, prompt, image, monkeypatch, *, first_run=False):
    home = root / "home"
    assert not (home / "accounts").exists()
    with monkeypatch.context() as local:
        local.setenv("ZETA_ACCOUNT_HOME", str(home))
        contract = await ServeContract.start(
            root, "unix", scripted_provider=False, provider="openai", model=MODEL, settings=settings,
        )
        try:
            if first_run:
                old = await contract.connect()
                assert "result" in await old.request("hello", "hello", {"protocol_version": "1.1"})
                catalog = (await old.request("catalog", "model_catalog"))["result"]
                assert "model_metadata" not in catalog
                assert "error" in await old.request("import", "account_import_key")
                created = await old.request("new", "new_session", {"model": MODEL, "provider": "openai"})
                sid = created["result"]["session"]["session_id"]
                legacy_settings = (await old.request("settings", "session_settings", {"session_id": sid}))["result"]
                assert set(legacy_settings) == {"model", "approval_mode", "plan_mode"}
                await old.close()
            client = await contract.connect()
            assert "result" in await client.request("hello", "hello", {
                "protocol_version": "1.2", "features": [
                    "session_history_fidelity", "openai_model_metadata", "account_list_idle_v1",
                    "openai_account_import_v1",
                ],
            })
            created = await client.request("new", "new_session", {"model": MODEL, "provider": "openai"})
            assert "result" in created, created
            sid = created["result"]["session"]["session_id"]
            if first_run:
                catalog = (await client.request("catalog", "model_catalog"))["result"]
                assert catalog["model_metadata"][MODEL]["context_window"] == 32768
                assert not (await client.request("accounts", "account_list"))["result"]["data"]["accounts"]
                session_settings = (await client.request("settings", "session_settings", {"session_id": sid}))["result"]
                assert session_settings["model_metadata"] == catalog["model_metadata"][MODEL]
            method, params = "send", {"text": prompt, "session_id": sid}
            if image:
                method = "send_images"
                params["images"] = [{"name": "pixel.png", "mime_type": "image/png", "data": PNG}]
            sent = await client.request("send", method, params)
            assert "result" in sent, sent
            frames = await client.event("agent_end", collect=True)
            status = (await client.request("status", "slash_run", {"text": "/status", "session_id": sid}))["result"]["text"]
            assert " / 32768\n" in status and "fill: [" in status and "fill: [????????????????????] unknown" not in status
            history = await client.request("history", "session_history", {"session_id": sid})
            assert "result" in history, history
        finally:
            await contract.close()
    return json.dumps([frames, history, status], ensure_ascii=False), (home / "sessions" / sid / "conversation.jsonl").read_text()


@pytest.mark.asyncio
@pytest.mark.usefixtures("loopback_only")
@pytest.mark.parametrize(("dialect", "parameters", "body", "reasoning", "tools"), [
    ("openrouter", STREAM.supported_parameters, router_stream(), "check", {"a", "b"}),
    ("gemini", ("tools",), gemini_stream(), "safe summary", {"one"}),
    ("vllm", (), vllm_stream(), "trace", set()),
], ids=["openrouter", "gemini", "vllm"])
async def test_openai_dialects_reach_fresh_tui_and_serve(tmp_path, monkeypatch, dialect, parameters, body, reasoning, tools):
    bodies = [body, sse(chunk({"content": "answer"}, "stop"))] if tools else [body]
    for surface in (tui_turn, serve_turn):
        with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
            root = Path(directory)
            for name in ("a", "b"):
                (root / name).write_text(f"file-result-{name}")
            async with offline_endpoint(
                parameters,
                bodies,
                pricing={"prompt": "0.000002", "completion": "0.000006"} if dialect == "openrouter" else None,
            ) as (settings, requests):
                visible, stored = await surface(root, settings, "look", dialect == "openrouter", monkeypatch)
        assert not root.exists()
        assert reasoning in visible and "answer" in visible and "opaque-" not in visible
        assert len(requests) == len(bodies) and all(r["model"] == "vendor/model" for r in requests)
        if tools:
            messages = requests[1]["messages"]
            results = {row["tool_call_id"]: row["content"] for row in messages if row["role"] == "tool"}
            assert results.keys() == tools
            assert all(f"file-result-{('a' if call == 'one' else call)}" in result for call, result in results.items())
            assistant = next(row for row in messages if row.get("tool_calls"))
            assert assistant["reasoning_details"] == (ROUTER_DETAILS if dialect == "openrouter" else GEMINI_DETAILS)
            assert assistant["reasoning_details"][0]["data"] in stored
        if dialect == "gemini":
            assert assistant["tool_calls"][0]["extra_content"] == GEMINI_SIGNATURE
            assert "opaque-gemini-marker" in stored
        elif dialect == "openrouter":
            assert "data:image/png;base64," in json.dumps(requests[0])
            assert "café" in visible
            assert "estimated_cost_usd: $0.000048" in visible
            if surface is serve_turn:
                assert '"input_tokens": 9' in visible and '"output_tokens": 5' in visible
        else:
            assert set(requests[0]) == {"model", "messages", "stream", "stream_options"}
            assert "estimated_cost_usd: unavailable" in visible


@pytest.mark.asyncio
@pytest.mark.usefixtures("loopback_only")
async def test_openai_serve_cli_first_run_without_credentials(tmp_path, monkeypatch):
    body = sse(chunk({
        "reasoning": "visible trace", "reasoning_details": ROUTER_DETAILS, "content": "answer",
    }, "stop"), {"choices": [], "usage": ROUTER_USAGE})
    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory)
        async with offline_endpoint(STREAM.supported_parameters, [body]) as (settings, requests):
            visible, stored = await serve_turn(root, settings, "hello", False, monkeypatch, first_run=True)
        assert not (root / "home" / "accounts" / "openai").exists()
    assert not root.exists() and len(requests) == 1
    assert "visible trace" in visible and "answer" in visible
    assert '"input_tokens": 9' in visible and '"output_tokens": 5' in visible
    assert "opaque-router-fixture" not in visible and "opaque-router-fixture" in stored
