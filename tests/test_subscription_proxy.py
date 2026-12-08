import asyncio
import json
import logging
import os
import stat
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx
import pytest

from tests.support.completion import completion_control, control_completion_deadline
from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail
from zeta.accounts import AccountCredentials
from zeta.accounts import store as account_store
from zeta.oauth import OAuthTokens
from zeta.protocol.types import Message, MessageRole, StreamEventType, TextContent
from zeta.providers import factory as provider_factory
from zeta.providers.anthropic import AnthropicBackend, AnthropicCredentialDriver
from zeta.subscription_proxy import request, routing, runtime

MODEL = "claude:one/claude-sonnet-4-6"
BASIC = {"model": MODEL, "messages": [{"role": "user", "content": "prompt-canary"}], "max_tokens": 1}
TOOL = {"type": "tool_use", "id": "call-1", "name": "tool", "input": {"arg": "argument-canary"}}
RESULT = {"type": "tool_result", "tool_use_id": "call-1", "content": [
    {"type": "text", "text": "result-canary"}, {"type": "text", "text": ""},
], "is_error": True}
USAGE = {"input_tokens": 2, "output_tokens": 1, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 4}


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    return home


def forbidden(*_args, **_kwargs):
    pytest.fail("unexpected access to the backend, credential, or network seam")


@asynccontextmanager
async def launched(home, *, factory=forbidden):
    async with runtime.ProxyRuntime(home, factory=factory) as path:
        descriptor = json.loads(path.read_text())
        yield path, descriptor


def wire(descriptor, body=BASIC, *, start=b"POST /v1/messages HTTP/1.1", changes=(), extra=()):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    host = urlsplit(descriptor["base_url"]).netloc.encode()
    headers = {
        b"Host": host, b"Authorization": b"Bearer " + descriptor["bearer"].encode(),
        b"Content-Type": b"application/json", b"anthropic-version": b"2023-06-01",
        b"Content-Length": str(len(data)).encode(),
    }
    for key, value in changes:
        if value is None:
            headers.pop(key)
        else:
            headers[key] = value
    return b"\r\n".join([start, *(key + b": " + val for key, val in headers.items()), *extra, b"", data])


@asynccontextmanager
async def connection(descriptor, *, timeout=5):
    reader, writer = await asyncio.open_connection("127.0.0.1", urlsplit(descriptor["base_url"]).port)
    try:
        async with asyncio.timeout(timeout):
            yield reader, writer
    finally:
        writer.close()
        await writer.wait_closed()


async def reply(reader):
    first, *lines = (await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")
    headers = dict(line.decode().lower().split(": ", 1) for line in lines if line)
    return int(first.split()[1]), headers, json.loads(await reader.readexactly(int(headers["content-length"])))


async def exchange(descriptor, data):
    async with connection(descriptor) as (reader, writer):
        writer.write(data)
        return await reply(reader)


@pytest.mark.asyncio
async def test_envelope_and_descriptor(fake_home, monkeypatch):
    loop_thread = threading.get_ident()
    filesystem_threads = []
    publish, unlink = runtime.atomic_publish, os.unlink
    name = f"subscription-proxy.{os.getpid()}.json"

    def record_publish(*args):
        filesystem_threads.append(("publish", threading.get_ident()))
        return publish(*args)

    def record_unlink(path, *args, **kwargs):
        if path == name:
            filesystem_threads.append(("remove", threading.get_ident()))
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(runtime, "atomic_publish", record_publish)
    monkeypatch.setattr(os, "unlink", record_unlink)
    async with launched(fake_home) as (path, descriptor):
        assert set(descriptor) == {"version", "base_url", "bearer", "pid"}
        assert descriptor["version"] == 1 and descriptor["pid"] == os.getpid()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        for start in [b"GET /v1/messages HTTP/1.1", b"POST /v1/messages HTTP/1.0",
                      b"POST /v1/messages?x HTTP/1.1", b"POST http://127.0.0.1/v1/messages HTTP/1.1",
                      b"P" * request.REQUEST_LINE]:
            assert (await exchange(descriptor, wire(descriptor, start=start)))[0] == 400
        for key, value in [(b"Host", b"localhost"), (b"Host", None),
                           (b"Content-Type", b"application/json; charset=utf-8"),
                           (b"anthropic-version", b"wrong"), (b"Content-Length", b"5, 5"),
                           (b"Content-Length", None), (b"Connection", b"upgrade")]:
            assert (await exchange(descriptor, wire(descriptor, changes=[(key, value)])))[0] == 400
        for extra in [[b"Origin:"], [b"Host: duplicate"], [b"Content-Length: 2"],
                      [b"Transfer-Encoding: chunked"], [b"Content-Encoding: gzip"],
                      [b"Upgrade: websocket"], [b"Trailer: something"], [b" expect: fold"],
                      [b"anthropic-beta: anything"], [b"anthropic-other: anything"],
                      [b"X: " + b"a" * request.HEADER_LINE],
                      [b"X: " + b"a" * 7000] * 5, [b"X: x"] * request.HEADER_COUNT]:
            assert (await exchange(descriptor, wire(descriptor, extra=extra)))[0] == 400
        oversized = wire(descriptor, b"", changes=[(b"Content-Length", str(request.BODY + 1).encode())])
        assert (await exchange(descriptor, oversized))[0] == 413
        alternate = wire(descriptor, {**BASIC, "stream": True}, changes=[(b"Authorization", None)],
                         extra=[b"x-api-key: " + descriptor["bearer"].encode()])
        status, _, data = await exchange(descriptor, alternate)
        assert (status, data["error"]["type"]) == (404, "not_found_error")
    assert not path.exists()
    assert [operation for operation, _ in filesystem_threads] == ["publish", "remove"]
    assert all(thread != loop_thread for _, thread in filesystem_threads)

    path.parent.chmod(0o755)
    try:
        with pytest.raises(RuntimeError, match="Subscription proxy could not start"):
            async with launched(fake_home):
                pytest.fail("published a descriptor outside the private run directory")
        assert not path.exists()
    finally:
        path.parent.chmod(0o700)


@pytest.mark.asyncio
async def test_home_with_dotdot_publishes_under_the_normalized_home(fake_home):
    (fake_home / "sub").mkdir(mode=0o700)
    async with launched(fake_home / "sub" / "..") as (path, _):
        assert path.parent == fake_home / "run"


@pytest.mark.asyncio
async def test_cancelled_startup_rolls_back_descriptor(fake_home, monkeypatch):
    loop = asyncio.get_running_loop()
    published = asyncio.Event()
    release = threading.Event()
    publish = runtime.atomic_publish

    def pause_after_publish(*args):
        publish(*args)
        loop.call_soon_threadsafe(published.set)
        assert release.wait(10)

    monkeypatch.setattr(runtime, "atomic_publish", pause_after_publish)
    owner = runtime.ProxyRuntime(fake_home, factory=forbidden)
    startup = asyncio.create_task(owner.__aenter__())
    try:
        await asyncio.wait_for(published.wait(), 10)
    finally:
        startup.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(startup, 10)
    assert not list((fake_home / "run").glob("subscription-proxy.*.json"))


@pytest.mark.asyncio
async def test_descriptor_removal_does_not_hold_shutdown_open(fake_home, monkeypatch):
    loop = asyncio.get_running_loop()
    removed = asyncio.Event()
    release = threading.Event()
    unlink = os.unlink
    name = f"subscription-proxy.{os.getpid()}.json"

    def pause_before_removal(path, *args, **kwargs):
        if path != name:
            return unlink(path, *args, **kwargs)
        try:
            assert release.wait(10)
        finally:
            unlink(path, *args, **kwargs)
            loop.call_soon_threadsafe(removed.set)

    monkeypatch.setattr(os, "unlink", pause_before_removal)
    monkeypatch.setattr(runtime, "SHUTDOWN_SECONDS", 0.05)
    try:
        async with asyncio.timeout(10), launched(fake_home) as (path, _):
            pass
        assert path.exists() and not removed.is_set()
    finally:
        release.set()
        await asyncio.wait_for(removed.wait(), 10)
    assert not path.exists()


@pytest.mark.asyncio
async def test_auth_failure_rate_is_shared_before_body(fake_home, monkeypatch):
    now = 0.0
    monkeypatch.setattr(request, "monotonic", lambda: now)
    async with launched(fake_home) as (_, descriptor):
        invalid = [([(b"Authorization", None)], []), ([(b"Authorization", b"Bearer wrong")], []),
                   ([(b"Authorization", b"Basic wrong")], []), ([], [b"Authorization: duplicate"]),
                   ([], [b"x-api-key: wrong"]), ([(b"Authorization", None)], [b"x-api-key: wrong"] * 2)]
        for index in range(request.AUTH_ATTEMPTS):
            changes, extra = invalid[index % len(invalid)]
            data = wire(descriptor, b"", changes=[*changes, (b"Content-Length", b"1000")], extra=extra)
            assert (await exchange(descriptor, data))[0] == 401
        status, headers, _ = await exchange(descriptor, wire(descriptor))
        assert (status, headers["retry-after"]) == (429, "1")
        now += request.AUTH_WINDOW
        assert (await exchange(descriptor, wire(descriptor, {**BASIC, "stream": "yes"})))[0] == 400


@pytest.mark.asyncio
async def test_peer_socket_and_read_deadlines(fake_home, monkeypatch):
    monkeypatch.setattr(request, "HEADER_SECONDS", 0.15)
    monkeypatch.setattr(request, "BODY_SECONDS", 0.15)
    monkeypatch.setattr(request, "IDLE_SECONDS", 0.3)
    async with launched(fake_home) as (_, descriptor):
        async with connection(descriptor) as (reader, writer):
            writer.write(b"P")
            assert (await reply(reader))[0] == 400
        async with connection(descriptor) as (reader, writer):
            writer.write(wire(descriptor, b"", changes=[(b"Content-Length", b"9")]))
            assert (await reply(reader))[0] == 400
        async with connection(descriptor) as (reader, _):
            assert await reader.read() == b""
        ties = []
        try:
            for _ in range(runtime.SOCKETS):
                ties.append(await asyncio.open_connection("127.0.0.1", urlsplit(descriptor["base_url"]).port))
            async with connection(descriptor) as (reader, _):
                assert await asyncio.wait_for(reader.read(), 10) == b""
        finally:
            for _, writer in ties:
                writer.close()
                await writer.wait_closed()
        monkeypatch.setattr(runtime, "ip_address", lambda _: type("Peer", (), {"is_loopback": False})())
        async with connection(descriptor) as (reader, _):
            assert await asyncio.wait_for(reader.read(), 10) == b""


def with_content(*blocks, role="user"):
    return {**BASIC, "messages": [{"role": role, "content": list(blocks)}]}


@pytest.mark.asyncio
async def test_closed_input_before_route_factory_or_credentials(fake_home, monkeypatch):
    monkeypatch.setattr(routing, "route", forbidden)
    monkeypatch.setattr(AccountCredentials, "access_token", forbidden)
    monkeypatch.setattr(AccountCredentials, "access_existing_token", forbidden)
    monkeypatch.setattr(AnthropicCredentialDriver, "refresh", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    fields = "temperature top_p top_k stop_sequences tool_choice thinking metadata service_tier output_config container context_management mcp_servers future"
    text = {"type": "text", "text": "x"}
    tool = {"name": "tool", "input_schema": {"type": "object"}}
    bad = [{**BASIC, key: None} for key in fields.split()] + [
        {**BASIC, "stream": 0}, {**BASIC, "max_tokens": True}, {**BASIC, "max_tokens": 0},
        {**BASIC, "model": "x" * 513}, {**BASIC, "messages": []},
        {**BASIC, "system": []}, {**BASIC, "system": [{**text, "cache_control": {}}]},
        {**BASIC, "messages": [{"role": "system", "content": "x"}]},
        {**BASIC, "messages": [{"role": "user", "content": "x", "extra": True}]},
        {**BASIC, "messages": BASIC["messages"] * 1025}, with_content(*([text] * 1025)),
        with_content({**text, "citations": []}), with_content(TOOL), with_content(RESULT),
        with_content({**TOOL, "input": []}, role="assistant"),
        with_content({**TOOL, "id": "x" * 257}, role="assistant"),
        with_content({**TOOL, "cache_control": {}}, role="assistant"),
        with_content(TOOL, role="assistant"),
        {**BASIC, "tools": [tool] * 257}, {**BASIC, "tools": [{**tool, "input_schema": {"type": "string"}}]},
        *[{**BASIC, "tools": [{**tool, field: False}]} for field in ("type", "cache_control", "strict", "defer_loading")],
        *[with_content({"type": kind}) for kind in ("image", "document", "thinking", "redacted_thinking", "server_tool_use")],
        b'{"a":1,"a":2}', b'{"value":NaN}', b'{"value":1e1000}', b'{"value":"\\ud800"}', b'\xff',
        b"[" * 65 + b"0" + b"]" * 65, with_content({**text, "text": "x" * (request.STRING + 1)}),
    ]
    assistant = {"role": "assistant", "content": [TOOL]}
    bad.extend({**BASIC, "messages": [assistant, {"role": "user", "content": blocks}]}
               for blocks in ([{**RESULT, "extra": True}], [{**RESULT, "is_error": 0}],
                              [{**RESULT, "content": [{"type": "image"}]}], [{**RESULT, "tool_use_id": "other"}],
                              [RESULT, RESULT], [text, RESULT]))
    async with launched(fake_home) as (_, descriptor):
        for item in bad:
            status, _, data = await exchange(descriptor, wire(descriptor, item))
            assert (status, data["error"]["type"]) == (400, "invalid_request_error")
        status, _, data = await exchange(descriptor, wire(descriptor, {**BASIC, "stream": "yes"}))
        assert (status, data["error"]["message"]) == (400, "Invalid Messages request.")


def sse(content, reason, *, usage=USAGE, sequence=None, truncated=False):
    events = [{"type": "message_start", "message": {"type": "message", "role": "assistant", "content": [],
               "usage": {key: value for key, value in usage.items() if key != "output_tokens"}}}]
    for index, block in enumerate(content):
        is_text = block["type"] == "text"
        start = {"type": "text", "text": ""} if is_text else block
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        if is_text and block["text"]:
            events.append({"type": "content_block_delta", "index": index,
                           "delta": {"type": "text_delta", "text": block["text"]}})
        if not (truncated and index == len(content) - 1):
            events.append({"type": "content_block_stop", "index": index})
    events.extend([{"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": sequence},
                    "usage": {key: value for key, value in usage.items() if key == "output_tokens"}},
                   {"type": "message_stop"}])
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "tool", "disconnect", "early-error", "late-error"])
async def test_native_messages_stream(fake_home, monkeypatch, outcome):
    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("fake", "fake", 4_000_000_000))
    release = asyncio.Event()
    waiting = asyncio.Event()
    cancelled = asyncio.Event()
    closed = asyncio.Event()
    attempts = []
    raw = sse([{"type": "text", "text": "hello"}], "end_turn", usage={**USAGE, "unknown": {"canary": 7}})
    if outcome == "tool":
        raw = sse([{"type": "text", "text": "hello"}, {**TOOL, "input": {}}], "tool_use")
        stop = 'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 1}'
        raw = raw.replace(stop, 'event: content_block_delta\ndata: ' + json.dumps({
            "type": "content_block_delta", "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(TOOL["input"])},
        }) + "\n\n" + stop)
    frames = raw.encode().split(b"\n\n")
    error = b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"private-canary"}}\n\n'

    class Upstream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if outcome == "early-error":
                yield error
                return
            yield b"\n\n".join(frames[:3]) + b"\n\n"
            waiting.set()
            try:
                await asyncio.wait_for(release.wait(), 30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            yield error if outcome == "late-error" else b"\n\n".join(frames[3:]) + b"\n"

        async def aclose(self):
            closed.set()

    def upstream(req):
        attempts.append(req.url.path)
        assert json.loads(req.content)["stream"] is True
        return httpx.Response(200, stream=Upstream())

    async def event(reader):
        name, data, empty, tail = (await reader.readuntil(b"\n\n")).split(b"\n")
        payload = json.loads(data.removeprefix(b"data: "))
        assert (name, empty, tail) == (b"event: " + payload["type"].encode(), b"", b"")
        return payload

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            class Backend(AnthropicBackend):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs, client=client, base_url="http://127.0.0.1/fake-messages")

            monkeypatch.setattr(provider_factory, "AnthropicBackend", Backend)
            owner = runtime.ProxyRuntime(fake_home)
            async with owner as path:
                descriptor = json.loads(path.read_text())
                async with connection(descriptor, timeout=20) as (reader, writer):
                    body = {**BASIC, "stream": True}
                    if outcome == "tool":
                        body["tools"] = [{"name": TOOL["name"], "input_schema": {"type": "object"}}]
                    writer.write(wire(descriptor, body))
                    if outcome == "early-error":
                        status, headers, data = await reply(reader)
                        assert (status, headers["content-type"]) == (502, "application/json")
                        assert data.pop("request_id").startswith("req_")
                        assert data == {"type": "error", "error": {
                            "type": "api_error", "message": "Provider completion failed.",
                        }}
                    else:
                        headers = await reader.readuntil(b"\r\n\r\n")
                        assert headers.startswith(b"HTTP/1.1 200 OK\r\n"), "valid stream:true must return HTTP 200"
                        assert b"\r\ncontent-type: text/event-stream\r\n" in headers.lower()
                        start = await event(reader)
                        assert start["message"]["id"].startswith("msg_")
                        assert {**start, "message": {**start["message"], "id": "synthetic"}} == {
                            "type": "message_start", "message": {
                                "id": "synthetic", "type": "message", "role": "assistant", "model": MODEL,
                                "content": [], "stop_reason": None, "stop_sequence": None,
                                "usage": {**USAGE, "output_tokens": 0},
                            },
                        }
                        assert await event(reader) == {"type": "content_block_start", "index": 0,
                                                       "content_block": {"type": "text", "text": ""}}
                        assert await event(reader) == {"type": "content_block_delta", "index": 0,
                                                       "delta": {"type": "text_delta", "text": "hello"}}
                        await await_or_fail(waiting.wait(), what="upstream phase gate")
                        if outcome == "disconnect":
                            (handler,) = owner._connections
                            writer.close()
                            await await_or_fail(cancelled.wait(), what="upstream producer cancellation")
                        else:
                            release.set()
                            if outcome == "late-error":
                                assert await event(reader) == {"type": "error", "error": {
                                    "type": "api_error", "message": "Provider completion failed.",
                                }}
                            else:
                                assert await event(reader) == {"type": "content_block_stop", "index": 0}
                                if outcome == "tool":
                                    assert await event(reader) == {"type": "content_block_start", "index": 1,
                                        "content_block": {**TOOL, "input": {}}}
                                    assert await event(reader) == {"type": "content_block_delta", "index": 1,
                                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(TOOL["input"])}}
                                    assert await event(reader) == {"type": "content_block_stop", "index": 1}
                                assert await event(reader) == {"type": "message_delta", "usage": USAGE, "delta": {
                                    "stop_reason": "tool_use" if outcome == "tool" else "end_turn", "stop_sequence": None,
                                }}
                                assert await event(reader) == {"type": "message_stop"}
                            assert await reader.read() == b""
                await await_or_fail(closed.wait(), what="upstream response close")
                if outcome == "disconnect":
                    await await_or_fail(handler, what="disconnected client handler")
                    assert not owner._admitted and not owner._connections
            assert not path.exists() and not owner._admitted and not owner._connections
            assert attempts == ["/fake-messages"]
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True], ids=["minimal", "system-tools-compat"])
async def test_claude_outbound_request_parity(fake_home, monkeypatch, with_tools):
    credential = named_account_credentials(fake_home, "anthropic", "one")
    credential.save(OAuthTokens("synthetic-access", "synthetic-refresh", 4_000_000_000))
    monkeypatch.delenv("ZETA_ALLOW_API_KEY", raising=False)
    monkeypatch.delenv("ZETA_ANTHROPIC_OAUTH_COMPAT", raising=False)
    body = {**BASIC, "stream": False}
    messages = [Message(MessageRole.USER, [TextContent(BASIC["messages"][0]["content"])])]
    tools = []
    model = "claude-sonnet-4-6"
    if with_tools:
        (fake_home / "settings.toml").write_text("[anthropic]\noauth_compat = true\n")
        model = "claude-haiku-4-5"
        tools = [{"name": "tool", "input_schema": {"type": "object"}}]
        body.update(model=f"claude:one/{model}", max_tokens=64, system="Synthetic instruction", tools=tools)
        messages.insert(0, Message(MessageRole.SYSTEM, [TextContent(body["system"])]))
    captures = []
    output = [{"type": "text", "text": "Synthetic reply"}]

    def upstream(req):
        # This transport cannot contact the URL. Keep the real endpoint in the capture.
        assert req.headers.get("authorization") == "Bearer synthetic-access"
        headers = dict(req.headers)
        headers["authorization"] = "Bearer [redacted]"
        captures.append((req.method, str(req.url), headers, json.loads(req.content)))
        return httpx.Response(200, text=sse(output, "end_turn"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False) as client:
        class FakeBackend(AnthropicBackend):
            def __init__(self, **kwargs):
                super().__init__(**kwargs, client=client)

        monkeypatch.setattr(provider_factory, "AnthropicBackend", FakeBackend)
        backend, _ = provider_factory.build_backend(
            "claude", model, home=fake_home, account=credential.account,
            max_output_tokens=body["max_tokens"], thinking_budget=0,
        )
        try:
            events = [event async for event in backend.complete(messages, tools, control=completion_control())]
            assert events[-1].type is StreamEventType.MESSAGE_END
        finally:
            await backend.aclose()
        async with launched(fake_home, factory=None) as (_, descriptor):
            status, _, response = await exchange(descriptor, wire(descriptor, body))
    assert (status, response["model"], response["content"]) == (200, body["model"], output)
    native, proxy = captures
    assert proxy == native, "subscription proxy request differs from native Anthropic request"


@pytest.mark.asyncio
async def test_two_account_real_backend_round_trip_and_no_leak(fake_home, monkeypatch, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    one = named_account_credentials(fake_home, "anthropic", "one")
    two = named_account_credentials(fake_home, "anthropic", "two")
    one.save(OAuthTokens("expired-canary", "refresh-canary", 1))
    two.save(OAuthTokens("second-canary", "other-refresh-canary", 4_000_000_000))
    monkeypatch.setenv("ZETA_ALLOW_API_KEY", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-canary")
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "1")
    monkeypatch.setattr(AnthropicCredentialDriver, "bootstrap", forbidden)
    calls = []
    blocks = [{"type": "text", "text": ""}, TOOL, {"type": "text", "text": "output-canary"}]
    stop = "tool_use"
    final = {}
    clients = []

    async def upstream(req):
        assert req.url.host == "127.0.0.1"
        data = json.loads(req.content)
        if req.url.path == "/fake-token":
            assert data["refresh_token"] == "refresh-canary"
            return httpx.Response(200, json={"access_token": "upstream-canary", "refresh_token": "rotated-canary", "expires_in": 3600})
        assert "x-api-key" not in req.headers and "x-local-only" not in req.headers
        calls.append((req.headers["authorization"], data))
        if stop in ("error", "unavailable"):
            return httpx.Response(429 if stop == "error" else 503, headers={"Set-Cookie": "upstream-cookie-canary", "Retry-After": "3600"}, json={"error": {"message": "error-body-canary"}})
        return httpx.Response(200, text=sse(blocks, stop, **final), headers={"request-id": "upstream-header-canary"})

    class FakeUpstreamBackend(AnthropicBackend):
        def __init__(self, **kwargs):
            client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
            clients.append(client)
            super().__init__(**kwargs, client=client, base_url="http://127.0.0.1/fake-messages")
            self.token_store._driver.token_url = "http://127.0.0.1/fake-token"

    monkeypatch.setattr(provider_factory, "AnthropicBackend", FakeUpstreamBackend)
    system = [{"type": "text", "text": ""}, {"type": "text", "text": "system-canary"}]
    tool = {"name": "tool", "input_schema": {"type": "object", "description": "schema-canary"}}
    try:
        async with launched(fake_home, factory=provider_factory.build_backend) as (_, descriptor):
            for index, stop in enumerate(("tool_use", "end_turn", "max_tokens", "pause_turn", "refusal", "error")):
                model = MODEL if index == 0 else MODEL.replace(":one/", ":two/")
                item = {**BASIC, "model": model, "max_tokens": 1 if index == 0 else 128000,
                        "system": system, "tools": [tool]}
                if index:
                    item["messages"] = [*BASIC["messages"], {"role": "assistant", "content": blocks},
                                        {"role": "user", "content": [RESULT]}]
                status, _, data = await exchange(descriptor, wire(descriptor, item, extra=[b"x-local-only: local-header-canary"]))
                assert status == (429 if stop == "error" else 200), data
                auth, payload = calls[-1]
                assert auth == ("Bearer upstream-canary" if index == 0 else "Bearer second-canary")
                expected_messages = [{"role": "user", "content": [{"type": "text", "text": "prompt-canary"}]}]
                if index:
                    expected_messages.extend(item["messages"][1:])
                # The parity test covers provider-added prefixes and cache markers. Check that
                # stripping them still leaves the caller's exact text and tool-result blocks.
                for block in payload["system"] + payload["tools"]:
                    block.pop("cache_control", None)
                for message in payload["messages"]:
                    for block in message["content"]:
                        block.pop("cache_control", None)
                assert payload["system"][-len(system):] == system
                assert {**payload, "system": system} == {
                    "model": "claude-sonnet-4-6", "max_tokens": item["max_tokens"],
                    "system": system, "tools": [tool], "stream": True, "messages": expected_messages,
                }
                if stop == "error":
                    assert status == 429 and data["error"] == {"type": "rate_limit_error", "message": "Provider request limit reached."}
                    continue
                assert status == 200 and data.pop("id").startswith("msg_")
                assert data == {"type": "message", "role": "assistant", "model": model, "content": blocks,
                                "stop_reason": stop, "stop_sequence": None, "usage": USAGE}
            for model, limit, expected in [("claude-sonnet-4-6", 1, 400), (MODEL.replace(":one/", ":ONE/"), 1, 400),
                                           (MODEL.replace(":one/", ":missing/"), 1, 404), (MODEL + "-unknown", 1, 404),
                                           (MODEL, 128001, 400)]:
                assert (await exchange(descriptor, wire(descriptor, {**BASIC, "model": model, "max_tokens": limit})))[0] == expected
            assert len(calls) == len(clients) == 6
            assert one.read().access_token == "upstream-canary"
            stop = "unavailable"
            assert (await exchange(descriptor, wire(descriptor)))[0] == 502
            stop = "end_turn"
            final = {"usage": {**USAGE, "cache_creation": {"ephemeral_5m_input_tokens": 3}}}
            status, _, data = await exchange(descriptor, wire(descriptor))
            assert status == 200
            assert data["usage"] == USAGE
            for bad_final in [
                {"usage": {"input_tokens": 0}}, {"usage": {**USAGE, "output_tokens": True}},
                {"usage": {**USAGE, "output_tokens": -1}},
                {"sequence": "stop-sequence-canary"}, {"truncated": True},
            ]:
                final = bad_final
                status, headers, data = await exchange(descriptor, wire(descriptor))
                assert (status, headers.get("request-id"), headers.get("set-cookie"), data["error"]) == (
                    502, None, None, {"type": "api_error", "message": "Provider completion failed."},
                )
            final = {}
            stop = "end_turn"
            async with connection(descriptor) as (reader, writer):
                for blocks in ([{"type": "text", "text": "output-canary"}], []):
                    writer.write(wire(descriptor))
                    status, _, data = await reply(reader)
                    assert (status, data["content"]) == (200, blocks)
            blocks = [{"type": "text", "text": "\ud800"}]
            assert (await exchange(descriptor, wire(descriptor)))[0] == 502
            blocks = []
            for stop in (None, "future", "stop_sequence"):
                assert (await exchange(descriptor, wire(descriptor)))[0] == 502
            stop = "end_turn"
            blocks = [{"type": "redacted_thinking", "data": "thinking-canary"}]
            assert (await exchange(descriptor, wire(descriptor)))[0] == 502
        captured = capsys.readouterr()
        logs = caplog.text + captured.out + captured.err
        assert descriptor["bearer"] not in logs
        assert "-canary" not in logs
        assert not (fake_home / "logs" / "stream-diagnostics.jsonl").exists()
    finally:
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["disconnect", "deadline", "shutdown"])
async def test_inflight_completion_has_one_owner(fake_home, monkeypatch, trigger):
    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("fake", "fake", 4_000_000_000))
    monkeypatch.setattr(runtime, "ACTIVE", 1)
    monkeypatch.setattr(runtime, "DRAIN_SECONDS", 0.02)
    monkeypatch.setattr(runtime, "SETTLE_SECONDS", 0.3)
    monkeypatch.setattr(runtime, "SHUTDOWN_SECONDS", 1)
    started = asyncio.Event()
    closed = asyncio.Event()
    calls = []
    homes_close = runtime.AccountHomes.close

    async def close_homes(self):
        calls.append("homes close")
        await homes_close(self)

    monkeypatch.setattr(runtime.AccountHomes, "close", close_homes)

    class Run:
        def __aiter__(self):
            return self

        async def __anext__(self):
            started.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 10)
            except asyncio.CancelledError:
                calls.append("cancelled")
                raise

        async def aclose(self):
            calls.append("run close")

    class Backend:
        provider = "claude"
        model = "claude-sonnet-4-6"
        connection_setup_count = 0
        retire = forbidden

        def complete(self, *_args, **_kwargs):
            return Run()

        async def aclose(self, **_kwargs):
            calls.append("backend close")
            closed.set()

    owner = runtime.ProxyRuntime(fake_home, factory=lambda *_args, **_kwargs: (Backend(), Backend.model))
    if trigger == "deadline":
        expire_after = control_completion_deadline(monkeypatch, runtime.COMPLETION_SECONDS)
    async with owner as path:
        descriptor = json.loads(path.read_text())
        async with connection(descriptor) as (reader, writer):
            writer.write(wire(descriptor))
            if trigger == "deadline":
                await expire_after(started)
            else:
                await asyncio.wait_for(started.wait(), 10)
            if trigger == "shutdown":
                busy = wire(descriptor, b"", changes=[(b"Content-Length", b"200")])
                status, headers, _ = await exchange(descriptor, busy)
                assert (status, headers["retry-after"]) == (429, "1")
                native_busy = wire(
                    descriptor, b"", start=b"POST /v1beta/models/google%3Aone%2Fmodel:generateContent HTTP/1.1",
                    changes=[(b"Content-Length", b"200"), (b"Authorization", None), (b"anthropic-version", None),
                             (b"x-goog-api-key", descriptor["bearer"].encode())],
                )
                code, native_headers, payload = await exchange(descriptor, native_busy)
                assert (code, native_headers["retry-after"], payload) == (429, "1", {"error": {
                    "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Local request limit reached.",
                }})
                # test-contract: latency shutdown must settle within the scaled outer deadline
                await asyncio.wait_for(owner.__aexit__(None, None, None), 1)
                assert await reader.read() == b""
            elif trigger == "disconnect":
                writer.close()
            else:
                assert (await reply(reader))[0] == 502
            await asyncio.wait_for(closed.wait(), 10)
    assert not path.exists()
    assert calls == ["cancelled", "run close", "backend close", "homes close"]


@pytest.mark.asyncio
async def test_stop_rejects_refresh_prepared_by_an_admitted_request(fake_home, monkeypatch):
    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("old", "expired", 1))
    reading = asyncio.Event()
    release = threading.Event()
    listener_closed = asyncio.Event()
    attempts = []
    loop = asyncio.get_running_loop()
    read_tokens = account_store._read_optional_bytes
    close_listener = asyncio.Server.close

    def gated_read(fd, name):
        if name == "oauth.json":
            loop.call_soon_threadsafe(reading.set)
            assert release.wait(timeout=5), "test did not release credential preparation"
        return read_tokens(fd, name)

    def observe_listener_close(self):
        close_listener(self)
        listener_closed.set()

    def upstream(request):
        attempts.append(request.url.path)
        return httpx.Response(503)

    class FakeBackend(AnthropicBackend):
        def __init__(self, **kwargs):
            client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
            super().__init__(**kwargs, client=client, base_url="http://127.0.0.1/fake-completion")
            self.token_store._driver.token_url = "http://127.0.0.1/fake-refresh"

    # test-contract: seam pause credential preparation before refresh admission.
    monkeypatch.setattr(account_store, "_read_optional_bytes", gated_read)
    monkeypatch.setattr(asyncio.Server, "close", observe_listener_close)
    # test-contract: seam route all provider requests to the fake transport.
    monkeypatch.setattr(provider_factory, "AnthropicBackend", FakeBackend)
    owner = runtime.ProxyRuntime(fake_home)
    async with owner as path:
        descriptor = json.loads(path.read_text())
        async with connection(descriptor) as (_, writer):
            writer.write(wire(descriptor))
            stopping = None
            try:
                await await_or_fail(reading.wait(), what="request holds the credential guard before refresh")
                stopping = asyncio.create_task(owner.__aexit__(None, None, None))
                await await_or_fail(listener_closed.wait(), what="proxy stops accepting requests")
            finally:
                release.set()
                if stopping is not None:
                    await await_or_fail(stopping, what="proxy settles the prepared request")
    assert attempts == [], "stop must close refresh admission before a prepared request can refresh"


@pytest.mark.asyncio
@pytest.mark.parametrize(("upstream_status", "content", "proxy_status", "error_type"), [
    (500, b'{"type":"error","error":{"type":"api_error","message":"message-canary"}}', 502, "api_error"),
    (403, b'{"type":"error","error":{"type":"permission_error","message":"message-canary"}}', 401, "permission_error"),
    (429, b'{"type":"error","error":{"type":"rate_limit_error","message":"message-canary"}}', 429, "rate_limit_error"),
    (500, b'{"type":"error","error":{"type":"personal-canary","message":"message-canary"}}', 502, None),
    (500, b'{"type":"error","error":{"type":"api_error","message":[]}}', 502, None),
    (500, b'{"error":{"type":"api_error","message":"message-canary"}}', 502, None),
    (500, b'<html>body-canary</html>', 502, None),
    (500, b'\xffbody-canary', 502, None),
    (500, b'[' * 1200 + b']' * 1200, 500, None),
    (200, b'data: {"type":"error","error":{"type":"invalid_request_error","status_code":400,"message":"message-canary"}}\n\n',
     502, "invalid_request_error"),
    (200, b'data: {"bad":' + b'[' * 1200 + b']' * 1200 + b'}\n\n', 502, None),
    (200, b'not an SSE event', 502, None),
    (200, b'', 502, None),
    # A provider error event without a known type stays upstream.
    (200, b'data: {"type":"error","error":{"message":"message-canary"}}\n\n', 502, None),
], ids=["http-500", "auth", "hold", "unknown-type", "wrong-message-type", "missing-envelope-type", "html",
        "invalid-encoding-502", "nested-http-500", "sse-error", "nested-sse", "invalid-sse", "empty-200",
        "untyped-sse-error"])
async def test_claude_failure_diagnostics(fake_home, monkeypatch, capsys,
                                         upstream_status, content, proxy_status, error_type):
    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("access-canary", "refresh-canary", 4_000_000_000))
    attempts = []

    def upstream(request):
        assert str(request.url) == "http://127.0.0.1/fake-messages"
        attempts.append(request.url.path)
        return httpx.Response(upstream_status, content=content, headers={
            "Set-Cookie": "cookie-canary", "Retry-After": "3600",
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        class FakeBackend(AnthropicBackend):
            def __init__(self, **kwargs):
                super().__init__(**kwargs, client=client, base_url="http://127.0.0.1/fake-messages")

        monkeypatch.setattr(provider_factory, "AnthropicBackend", FakeBackend)
        async with launched(fake_home, factory=provider_factory.build_backend) as (_, descriptor):
            status, headers, data = await exchange(descriptor, wire(descriptor))
            # Reuse the listener to prove a later local failure cannot pick up response metadata.
            assert (await exchange(descriptor, wire(descriptor, b"{}")))[0] == 400

    assert attempts == ["/fake-messages"]
    assert status == proxy_status
    assert "set-cookie" not in headers
    stderr = capsys.readouterr().err
    assert "canary" not in stderr + json.dumps(data)
    expected = {"stage": "upstream", "upstream_status": upstream_status}
    if error_type is not None:
        expected["anthropic_error_type"] = error_type
    elif upstream_status == 200 and b"message-canary" not in content:  # a 200 stream the local decoder refused
        expected = {"stage": "local", "reason": "stream_parse", "upstream_status": 200}
    assert failures(stderr) == [expected, {"stage": "local", "reason": "request"}]


def failures(stderr):
    prefix = "subscription proxy failure: "
    return [json.loads(line.removeprefix(prefix)) for line in stderr.splitlines() if line.startswith(prefix)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("block", "stream", "reason"), [
    ({"type": "server_tool_use", "id": "srvtoolu_canary", "name": "web_search", "input": {"query": "query-canary"}},
     False, "stream_parse"),
    ({"type": "redacted_thinking", "data": "opaque-canary"}, False, "projection"),
    ({"type": "redacted_thinking", "data": "opaque-canary"}, True, "projection"),
], ids=["server-tool-block", "redacted-thinking", "redacted-thinking-stream"])
async def test_claude_http_200_local_failure_stage(fake_home, monkeypatch, capsys, block, stream, reason):
    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("access-canary", "refresh-canary", 4_000_000_000))
    raw = sse([{"type": "text", "text": "output-canary"}, block], "end_turn").encode()

    def upstream(_request):
        return httpx.Response(200, content=raw, headers={"Content-Type": "text/event-stream", "Set-Cookie": "cookie-canary"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        class FakeBackend(AnthropicBackend):
            def __init__(self, **kwargs):
                super().__init__(**kwargs, client=client, base_url="http://127.0.0.1/fake-messages")

        monkeypatch.setattr(provider_factory, "AnthropicBackend", FakeBackend)
        async with (
            launched(fake_home, factory=provider_factory.build_backend) as (_, descriptor),
            connection(descriptor) as (reader, writer),
        ):
            writer.write(wire(descriptor, {**BASIC, "stream": stream}))
            if stream:
                answer = await reader.read()
                # The text block streams before the refused block; the caller then gets an error frame.
                assert answer.startswith(b"HTTP/1.1 200 OK\r\n")
                assert answer.endswith(b'"Provider completion failed."}}\n\n')
            else:
                status, _, data = await reply(reader)
                assert (status, data["error"]["type"]) == (502, "api_error")
    stderr = capsys.readouterr().err
    assert "canary" not in stderr
    assert "Anthropic" not in stderr, "exception text must stay out of the record"
    expected = {"stage": "local", "reason": reason}
    if not stream:  # stream deltas carry no response facts; only the terminal message does
        expected["upstream_status"] = 200
    assert failures(stderr) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", ["missing", "repeated", "empty-stream"])
async def test_claude_terminal_failure_stage(fake_home, capsys, fail):
    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("access-canary", "refresh-canary", 4_000_000_000))
    from zeta.core.http_privacy import UpstreamResponse
    from zeta.protocol.types import StreamEvent

    end = StreamEvent(StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, [TextContent("output-canary")]),
                      data={"stop_reason": "end_turn", "usage": USAGE}, upstream_response=UpstreamResponse(200))

    class Backend:
        provider = "claude"
        model = "claude-sonnet-4-6"
        connection_setup_count = 0
        retire = forbidden

        async def aclose(self, **kwargs):
            pass

        def complete(self, *args, **kwargs):
            return self.events()

        async def events(self):
            if fail != "missing":
                yield end
            if fail == "repeated":
                yield end

    async with launched(fake_home, factory=lambda *args, **kwargs: (Backend(), None)) as (_, descriptor):
        status, _, data = await exchange(descriptor, wire(descriptor, {**BASIC, "stream": fail == "empty-stream"}))
    assert (status, data["error"]["type"]) == (502, "api_error")
    stderr = capsys.readouterr().err
    assert "canary" not in stderr + json.dumps(data)
    expected = {"stage": "local", "reason": "terminal"}
    if fail != "missing":
        expected["upstream_status"] = 200
    assert failures(stderr) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", ["build", "not-owned", "run", "error-event"])
async def test_claude_local_500_diagnostics(fake_home, capsys, fail):
    from zeta.protocol.types import ErrorInfo, StreamEvent, StreamEventType

    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("access-canary", "refresh-canary", 4_000_000_000))

    class Backend:
        provider = "claude"
        model = "claude-sonnet-4-6"
        connection_setup_count = 0
        retire = forbidden

        async def aclose(self, **kwargs):
            pass

        def complete(self, *args, **kwargs):
            return self.events()

        async def events(self):
            if fail == "run":
                raise RuntimeError("local-exception-canary")
            yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo("unexpected", "local-exception-canary"))

    def factory(*args, **kwargs):
        if fail == "build":
            raise RuntimeError("local-exception-canary")
        return (object() if fail == "not-owned" else Backend()), None

    async with launched(fake_home, factory=factory) as (_, descriptor):
        status, _, data = await exchange(descriptor, wire(descriptor))
    assert status == 500
    assert data["error"] == {"type": "api_error", "message": "Local proxy failed."}
    stderr = capsys.readouterr().err
    assert "canary" not in stderr
    reason = "backend" if fail in ("build", "not-owned") else "internal"
    assert f'subscription proxy failure: {{"stage":"local","reason":"{reason}"}}\n' in stderr


@pytest.mark.asyncio
async def test_claude_shared_refresh_failure_diagnostics(fake_home, monkeypatch, capsys):
    from zeta.accounts.home import _RefreshTasks

    named_account_credentials(fake_home, "anthropic", "one").save(OAuthTokens("expired-canary", "refresh-canary", 1))
    waiting = asyncio.Event()
    observed = []
    calls = []
    observe = _RefreshTasks.observe

    async def observe_waiter(task, *, join):
        observed.append(task)
        if len(observed) == 2:
            waiting.set()
        return await observe(task, join=join)

    async def upstream(request):
        assert str(request.url) == "http://127.0.0.1/fake-refresh"
        calls.append(request.url.path)
        await await_or_fail(waiting.wait(), what="both requests await the same refresh")
        return httpx.Response(400, json={"type": "error", "error": {
            "type": "authentication_error", "code": "invalid_grant", "message": "body-canary",
        }})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        class FakeBackend(AnthropicBackend):
            def __init__(self, **kwargs):
                super().__init__(**kwargs, client=client, base_url="http://127.0.0.1/fake-messages")
                self.token_store._driver.token_url = "http://127.0.0.1/fake-refresh"

        # test-contract: seam ensure the fake refresh fails only after both real proxy requests join it.
        monkeypatch.setattr(_RefreshTasks, "observe", staticmethod(observe_waiter))
        monkeypatch.setattr(provider_factory, "AnthropicBackend", FakeBackend)
        async with (
            launched(fake_home, factory=provider_factory.build_backend) as (_, descriptor),
            asyncio.TaskGroup() as group,
        ):
            replies = [group.create_task(exchange(descriptor, wire(descriptor))) for _ in range(2)]
    assert len(observed) == 2 and observed[0] is observed[1]
    assert calls == ["/fake-refresh"]
    assert [reply.result()[0] for reply in replies] == [401, 401]
    stderr = capsys.readouterr().err
    assert "canary" not in stderr
    assert stderr.count('subscription proxy failure: {"stage":"upstream","upstream_status":400,'
                        '"anthropic_error_type":"authentication_error"}\n') == 2
