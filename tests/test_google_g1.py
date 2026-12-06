"""External proof of the closed synthetic Chat/Google generation path."""

import asyncio
import json
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest

from tests.support.completion import control_completion_deadline
from tests.support.owned import await_or_fail
from tests.test_google_wire import (
    _ACCESS,
    _ACCOUNT,
    _CONFIG,
    _DOWN,
    _DYNAMIC,
    _NEON,
    _PROJECT,
    _REFRESH,
    _ROTATED,
    FakeServer,
)
from tests.test_subscription_proxy import (
    connection,
    exchange,
    failures,
    forbidden,
    reply,
    wire,
)
from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.oauth import GoogleAccountState, OAuthTokens
from zeta.providers.factory import build_backend
from zeta.providers.google import GoogleCredentialDriver
from zeta.providers.google_unavailable import GoogleIntegrationUnavailable
from zeta.providers.google_wire import GoogleWire
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, advance
from zeta.subscription_proxy import request, routing, runtime

_ROUTE = f"google:{_ACCOUNT.name}/{_NEON}"
_BASIC = {"model": _ROUTE, "messages": [{"role": "user", "content": "prompt-canary"}]}
_STATE = GoogleAccountState(_PROJECT, "fake-tier", _DYNAMIC, "a" * 64)
_USAGE = {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5}
_BAD = {"error": {"message": "Invalid Chat request.", "type": "invalid_request_error", "param": None, "code": None}}
_DONE = b"event: done\r\ndata: [DONE]\r\n\r\n"


def chat_wire(descriptor, body=_BASIC, *, changes=(), extra=()):
    return wire(descriptor, body, start=b"POST /v1/chat/completions HTTP/1.1",
                changes=((b"anthropic-version", None), *changes), extra=extra)


def native(parts=None, finish="STOP"):
    candidate = {"index": 0, "finishReason": finish}
    if parts is not None:
        candidate["content"] = {"role": "model", "parts": parts}
    return {"candidates": [candidate], "usageMetadata": _USAGE}


def record(body):
    return b"event: message\r\ndata: " + json.dumps(body).encode() + b"\r\n\r\n"


def delta(*parts):
    return record({"candidates": [{"index": 0, "content": {"role": "model", "parts": list(parts)}}]})


class GenerationTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.control = FakeServer()
        self.replies = deque()
        self.requests = []

    async def handle_async_request(self, request):
        if "generateContent" not in request.url.path and "streamGenerateContent" not in request.url.path:
            return await self.control.transport.handle_async_request(request)
        self.requests.append(request)
        reply = self.replies.popleft()
        return await reply(request) if callable(reply) else reply

    def ready(self):
        self.control.downscope()
        self.control.catalog()

    def success(self, parts=None, finish="STOP"):
        self.replies.append(httpx.Response(200, json=native(parts or [{"text": "output-canary"}], finish)))

    def stream(self, content):
        payload = {"content": content} if isinstance(content, bytes) else {"stream": content}
        self.replies.append(httpx.Response(200, headers={"Content-Type": "text/event-stream"}, **payload))


@pytest.fixture
async def fake(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    await asyncio.to_thread(
        advance, tmp_path, expected_epoch=0, target_epoch=FEATURE_EPOCHS[StorageFeature.GOOGLE_ACCOUNT]
    )
    transport = GenerationTransport()
    driver = GoogleCredentialDriver(GoogleWire(_CONFIG, transport))
    credentials = AccountCredentials(AccountStore(tmp_path), _ACCOUNT, driver)
    tokens = OAuthTokens(_ACCESS, _REFRESH, time.time() + 3600, provider_state=_STATE)
    await asyncio.to_thread(credentials.save, tokens)
    return tmp_path, transport, driver, credentials


@asynccontextmanager
async def launched(fake, **options):
    home, _, driver, _ = fake
    async with runtime.ProxyRuntime(home, _google_driver=driver, **options) as path:
        yield json.loads(path.read_text())


@pytest.mark.asyncio
async def test_system_only_exact_error_before_route_or_provider(fake, monkeypatch):
    monkeypatch.setattr(routing, "route", forbidden)
    async with launched(fake, factory=forbidden) as desc:
        status, headers, body = await exchange(desc, chat_wire(desc, {
            "model": _ROUTE, "messages": [{"role": "system", "content": "x"}],
        }))
    assert (status, headers["content-type"], body) == (400, "application/json", _BAD)


@pytest.mark.asyncio
async def test_auth_is_protocol_local_with_one_throttle(fake):
    _, transport, _, _ = fake
    transport.ready()
    transport.success()
    async with launched(fake) as desc:
        bearer = desc["bearer"].encode()
        no_bearer = ((b"Authorization", None), (b"x-api-key", bearer))
        for changes in (no_bearer, ((b"x-api-key", bearer),)):
            assert (await exchange(desc, chat_wire(desc, changes=changes)))[0] == 401
        assert (await exchange(desc, chat_wire(desc)))[0] == 200
        assert (await exchange(desc, wire(desc, {"bad": True}, changes=no_bearer)))[0] == 400
        for _ in range(request.AUTH_ATTEMPTS - 2):
            assert (await exchange(desc, chat_wire(desc, changes=no_bearer)))[0] == 401
        assert (await exchange(desc, wire(desc, changes=no_bearer)))[0] == 429
    assert len(transport.requests) == 1


def call(identifier, args='{"nested": [true, 1.25]}'):
    return {"id": identifier, "type": "function", "function": {"name": "func_" + identifier, "arguments": args}}


def calls(*items):
    return {"role": "assistant", "content": None, "tool_calls": list(items)}


def result(identifier):
    return {"role": "tool", "tool_call_id": identifier, "content": "result-" + identifier}


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    b'{"model":"x","model":"y"}', b'\xff', b'{} {}',
    {**_BASIC, "stream": 1}, {**_BASIC, "stream_options": {}}, {**_BASIC, "model": ""}, {**_BASIC, "model": "é" * 257},
    {**_BASIC, "messages": []}, {**_BASIC, "messages": [{"role": "user", "content": []}]},
    {**_BASIC, "messages": [{"role": "user", "content": "x", "name": "x"}]},
    {**_BASIC, "messages": [{"role": "developer", "content": "x"}]},
    {**_BASIC, "messages": [*_BASIC["messages"], {"role": "system", "content": "x"}]},
    *({**_BASIC, "messages": [calls(call("a", args)), result("a")]} for args in (
        "", "[]", '{"a":1,"a":2}', '{"x":1e999}', '{"x":NaN}', '{"x":"\\ud800"}', '{"x":1}{}',
        '{"x":' + "[" * 64 + "0" + "]" * 64 + "}",
    )),
    {**_BASIC, "messages": [calls(call("a")), result("b")]},
    {**_BASIC, "messages": [calls(call("a"), call("b")), result("a"), result("a")]},
    {**_BASIC, "messages": [calls(call("a"))]},
    {**_BASIC, "messages": [calls(call("")), result("")]},
    {**_BASIC, "messages": [calls(*[call("a")] * 257)]},
    {**_BASIC, "messages": _BASIC["messages"] * 1025},
    {**_BASIC, "messages": [{"role": "user", "content": "x" * (request.STRING + 1)}]},
    {**_BASIC, "tools": [None] * 257},
    {**_BASIC, "tools": [{"type": "function", "function": {"name": "f", "parameters": {}, "strict": True}}]},
    {**_BASIC, "tools": [{"type": "function", "function": {"name": "f", "parameters": []}}]},
    {**_BASIC, "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}] * 2},
], ids=lambda _: None)
async def test_invalid_chat_stops_before_dispatch(fake, monkeypatch, body):
    monkeypatch.setattr(routing, "route", forbidden)
    async with launched(fake, factory=forbidden) as desc:
        status, _, payload = await exchange(desc, chat_wire(desc, body))
    assert (status, payload) == (400, _BAD)


@pytest.mark.asyncio
async def test_exact_request_tool_order_and_chat_reply(fake, caplog, capsys):
    _, transport, _, _ = fake
    transport.ready()
    transport.success([{"functionCall": {"id": "up-id", "name": "func_a", "args": {"z": 2, "a": 1}}}], "FUNCTION_CALL")
    body = {"model": _ROUTE, "messages": [
        {"role": "system", "content": "system-canary"}, *_BASIC["messages"],
        calls(call("a"), call("b")), result("b"), result("a"),
    ], "tools": [{"type": "function", "function": {"name": "func_a", "parameters": {"anything": {"k": True}}, "description": ""}}]}
    async with launched(fake) as desc:
        status, _, reply = await exchange(desc, chat_wire(desc, body))
    [req] = transport.requests
    assert req.method == "POST"
    assert str(req.url) == _DYNAMIC + "/v1alpha:generateContent"
    assert dict(req.headers) == {
        "host": "fake-origin.googleapis.com", "content-length": str(len(req.content)),
        "accept": "application/json", "accept-encoding": "identity", "user-agent": "zeta-google-g1/1",
        "authorization": f"Bearer {_DOWN}", "x-goog-user-project": _PROJECT, "content-type": "application/json",
    }
    sent = json.loads(req.content)
    assert re.fullmatch(r"sess_[0-9a-f]{32}", sent["sessionId"])
    assert re.fullmatch(r"req_[0-9a-f]{32}", sent["requestId"])
    assert sent == {
        "sessionId": sent["sessionId"], "requestId": sent["requestId"], "project": _PROJECT, "model": _NEON,
        "request": {"generationConfig": {"candidateCount": 1}, "systemInstruction": {"parts": [{"text": "system-canary"}]},
                    "tools": [{"functionDeclarations": [body["tools"][0]["function"]]}], "contents": [
                        {"role": "user", "parts": [{"text": "prompt-canary"}]},
                        {"role": "model", "parts": [{"functionCall": {"id": i, "name": "func_" + i, "args": {"nested": [True, 1.25]}}} for i in "ab"]},
                        {"role": "user", "parts": [{"functionResponse": {"id": i, "name": "func_" + i, "response": {"result": "result-" + i}}} for i in "ab"]},
                    ]},
    }
    assert status == 200 and re.fullmatch(r"chatcmpl_[0-9a-f]{32}", reply["id"])
    assert type(reply["created"]) is int and 0 < reply["created"] <= int(time.time())
    assert reply == {
        "id": reply["id"], "created": reply["created"], "model": _ROUTE, "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": calls({
            "id": "up-id", "type": "function", "function": {"name": "func_a", "arguments": '{"a":1,"z":2}'},
        })}], "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }
    captured = capsys.readouterr()
    for canary in ("prompt-canary", "system-canary", "result-b", "func_a", "up-id", _DOWN, _PROJECT,
                   _DYNAMIC, _ACCESS, _REFRESH, _STATE.account_binding, sent["sessionId"], sent["requestId"], desc["bearer"]):
        assert canary not in captured.err + captured.out + caplog.text
    assert set(desc) == {"base_url", "bearer", "pid", "version"}


@pytest.mark.asyncio
async def test_without_synthetic_driver_has_no_google_effects(fake, monkeypatch):
    home, _, _, _ = fake
    monkeypatch.setattr(routing, "route", forbidden)
    monkeypatch.setattr(AccountCredentials, "credential_snapshot", forbidden)
    with pytest.raises(GoogleIntegrationUnavailable):
        build_backend("google", _NEON)
    async with runtime.ProxyRuntime(home, factory=forbidden) as path:
        desc = json.loads(path.read_text())
        assert (await exchange(desc, chat_wire(desc)))[0] == 502


@pytest.mark.asyncio
@pytest.mark.parametrize("finish, expected", [("STOP", "stop"), ("MAX_TOKENS", "length"), ("SAFETY", "content_filter")])
async def test_nonstream_text_and_finish(fake, finish, expected):
    _, transport, _, _ = fake
    transport.ready()
    transport.success([{"text": "hé\n"}, {"text": ""}, {"text": "tail"}], finish)
    async with launched(fake) as desc:
        status, _, payload = await exchange(desc, chat_wire(desc))
    assert status == 200
    assert payload["choices"] == [{"index": 0, "finish_reason": expected, "message": {"role": "assistant", "content": "hé\ntail"}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("status, media, body", [
    (200, "application/json", b'{"candidates":[],"candidates":[]}'),
    (200, "application/json", {**native([{"text": "x"}]), "error": {}}),
    (200, "application/json", native([{"text": "x"}], "FUNCTION_CALL")),
    (200, "application/json", native([{"text": "x"}], "BLOCKED")),
    (200, "application/json", native([{"text": "x", "functionCall": {}}])),
    (200, "application/json", native([{"text": "x" * (request.STRING + 1)}])),
    (200, "application/json", native([{"text": "x"}] * 257)),
    (200, "application/json", {**native([{"text": "x"}]), "usageMetadata": {**_USAGE, "totalTokenCount": 6}}),
    (200, "application/json", {**native([{"text": "x"}]), "usageMetadata": {**_USAGE, "promptTokenCount": True}}),
    (200, "text/plain", native([{"text": "x"}])),
    (200, "application/json; charset=ascii", native([{"text": "x"}])),
    (302, "application/json", native([{"text": "x"}])),
    (401, "application/json", {"error": {"code": 16, "status": "PERMISSION_DENIED", "message": "body-canary"}}),
    (403, "application/json", {"error": {"code": 7, "status": "PERMISSION_DENIED", "message": "body-canary", "details": []}}),
], ids=lambda _: None)
async def test_nonstream_malformed_is_sanitized_without_retry(fake, caplog, capsys, status, media, body):
    _, transport, _, _ = fake
    transport.ready()
    transport.replies.append(httpx.Response(status, headers={"Content-Type": media, "X-Fake": "header-canary"},
                                            content=body if isinstance(body, bytes) else json.dumps(body)))
    async with launched(fake) as desc:
        code, _, payload = await exchange(desc, chat_wire(desc))
    assert code == 502
    assert payload == {"error": {"message": "Provider completion failed.", "type": "api_error", "param": None, "code": None}}
    assert len(transport.requests) == 1
    assert "body-canary" not in caplog.text + capsys.readouterr().err
    assert "header-canary" not in json.dumps(payload)


async def read_stream(reader):
    headers = await reader.readuntil(b"\r\n\r\n")
    assert headers == b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
    raw = await reader.read()
    chunks = raw.split(b"\n\n")[:-1]
    return [json.loads(chunk[6:]) if chunk != b"data: [DONE]" else "[DONE]" for chunk in chunks]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [False, True])
async def test_exact_stream_chunks_and_commit(fake, tool):
    _, transport, _, _ = fake
    transport.ready()
    if tool:
        frames = (delta({"functionCall": {"id": "up", "name": "f", "args": {"a": 2}}}),)
        expected = [({"tool_calls": [{"index": 0, "id": "up", "type": "function", "function": {"name": "f", "arguments": '{"a":2}'}}]}, None), ({}, "tool_calls")]
    else:
        frames = (delta({"text": "first"}, {"text": ""}), delta({"text": "last"}))
        expected = [({"content": text}, None) for text in ("first", "", "last")] + [({}, "stop")]
    transport.stream(b"".join(frames) + record(native(finish="FUNCTION_CALL" if tool else "STOP")) + _DONE)
    async with launched(fake) as desc, connection(desc) as (reader, writer):
        writer.write(chat_wire(desc, {**_BASIC, "stream": True}))
        *chunks, done = await read_stream(reader)
    assert done == "[DONE]"
    assert re.fullmatch(r"chatcmpl_[0-9a-f]{32}", chunks[0]["id"])
    meta = {"id": chunks[0]["id"], "created": chunks[0]["created"], "model": _ROUTE, "object": "chat.completion.chunk"}
    assert chunks == [{**meta, "choices": [{"index": 0, "delta": data, "finish_reason": finish}]}
                      for data, finish in [({"role": "assistant"}, None), *expected]]
    [sent] = transport.requests
    assert str(sent.url) == _DYNAMIC + "/v1alpha:streamGenerateContent?alt=sse"
    assert sent.headers["accept"] == "text/event-stream"


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    b"", _DONE, record(native()), b"\xef\xbb\xbf" + delta({"text": "x"}),
    delta({"text": "x"}).replace(b"\r\n", b"\n"),
    delta({"text": "x"}).replace(b"data:", b"id: 1\r\ndata:"),
    delta({"text": "x"}).replace(b"data:", b"retry: 1\r\ndata:"),
    delta({"text": "x"}).replace(b"message", b"other"),
    delta({"text": "x"}).replace(b"data: ", b"data:  "),
    delta({"text": "x" * request.STRING}),
    delta({"text": "x"}) * (request.BODY // len(delta({"text": "x"})) + 1),
], ids=["empty", "early-done", "early-terminal", "bom", "lf", "id", "retry", "event", "space", "record-cap", "total-cap"])
async def test_stream_grammar_failure_before_commit(fake, body):
    _, transport, _, _ = fake
    transport.ready()
    transport.stream(body)
    async with launched(fake) as desc:
        status, headers, _ = await exchange(desc, chat_wire(desc, {**_BASIC, "stream": True}))
    assert (status, headers["content-type"], len(transport.requests)) == (502, "application/json", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail, timeout", [
    (b"", 5),
    (_DONE, 5),
    (record(native()), 5),
    (record(native()) + _DONE + b"trailing", 5),
    (record(native()) + record(native()) + _DONE, 5),
    (record(native(finish="FUNCTION_CALL")) + _DONE, 5),
    (delta({"text": "x"}) * 8192, 30),
], ids=["missing-terminal", "early-done", "missing-done", "trailing", "extra-terminal", "bad-finish", "count"])
async def test_stream_grammar_failure_after_commit_closes_without_retry(fake, capsys, tail, timeout):
    _, transport, _, _ = fake
    transport.ready()
    transport.stream(delta({"text": "partial"}) + tail)
    async with launched(fake) as desc, connection(desc, timeout=timeout) as (reader, writer):
        writer.write(chat_wire(desc, {**_BASIC, "stream": True}))
        frames = await read_stream(reader)
    assert frames and all(isinstance(frame, dict) and frame["choices"][0]["finish_reason"] is None for frame in frames)
    assert len(transport.requests) == 1
    assert 'subscription proxy failure: {"stage":"upstream","upstream_status":200}\n' in capsys.readouterr().err


@pytest.mark.asyncio
async def test_401_reacquires_generation_and_preserves_only_session_id(fake):
    _, transport, _, _ = fake
    transport.ready()
    transport.replies.append(httpx.Response(401, json={"error": {"code": 16, "status": "UNAUTHENTICATED", "message": "body-canary"}}))
    transport.control.refresh({"access_token": _ACCESS, "expires_in": 3600, "refresh_token": _ROTATED})
    transport.control.downscope(refresh=_ROTATED)
    transport.control.catalog()
    transport.stream(delta({"text": "new"}) + record(native()) + _DONE)
    async with launched(fake) as desc, connection(desc) as (reader, writer):
        writer.write(chat_wire(desc, {**_BASIC, "stream": True}))
        frames = await read_stream(reader)
    assert frames[-1] == "[DONE]"
    old, new = [json.loads(req.content) for req in transport.requests]
    assert old.pop("requestId") != new.pop("requestId")
    assert old == new
    assert not transport.control.expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["refresh", "replacement", "logout"])
async def test_catalog_candidate_cannot_cross_account_generation(fake, mode):
    home, transport, _, credentials = fake
    started, release = asyncio.Event(), asyncio.Event()
    transport.control.downscope()
    transport.control.catalog(quota_gate=(started, release))
    async with launched(fake) as desc, connection(desc) as (reader, writer):
        writer.write(chat_wire(desc))
        try:
            await await_or_fail(started.wait(), what="hold catalog A before publication")
            if mode == "refresh":
                transport.control.refresh({"access_token": _ACCESS, "expires_in": 3600, "refresh_token": _ROTATED})
                async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
                    await credentials.refresh_existing_token(client)
            else:
                await asyncio.to_thread(credentials.store.logout, _ACCOUNT, sessions_root=home / "sessions")
                if mode == "replacement":
                    state = replace(_STATE, account_binding="b" * 64, api_endpoint="https://replacement.googleapis.com")
                    await asyncio.to_thread(credentials.save, OAuthTokens(_ACCESS, _ROTATED, time.time() + 3600, provider_state=state))
            if mode != "logout":
                transport.control.downscope(refresh=_ROTATED)
                transport.control.catalog(enum="MODEL_WRONG")
        finally:
            release.set()
        status, _, _ = await reply(reader)
    assert status == (401 if mode == "logout" else 404)
    assert not transport.requests
    assert not transport.control.expected


@pytest.mark.asyncio
async def test_exact_route_only_registered_account_and_safe_model(fake):
    _, transport, driver, credentials = fake
    other = AccountId("google", "other")
    await asyncio.to_thread(AccountCredentials(credentials.store, other, driver).save,
                            OAuthTokens(_ACCESS, _ROTATED, time.time() + 3600, provider_state=_STATE))
    transport.control.downscope(refresh=_ROTATED)
    transport.control.catalog(enum="MODEL_WRONG")
    transport.ready()
    transport.success()
    async with launched(fake) as desc:
        for model, expected in [
            (_NEON, 400), ("claude:fake/" + _NEON, 400), ("google:Fake/" + _NEON, 400),
            ("google:fake/extra/" + _NEON, 400), ("google:fake/" + _NEON.upper(), 400), ("google:fake/:" + _NEON, 400),
            ("google:missing/" + _NEON, 404), ("google:other/" + _NEON, 404),
            ("google:fake/unregistered-model", 404), (_ROUTE, 200),
        ]:
            assert (await exchange(desc, chat_wire(desc, {**_BASIC, "model": model})))[0] == expected
    assert len(transport.requests) == 1
    assert not transport.control.expected


@pytest.mark.asyncio
@pytest.mark.parametrize("changes, extra, status", [
    ((), (b"Authorization: Bearer duplicate",), 401),
    (((b"Authorization", b"Basic proxy-token"),), (), 401),
    (((b"Authorization", b"Bearer "),), (), 401),
    ((), (b"anthropic-version: 2023-06-01",), 400),
    ((), (b"User-Agent: not-allowed",), 400),
    ((), (b"Origin: https://fake.invalid",), 400),
    ((), (b"Content-Type: application/json",), 400),
    (((b"Content-Type", b"application/json; charset=utf-8"),), (), 400),
    (((b"Content-Length", str(request.BODY + 1).encode()),), (), 413),
])
async def test_chat_closed_headers_never_route(fake, monkeypatch, changes, extra, status):
    monkeypatch.setattr(routing, "route", forbidden)
    async with launched(fake) as desc:
        assert (await exchange(desc, chat_wire(desc, changes=changes, extra=extra)))[0] == status


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", ["disconnect", "deadline", "drain"])
async def test_stream_owns_provider_read_and_backpressure(fake, monkeypatch, abort):
    _, transport, _, _ = fake
    transport.ready()
    reading, closed, draining = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = asyncio.Event()

    class Upstream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield delta({"text": "first"})
            reading.set()
            await await_or_fail(release.wait(), what="release fake read")
            yield record(native()) + _DONE

        async def aclose(self):
            closed.set()

    transport.stream(Upstream())
    if abort == "deadline":
        expire_after = control_completion_deadline(monkeypatch, runtime.COMPLETION_SECONDS)
    async with launched(fake) as desc, connection(desc) as (reader, writer):
        actual_drain = asyncio.StreamWriter.drain

        async def stop_drain(self):
            if self is not writer:
                draining.set()
                await await_or_fail(release.wait(), what="release downstream drain")
            await actual_drain(self)

        if abort == "drain":
            monkeypatch.setattr(asyncio.StreamWriter, "drain", stop_drain)
        try:
            writer.write(chat_wire(desc, {**_BASIC, "stream": True}))
            if abort == "drain":
                await await_or_fail(draining.wait(), what="hold first downstream drain")
                assert not reading.is_set()
            elif abort == "deadline":
                await expire_after(reading)
            else:
                await await_or_fail(reading.wait(), what="block in provider read after first chunk")
            if abort != "deadline":
                writer.close()
            await await_or_fail(closed.wait(), what="provider response closed by runtime")
            if abort == "deadline":
                frames = await read_stream(reader)
                assert [frame["choices"][0]["delta"] for frame in frames] == [{"role": "assistant"}, {"content": "first"}]
        finally:
            release.set()
    assert len(transport.requests) == 1


@pytest.mark.asyncio
async def test_transport_handoff_releases_credentials_before_headers(fake):
    home, transport, _, credentials = fake
    transport.ready()
    accepted, release = asyncio.Event(), asyncio.Event()

    async def headers(_request):
        accepted.set()
        await await_or_fail(release.wait(), what="release fake headers")
        return httpx.Response(200, json=native([{"text": "old-attempt"}]))

    transport.replies.append(headers)
    async with launched(fake) as desc, connection(desc) as (reader, writer):
        writer.write(chat_wire(desc))
        try:
            await await_or_fail(accepted.wait(), what="transport accepted immutable request")
            async with asyncio.timeout(1), credentials.credential_snapshot() as current:
                assert current.provider_state == _STATE
            await asyncio.to_thread(credentials.store.logout, _ACCOUNT, sessions_root=home / "sessions")
        finally:
            release.set()
        status, _, payload = await reply(reader)
    assert status == 200 and payload["choices"][0]["message"]["content"] == "old-attempt"
    assert len(transport.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("close_driver", [False, True])
async def test_catalog_waiter_isolation_and_owned_driver_close(fake, close_driver):
    _, transport, driver, _ = fake
    started, release = asyncio.Event(), asyncio.Event()
    transport.control.downscope()
    transport.control.catalog(quota_gate=(started, release))
    if not close_driver:
        transport.success()
        transport.success()
    async with launched(fake) as desc, connection(desc) as (_, disconnected):
        disconnected.write(chat_wire(desc))
        try:
            await await_or_fail(started.wait(), what="first request entered shared catalog fetch")
            disconnected.close()
            async with connection(desc) as (reader, writer), connection(desc) as (second, duplicate):
                writer.write(chat_wire(desc))
                duplicate.write(chat_wire(desc))
                if close_driver:
                    await driver.close()
                release.set()
                outcomes = await await_or_fail(asyncio.gather(reply(reader), reply(second)), what="both catalog waiters settle")
        finally:
            release.set()
    assert [outcome[0] for outcome in outcomes] == ([502, 502] if close_driver else [200, 200])
    assert len(transport.requests) == (0 if close_driver else 2)
    if not close_driver:
        one, two = [json.loads(req.content) for req in transport.requests]
        assert one["sessionId"] != two["sessionId"] and one["requestId"] != two["requestId"]
        assert outcomes[0][2]["id"] != outcomes[1][2]["id"]


@pytest.mark.asyncio
async def test_restart_rebuilds_safe_catalog_from_disk(fake):
    home, transport, _, _ = fake
    transport.ready()
    transport.success()
    async with launched(fake) as desc:
        assert (await exchange(desc, chat_wire(desc)))[0] == 200
    transport.control.downscope()
    transport.control.catalog(enum="MODEL_WRONG")
    next_driver = GoogleCredentialDriver(GoogleWire(_CONFIG, transport))
    async with runtime.ProxyRuntime(home, _google_driver=next_driver) as path:
        desc = json.loads(path.read_text())
        assert (await exchange(desc, chat_wire(desc)))[0] == 404
    assert not transport.control.expected
    assert len(transport.requests) == 1


@pytest.mark.asyncio
async def test_precommit_transient_retries_with_fresh_request_id(fake):
    _, transport, _, _ = fake
    transport.ready()
    transport.replies.append(httpx.Response(503, json={"error": {"code": 14, "status": "UNAVAILABLE"}}))
    transport.stream(delta({"text": "new"}) + record(native()) + _DONE)
    async with launched(fake) as desc, connection(desc) as (reader, writer):
        writer.write(chat_wire(desc, {**_BASIC, "stream": True}))
        frames = await read_stream(reader)
    assert frames[-1] == "[DONE]"
    first, second = [json.loads(req.content) for req in transport.requests]
    assert first.pop("requestId") != second.pop("requestId")
    assert first == second
    assert not transport.control.expected


@pytest.mark.asyncio
async def test_chat_serialization_failure_stage(fake, capsys):
    from zeta.core.http_privacy import UpstreamResponse
    from zeta.protocol.types import (
        Message,
        MessageRole,
        StreamEvent,
        StreamEventType,
        TextContent,
    )

    class Backend:
        provider = "google"
        model = _NEON
        connection_setup_count = 0
        retire = forbidden

        async def aclose(self, **kwargs):
            pass

        def complete(self, *args, **kwargs):
            return self.events()

        async def events(self):
            # Chat passes provider usage through; a non-finite number cannot be encoded as JSON.
            yield StreamEvent(
                StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, [TextContent("output-canary")]),
                data={"stop_reason": "stop", "usage": {"total_tokens": float("nan")}},
                upstream_response=UpstreamResponse(200),
            )

    async with launched(fake, factory=lambda *args, **kwargs: (Backend(), None)) as desc:
        status, _, body = await exchange(desc, chat_wire(desc))
    assert (status, body["error"]["type"]) == (502, "api_error")
    stderr = capsys.readouterr().err
    assert "canary" not in stderr + json.dumps(body)
    assert failures(stderr) == [{"stage": "local", "reason": "serialization", "upstream_status": 200}]
