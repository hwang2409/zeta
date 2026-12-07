"""Exercise the closed native Gemini subset at the loopback interface."""

import asyncio
import json
import os
import stat
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tests import test_google_g1
from tests.support.processes import readline_ready
from tests.test_google_g1 import chat_wire, native
from tests.test_google_wire import _NEON, _PROJECT
from tests.test_subscription_proxy import connection, exchange, forbidden, reply, wire
from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.oauth import ProviderLoginRequiredError
from zeta.protocol.types import (
    ImageContent,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
)
from zeta.subscription_proxy import request, routing, runtime
from zeta.subscription_proxy.errors import Rejected

chat_fake = test_google_g1.fake
_ACCOUNT = AccountId("google", "one")


@pytest.fixture
async def fake(chat_fake):
    home, transport, driver, credentials = chat_fake
    tokens = await asyncio.wait_for(asyncio.to_thread(credentials.read), 10)
    native_credentials = AccountCredentials(AccountStore(home), _ACCOUNT, driver)
    await asyncio.wait_for(asyncio.to_thread(native_credentials.save, tokens), 10)
    return home, transport, driver, native_credentials

_PREFIX = b"/v1beta/models/"
_MODEL = b"google%3Aone%2Fgemini-4-neon-xhigh"
_SUFFIX = b":generateContent"
_PATH = _PREFIX + _MODEL + _SUFFIX
_START = b"POST " + _PATH + b" HTTP/1.1"
_TEXT = {"text": "prompt-canary"}
_USER = {"role": "user", "parts": [_TEXT]}
_BASIC = {"contents": [_USER]}
_ERRORS = {
    400: ("INVALID_ARGUMENT", "Invalid Gemini request."),
    401: ("UNAUTHENTICATED", "Local authentication failed."),
    404: ("NOT_FOUND", "Account or model not found."),
    413: ("RESOURCE_EXHAUSTED", "Request body is too large."),
    429: ("RESOURCE_EXHAUSTED", "Local request limit reached."),
    500: ("INTERNAL", "Local proxy failed."),
    502: ("UNAVAILABLE", "Provider completion failed."),
}


def assert_error(response, code, *, fault=None):
    status, headers, body = response
    kind, text = _ERRORS[code] if fault is None else fault
    assert (status, headers["content-type"], body) == (code, "application/json", {
        "error": {"code": code, "message": text, "status": kind},
    })


def gemini_wire(desc, body=_BASIC, *, start=_START, changes=(), extra=()):
    return wire(desc, body, start=start, changes=(
        (b"Authorization", None), (b"anthropic-version", None),
        (b"x-goog-api-key", desc["bearer"].encode()), *changes,
    ), extra=extra)


@asynccontextmanager
async def listener(home, driver=None):
    async with runtime.ProxyRuntime(home, _google_driver=driver) as path:
        yield path, json.loads(path.read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("synthetic", [False, True])
async def test_target_rejected_after_request_line_only(fake, monkeypatch, synthetic):
    # test-contract: seam no header/body, routing or backend work may run for a malformed target
    home, transport, driver, _ = fake
    for module, name in ((request, "envelope"), (request, "body"), (routing, "route"),
                         (runtime.ProxyRuntime, "_backend"), (AccountStore, "is_registered")):
        monkeypatch.setattr(module, name, forbidden)
    bad_models = (
        b"google%253Aone%2Fgemini-4-neon-xhigh", b"google%3Aone%252Fgemini-4-neon-xhigh",
        b"google%253Aone%252Fgemini-4-neon-xhigh", b"google%3Aone%2Fm%25", b"google:one/m",
        b"google%3aone%2fm", b"%67oogle%3Aone%2Fm", b"google%3Aone/m", b"google%3Aone%2Fm%2Fx",
        b"google%3Aone%3Ax%2Fm", b"google%3Aone%2Fm+x", b"", b"google%3A%2Fm", b"google%3Aone%2F",
        b"google%3AONE%2Fm", b"claude%3Aone%2Fm", b"google%3Aone%2F.", b"google%3Aone%2F..",
        b"google%3Aone%2Fm%00", b"google%3Aone%2Fm%09", b"google%3Aone%2Fm%7F", b"google%3Aone%2F%C3%A9",
        b"google%3Aone%2F%C0%AF", b"google%3Aone%2F%FF", b"google%3Aone%2F%G0", b"google%3Aone%2F%",
        b"google%3A" + b"x" * 32 + b"%2F" + b"x" * 257,
    )
    bad_paths = [*(_PREFIX + m + _SUFFIX for m in bad_models), _PATH + b"?key=auth-canary",
                 _PATH + b"?alt=sse", _PATH + b"#fragment", _PATH + b";param", _PATH + b"/",
                 _PREFIX + _MODEL + b":streamGenerateContent"]
    async with listener(home, driver if synthetic else None) as (_, desc):
        for line in (*(b"POST " + path + b" HTTP/1.1" for path in bad_paths),
                     b"GET " + _PATH + b" HTTP/1.1", b"POST " + _PATH + b" HTTP/1.0"):
            assert_error(await exchange(desc, line + b"\r\n"), 400)
        for path in (b"/v1/models/" + _MODEL + _SUFFIX, b"/models/" + _MODEL + _SUFFIX,
                     b"/v1beta1/models/" + _MODEL + _SUFFIX, b"http://localhost" + _PATH):
            status, _, payload = await exchange(desc, b"POST " + path + b" HTTP/1.1\r\n")
            assert status == 400 and payload["error"]["message"] == "Invalid Messages request."
    assert not transport.requests


@pytest.mark.parametrize("model", ["google:a/m%", "google:a/m/x", "google:a:b/m", "google:a/.",
                                   "google:a/..", "google:/m", "google:a/", "google:A/m", "google:a/m\n",
                                   "google:a/é", "google:" + "a" * 32 + "/" + "m" * 257, None])
def test_invalid_decoded_identity_never_reaches_registry(model):
    store = Mock(spec=AccountStore)
    with pytest.raises(Rejected):
        routing.google_route_identity(model)
    with pytest.raises(Rejected):
        routing.route(model, store, google=True)
    # test-contract: seam pure identity validation may not consult the registry
    store.is_registered.assert_not_called()


def test_registry_uses_canonical_identity():
    store = Mock(spec=AccountStore)
    identity = "google:" + _ACCOUNT.name + "/" + _NEON
    assert routing.google_route_identity(identity) == (_ACCOUNT, _NEON)
    # test-contract: seam pure identity validation may not consult the registry
    store.is_registered.assert_not_called()
    assert routing.route(identity, store, google=True) == (_ACCOUNT, _NEON)
    # test-contract: seam the route checks the registry once with the validated identity
    store.is_registered.assert_called_once_with(_ACCOUNT)


@pytest.mark.asyncio
async def test_native_headers_and_shared_auth_throttle_without_body(tmp_path, monkeypatch):
    monkeypatch.setattr(request, "body", forbidden)
    monkeypatch.setattr(routing, "route", forbidden)
    async with listener(tmp_path) as (_, desc):
        key = desc["bearer"].encode()
        length = (b"Content-Length", b"1000")
        for header, value in ((b"Host", b"unexpected"), (b"Origin", b"http://localhost"),
                              (b"Transfer-Encoding", b"chunked"), (b"Content-Encoding", b"gzip"),
                              (b"Upgrade", b"websocket"), (b"Content-Type", b"text/plain"),
                              (b"x-goog-api-client", b"client"), (b"user-agent", b"client"),
                              (b"accept", b"application/json"), (b"accept-encoding", b"identity"),
                              (b"anthropic-version", b"2023-06-01"), (b"x-unknown", b"header-canary")):
            assert_error(await exchange(desc, gemini_wire(desc, b"", changes=(length, (header, value)))), 400)
        assert_error(await exchange(desc, gemini_wire(desc, b"", changes=(length,), extra=(b"Content-Length: 1",))), 400)
        assert_error(await exchange(desc, gemini_wire(desc, b"", changes=((b"Content-Length", str(request.BODY + 1).encode()),))), 413)
        for changes, extra in (
            (((b"x-goog-api-key", None),), ()),
            (((b"x-goog-api-key", b"wrong-canary"),), ()),
            ((), (b"X-Goog-Api-Key: " + key,)),
            (((b"x-goog-api-key", None), (b"Authorization", b"Bearer " + key)), ()),
            ((), (b"Authorization: Bearer " + key,)),
            ((), (b"x-api-key: " + key,)),
            (((b"x-goog-api-key", None),), (b"x-api-key: " + key, b"x-api-key: " + key)),
        ):
            assert_error(await exchange(desc, gemini_wire(desc, b"", changes=(length, *changes), extra=extra)), 401)
        assert (await exchange(desc, chat_wire(desc, b"", changes=(length, (b"Authorization", key)))))[0] == 401
        assert_error(await exchange(desc, gemini_wire(desc, b"", changes=(length,))), 429)
        assert (await exchange(desc, wire(desc, b"", changes=(length,))))[0] == 429


def _call(id_="a", name="f", **fields):
    return {"functionCall": {"id": id_, "name": name, "args": {"arg": "argument-canary"}, **fields}}


def _result(id_="a", name="f", **fields):
    return {"functionResponse": {"id": id_, "name": name, "response": {"result": "result-canary"}, **fields}}


def _model(*parts):
    return {"role": "model", "parts": list(parts)}


def _user(*parts):
    return {"role": "user", "parts": list(parts)}


def _tools(*declarations):
    return [{"functionDeclarations": list(declarations)}]


_DECL = {"name": "f", "parameters": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    *({**_BASIC, field: {}} for field in ("model", "safetySettings", "toolConfig", "cachedContent", "labels", "unknown")),
    *({**_BASIC, "generationConfig": config} for config in ({}, {"candidateCount": 2}, {"candidateCount": True},
      {"candidateCount": 1.0}, *({"candidateCount": 1, field: {}} for field in (
          "temperature", "topP", "topK", "maxOutputTokens", "stopSequences", "responseMimeType",
          "responseSchema", "seed", "presencePenalty", "frequencyPenalty", "thinkingConfig")))),
    {"systemInstruction": {"parts": [_TEXT]}}, {**_BASIC, "systemInstruction": {"role": "system", "parts": [_TEXT]}},
    {**_BASIC, "systemInstruction": {"parts": [_call()]}}, {**_BASIC, "systemInstruction": {"parts": [_TEXT] * 257}},
    {**_BASIC, "systemInstruction": {"parts": []}}, {"contents": []}, {"contents": [_USER] * 1025},
    {"contents": [{**_USER, "extra": 0}]}, {"contents": [{**_USER, "role": "assistant"}]},
    {"contents": [_user()]}, {"contents": [_user(*([_TEXT] * 257))]},
    {"contents": [_user(*([_TEXT] * 256))] * 16, "systemInstruction": {"parts": [_TEXT]}},
    {"contents": [_USER] * 1024, "systemInstruction": {"parts": [_TEXT]}},
    *({"contents": [_user({field: {}})]} for field in ("inlineData", "inline_data", "fileData", "thought", "thoughtSignature")),
    {"contents": [_user({**_TEXT, "unknown": 0})]}, {"contents": [_user({"text": 5})]},
    {"contents": [_user(_call())]}, {"contents": [_model(_result())]},
    {"contents": [_model(_call(), _TEXT), _user(_result())]},
    {"contents": [_model(_call()), _user(_result(), _TEXT)]}, {"contents": [_user(_result())]},
    {"contents": [_model(_call())]}, {"contents": [_model(_call()), _USER, _user(_result())]},
    {"contents": [_model(_call(), _call("b")), _user(_result())]},
    {"contents": [_model(_call(), _call("b")), _user(_result()), _user(_result("b"))]},
    {"contents": [_model(_call(), _call("b")), _user(_result(), _result())]},
    {"contents": [_model(_call()), _user(_result("b"))]}, {"contents": [_model(_call()), _user(_result(name="g"))]},
    {"contents": [_model(_call()), _user(_result())] * 2},
    *({"contents": [_model(call), _user(_result())]} for call in (
        _call(""), _call("a" * 257), _call(name="1f"), _call(args=[]), _call(unknown=0),
        _call(args={"k": "x" * request.STRING}),
    )),
    *({"contents": [_model(_call()), _user(result)]} for result in (
        _result(unknown=0), _result(response={"result": "x", "error": False}), _result(response={"result": {}}),
    )),
    *({**_BASIC, "tools": tools} for tools in ([], _tools(), _tools(_DECL) * 2, _tools(_DECL, _DECL),
        _tools(*([_DECL] * 257)), [{"googleSearch": {}}], [{"codeExecution": {}}],
        _tools({"name": "f", "parametersJsonSchema": {}}), _tools({**_DECL, "description": []}),
        _tools({**_DECL, "parameters": []}), _tools({**_DECL, "parameters": {"k": "x" * request.STRING}}),
    )),
    b'{"contents":[{"role":"user","parts":[{"text":"x","text":"y"}]}]}',
    b'{"contents":[{"role":"user","parts":[{"text":"x"}]}],"tools":[{"functionDeclarations":[{"name":"f","parameters":{"k":1e999}}]}]}',
    b'{"contents":' + b"[" * 64 + b"0" + b"]" * 64 + b"}",
    {"contents": [_user({"text": "x" * (request.STRING + 1)})]},
], ids=lambda value: None)
async def test_closed_body_rejected_before_dispatch(tmp_path, monkeypatch, body):
    # test-contract: seam schema validation must precede backend and account effects
    monkeypatch.setattr(runtime.ProxyRuntime, "_backend", forbidden)
    async with listener(tmp_path) as (_, desc):
        assert_error(await exchange(desc, gemini_wire(desc, body)), 400)


@pytest.mark.asyncio
async def test_exact_native_translation_over_real_listener(fake, caplog, capsys):
    home, transport, driver, _ = fake
    transport.ready()
    output = [_call("up-a"), _call("up-b")]
    transport.success(output, "FUNCTION_CALL")
    config = {"candidateCount": 1}
    system = {"parts": [{"text": "system-canary"}, {"text": "second"}]}
    tools = _tools({**_DECL, "description": "", "parameters": {"opaque": {"k": True}}})
    turns = [_USER, _model({"text": "hé"}, {"text": "tail"}), _model(_call(), _call("b"))]
    body = {"contents": [*turns, _user(_result("b"), _result())], "generationConfig": config,
            "systemInstruction": system, "tools": tools}
    async with listener(home, driver) as (path, desc), connection(desc) as (reader, writer):
        assert set(desc) == {"version", "base_url", "bearer", "pid"}
        writer.write(chat_wire(desc, {"model": "google:missing/" + _NEON, "messages": [{"role": "user", "content": "x"}]}))
        code, headers, _ = await reply(reader)
        assert (code, headers["connection"]) == (404, "keep-alive")
        writer.write(gemini_wire(desc, body, changes=((b"Connection", b"close"),)))
        status, headers, payload = await reply(reader)
        assert (status, headers["content-type"], headers["connection"], payload) == (
            200, "application/json", "close", native(output, "FUNCTION_CALL"),
        )
    assert not path.exists()
    [req] = transport.requests
    sent = json.loads(req.content)
    assert req.method == "POST" and req.url.path.endswith(":generateContent") and not req.url.query
    assert "x-goog-api-key" not in req.headers
    expected = {"project": _PROJECT, "model": _NEON, "sessionId": sent["sessionId"], "requestId": sent["requestId"],
                "request": {"contents": [*turns, _user(_result(), _result("b"))], "generationConfig": config,
                            "systemInstruction": system, "tools": tools}}
    assert req.content == json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()
    logs = caplog.text + capsys.readouterr().err
    for value in (desc["bearer"], "prompt-canary", "argument-canary", "result-canary", "system-canary", "up-a", _NEON):
        assert value not in logs


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["STOP", "MAX_TOKENS", "SAFETY"])
async def test_text_parts_and_finish(fake, finish):
    home, transport, driver, _ = fake
    transport.ready()
    parts = [{"text": "hé"}, {"text": ""}, {"text": "tail"}]
    transport.success(parts, finish)
    async with listener(home, driver) as (_, desc):
        code, headers, body = await exchange(desc, gemini_wire(desc))
    assert (code, headers["content-type"], body) == (200, "application/json", native(parts, finish))


@pytest.mark.asyncio
async def test_registered_account_catalog_and_fixed_provider_error(fake, caplog, capsys):
    home, transport, driver, _ = fake
    transport.ready()
    transport.replies.append(httpx.Response(403, json={"error": {"message": "provider-canary"}}))
    async with listener(home, driver) as (_, desc):
        for path in (_PATH.replace(b"one%2F", b"account-canary%2F"), _PATH.replace(_NEON.encode(), b"model-canary")):
            assert_error(await exchange(desc, gemini_wire(desc, start=b"POST " + path + b" HTTP/1.1")), 404)
        assert_error(await exchange(desc, gemini_wire(desc)), 502)
    assert len(transport.requests) == 1
    stderr = capsys.readouterr().err
    assert 'subscription proxy failure: {"stage":"upstream","upstream_status":403}\n' in stderr
    logs = caplog.text + stderr
    for value in (desc["bearer"], "account-canary", "model-canary", "provider-canary", "prompt-canary"):
        assert value not in logs


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks,reason,usage", [
    (None, "stop", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ([], "stop", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ([ImageContent("image-canary", "image/png")], "stop", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ([ThinkingContent("thinking-canary")], "stop", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ([TextContent("reply-canary")], "unknown", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    ([TextContent("reply-canary")], "stop", {"prompt_tokens": True, "completion_tokens": 0, "total_tokens": 1}),
    ([TextContent("reply-canary")], "stop", {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 7}),
])
async def test_bad_terminal_returns_only_fixed_502(fake, monkeypatch, blocks, reason, usage):
    home, transport, driver, _ = fake

    async def terminal(run, _output):
        return StreamEvent(StreamEventType.MESSAGE_END,
                           message=None if blocks is None else Message(MessageRole.ASSISTANT, blocks),
                           data={"stop_reason": reason, "usage": usage})

    # test-contract: seam malformed canonical events must not commit success
    monkeypatch.setattr(runtime, "_terminal", terminal)
    async with listener(home, driver) as (_, desc):
        assert_error(await exchange(desc, gemini_wire(desc)), 502)
    assert not transport.requests


@pytest.mark.asyncio
async def test_actual_cli_google_remains_unavailable_before_effects(tmp_path):
    # Run the CLI entry point with tripwires, without reading the operator's home or environment.
    code = """
import sys
import httpx
from zeta.accounts import AccountStore
from zeta.accounts.home import AccountHomes
from zeta.cli.main import main
from zeta.subscription_proxy import routing, runtime

def forbidden(*args, **kwargs):
    print('unexpected Google side effect', file=sys.stderr, flush=True)
    raise AssertionError

routing.route = AccountStore.is_registered = AccountHomes.credentials = forbidden
runtime.build_backend = runtime.GoogleBackend = httpx.AsyncClient.send = forbidden

def no_connect(event, args):
    if event == 'socket.connect':
        forbidden()

sys.addaudithook(no_connect)
raise SystemExit(main(['subscription-proxy', '--port', '0']))
"""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", code, env={"HOME": str(tmp_path), "ZETA_HOME": str(tmp_path),
        "ZETA_ACCOUNT_HOME": str(tmp_path), "PATH": os.defpath}, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        ready = await readline_ready(proc.stdout, what="subscription proxy")
        path = Path(os.fsdecode(ready.rstrip(b"\n")))
        assert path == tmp_path / "run" / f"subscription-proxy.{proc.pid}.json"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        desc = json.loads(path.read_text())
        assert_error(await exchange(desc, gemini_wire(desc)), 502)
        proc.terminate()
        stdout, stderr = await asyncio.wait_for(proc.communicate(), 10)
        assert proc.returncode == 0 and not stdout and not path.exists()
        assert b'subscription proxy failure: {"stage":"local","reason":"backend"}\n' in stderr
        assert b"unexpected Google side effect" not in stderr
        assert desc["bearer"].encode() not in stderr and b"prompt-canary" not in stderr
    finally:
        if proc.returncode is None:
            proc.kill()
            await asyncio.wait_for(proc.communicate(), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status, fault", [
    (ProviderLoginRequiredError("provider-canary"), 401, ("UNAUTHENTICATED", "Provider authentication failed.")),
    (RuntimeError("provider-canary"), 500, None),
])
async def test_fixed_exception_at_completion_seam(tmp_path, monkeypatch, capsys, error, status, fault):
    async def failure(*args):
        raise error

    # test-contract: seam project typed runtime failures without their exception message
    monkeypatch.setattr(runtime.ProxyRuntime, "_backend", failure)
    async with listener(tmp_path) as (_, desc):
        assert_error(await exchange(desc, gemini_wire(desc)), status, fault=fault)
    assert 'subscription proxy failure: {"stage":"local","reason":"backend"}\n' in capsys.readouterr().err
