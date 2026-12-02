import asyncio
import base64
import json
import logging
import threading
import time
import traceback

import httpx
import pytest

from zeta import decisions
from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.accounts.home import AccountHomes
from zeta.codex import (
    CODEX_TOKEN_URL,
    CodexAuthError,
    CodexBackendError,
    CodexCredentialDriver,
    CodexHTTPError,
)
from zeta.oauth import OAuthTokens
from zeta.providers.transport import HTTPClientLease

_INPUT = "private-decisions-input-canary"
_CLAIMS = base64.urlsafe_b64encode(
    b'{"https://api.openai.com/auth":{"chatgpt_account_id":"selected-account"}}'
).decode()
_TOKEN = f"test.{_CLAIMS}.private-bearer-canary"
_PREDICATE = {"type": "predicate", "instructions": "Is this true?"}
_CHOICE = {
    "type": "choice", "name": "pick", "instructions": "Pick one.",
    "choices": [{"value": True}, {"value": "true"}],
}
_SCORE = {
    "type": "score", "name": "rate", "instructions": "Rate this.",
    "levels": [{"label": "low"}, {"label": "high", "description": "High impact"}],
}
_USAGE = {
    "input_tokens": 10, "output_tokens": 0, "total_tokens": 10,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0},
}


def _result(answers):
    return {"model": "gpt-6-luna", "usage": _USAGE, "answers": answers}


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    store = AccountStore(tmp_path)
    account = AccountId("codex", "selected")
    AccountCredentials(store, account, CodexCredentialDriver()).save(
        OAuthTokens(_TOKEN, "fake-refresh", time.time() + 3600)
    )
    store.set_default(account)

    requests = []
    reply = {"status": 200, "body": b"", "headers": {}}
    transport_logger = logging.getLogger("httpcore.http11")

    async def handle(request):
        if str(request.url) == CODEX_TOKEN_URL and (oauth := reply.get("oauth")):
            return await oauth(request)
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/decisions"
        requests.append(request)
        # Match httpcore's DEBUG trace, which can expose reflected headers.
        transport_logger.debug("response headers: %s", reply["headers"])
        if error := reply.get("error"):
            raise error
        return httpx.Response(reply["status"], content=reply["body"], headers=reply["headers"])

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw)
    )
    return requests, reply


@pytest.mark.parametrize(
    ("request_body", "match"),
    [
        ({"input": [_INPUT], "questions": [_PREDICATE]}, "Invalid Decisions input"),
        ({"input": _INPUT, "questions": [_PREDICATE], "model": _INPUT}, "requires input and questions"),
        ({"input": _INPUT, "questions": []}, "1–400"),
        ({"input": _INPUT, "questions": [_PREDICATE] * 401}, "1–400"),
        ({"input": _INPUT, "questions": [{"type": _INPUT, "instructions": _INPUT}]}, "question type"),
        ({"input": _INPUT, "questions": [{**_PREDICATE, "instructions": [_INPUT]}]}, "Invalid Decisions question"),
        ({"input": _INPUT, "questions": [{**_CHOICE, "choices": [{"value": _INPUT}]}]}, "2–255"),
        ({"input": _INPUT, "questions": [{**_CHOICE, "choices": [{"value": str(i)} for i in range(256)]}]}, "2–255"),
        ({"input": _INPUT, "questions": [{**_CHOICE, "choices": [{"value": _INPUT}] * 2}]}, "unique"),
        ({"input": _INPUT, "questions": [{**_CHOICE, "choices": [{"value": 1}, {"value": _INPUT}]}]}, "Invalid Decisions choice"),
        ({"input": _INPUT, "questions": [{**_SCORE, "levels": [{"label": _INPUT}]}]}, "2–10"),
        ({"input": _INPUT, "questions": [{**_SCORE, "levels": [{"label": str(i)} for i in range(11)]}]}, "2–10"),
        ({"input": _INPUT, "questions": [{**_SCORE, "levels": [{"label": _INPUT}, {}]}]}, "Invalid Decisions score level"),
    ],
)
async def test_invalid_request_stops_before_http(fake_server, caplog, request_body, match):
    requests, _ = fake_server
    with pytest.raises(ValueError, match=match) as caught:
        await decisions.decide(request_body)
    assert not requests
    _assert_private(caught.value, caplog.text)


_TEXT_PART = {"type": "input_text", "text": _INPUT}
_IMAGE_PART = {"type": "input_image", "image_url": "https://example.test/image.png", "detail": "original"}
_JSON_PART = {"type": "input_json", "data": [{"evidence": [True, None, 3]}]}
_FUNCTION = {
    "type": "function_call", "call_id": "f", "name": "lookup.v1", "arguments": "{}",
    "namespace": "f" * 128, "status": "completed",
}
_CUSTOM = {
    "type": "custom_tool_call", "call_id": "c" * 64, "name": "c" * 64, "input": _INPUT,
    "namespace": "c" * 64, "id": None,
}
_FUNCTION_OUTPUT = {"type": "function_call_output", "call_id": "f", "output": [_TEXT_PART, _IMAGE_PART]}
_CUSTOM_OUTPUT = {"type": "custom_tool_call_output", "call_id": "c" * 64, "output": _INPUT}


async def test_sends_ordered_input_and_structured_instructions(fake_server):
    requests, reply = fake_server
    parts = [_TEXT_PART, _IMAGE_PART, _JSON_PART]
    items = [
        {"role": "system", "content": ""},
        {"type": "message", "role": "developer", "content": [_TEXT_PART]},
        {"role": "user", "content": parts},
        _FUNCTION, _CUSTOM, _CUSTOM_OUTPUT, _FUNCTION_OUTPUT,
        {"role": "assistant", "phase": "final_answer", "content": [
            {"type": "output_text", "text": "done"}, {"type": "refusal", "refusal": "declined"},
        ]},
    ]
    questions = [{**question, "instructions": parts} for question in (_PREDICATE, _CHOICE, _SCORE)]
    answers = [{"type": "refusal", "name": question.get("name")} for question in questions]
    reply["body"] = json.dumps(_result(answers)).encode()
    try:
        response = await decisions.decide({"input": items, "questions": questions})
    except ValueError:
        response = None
    assert len(requests) == 1, "documented structured request did not reach HTTP"
    assert response == _result(answers)
    assert json.loads(requests[0].content) == {"model": "gpt-6-luna", "input": items, "questions": questions}


@pytest.mark.parametrize("items", [
    pytest.param([{"role": "system", "content": [_IMAGE_PART]}], id="system-is-text-only"),
    pytest.param([{"role": "assistant", "content": [_TEXT_PART]}], id="assistant-is-output-only"),
    pytest.param([{"role": "user", "content": _INPUT, "phase": "commentary"}], id="phase-is-assistant-only"),
    pytest.param([{"role": "user", "content": [_TEXT_PART] * 16_385}], id="too-many-parts"),
    pytest.param([{"role": "user", "content": _INPUT}] * 131_073, id="too-many-items"),
    pytest.param([_FUNCTION_OUTPUT, _FUNCTION], id="output-before-call"),
    pytest.param([_FUNCTION, {**_FUNCTION_OUTPUT, "call_id": _INPUT}], id="unmatched-output"),
    pytest.param([_FUNCTION, {**_FUNCTION_OUTPUT, "type": "custom_tool_call_output"}], id="wrong-tool-kind"),
    pytest.param([_CUSTOM, {**_CUSTOM_OUTPUT, "output": [_JSON_PART]}], id="tool-output-no-json"),
    pytest.param([{**_FUNCTION, "call_id": ""}], id="empty-call-id"),
    pytest.param([{**_CUSTOM, "call_id": "x" * 65}], id="long-call-id"),
    pytest.param([{**_CUSTOM, "name": "lookup.v1"}], id="custom-name-no-dot"),
    pytest.param([{**_FUNCTION, "name": "n" * 129}], id="long-function-name"),
    pytest.param([{**_CUSTOM, "namespace": "n" * 65}], id="long-custom-namespace"),
    pytest.param([{**_FUNCTION, "arguments": "x" * 1_048_577}], id="long-arguments"),
])
async def test_invalid_structured_input_stops_before_http(fake_server, caplog, items):
    requests, _ = fake_server
    with pytest.raises(ValueError, match="Invalid Decisions input") as caught:
        await decisions.decide({"input": items, "questions": [_PREDICATE]})
    assert not requests
    _assert_private(caught.value, caplog.text)


@pytest.mark.parametrize("instructions", [
    pytest.param([], id="empty-instructions"),
    pytest.param([_TEXT_PART] * 16_385, id="too-many-parts"),
    pytest.param("x" * 1_048_577, id="long-instructions"),
    pytest.param([{**_TEXT_PART, "text": "x" * 10_485_761}], id="long-text-part"),
    pytest.param([{**_IMAGE_PART, "image_url": "file-image-id"}], id="no-file-id"),
    pytest.param([{**_IMAGE_PART, "detail": "medium"}], id="unknown-detail"),
    pytest.param([{**_TEXT_PART, "prompt_cache_breakpoint": {"mode": "explicit"}}], id="no-cache-options"),
    pytest.param([{**_JSON_PART, "data": [_INPUT]}], id="json-root-array-requires-objects"),
    pytest.param([{**_JSON_PART, "data": {"x": [0] * 9_999}}], id="json-value-count"),
    pytest.param([{**_JSON_PART, "data": {"x": "é" * 131_069}}], id="json-utf8-bytes"),
    pytest.param([{**_JSON_PART, "data": {"x": float("nan")}}], id="non-json-number"),
    pytest.param([{**_JSON_PART, "data": {"x": {1: _INPUT}}}], id="non-string-json-key"),
])
async def test_invalid_instructions_stop_before_http(fake_server, caplog, instructions):
    requests, _ = fake_server
    question = {**_PREDICATE, "instructions": instructions}
    with pytest.raises(ValueError, match="Invalid Decisions question") as caught:
        await decisions.decide({"input": _INPUT, "questions": [question]})
    assert not requests
    _assert_private(caught.value, caplog.text)


async def test_json_depth_limit(fake_server, caplog):
    requests, reply = fake_server
    reply["body"] = json.dumps(_result([{"type": "refusal", "name": None}])).encode()
    data = {}
    for _ in range(31):
        data = {"nested": data}
    part = {**_JSON_PART, "data": data}
    question = {**_PREDICATE, "instructions": [part]}
    await decisions.decide({"input": _INPUT, "questions": [question]})
    part["data"] = {"nested": data}
    with pytest.raises(ValueError, match="Invalid Decisions question") as caught:
        await decisions.decide({"input": _INPUT, "questions": [question]})
    assert len(requests) == 1, "only the 32-container request should reach HTTP"
    _assert_private(caught.value, caplog.text)


async def test_request_accepts_documented_upper_limits(fake_server):
    requests, reply = fake_server
    parts = [
        {**_JSON_PART, "data": {"x": [0] * 9_998}},
        {**_JSON_PART, "data": {"x": "é" * 131_068}},
        *([_TEXT_PART] * 16_382),
    ]
    questions = [
        {**_CHOICE, "choices": [{"value": str(i)} for i in range(255)]},
        {**_SCORE, "levels": [{"label": str(i)} for i in range(10)]},
        *([_PREDICATE] * 397),
        {**_PREDICATE, "instructions": parts},
    ]
    answers = [{"type": "refusal", "name": question.get("name")} for question in questions]
    reply["body"] = json.dumps(_result(answers)).encode()
    result = await decisions.decide({"input": _INPUT, "questions": questions})
    assert result == _result(answers)
    assert json.loads(requests[0].content)["questions"] == questions


async def test_parses_typed_answers_and_refusal(fake_server):
    requests, reply = fake_server
    questions = [_PREDICATE, _CHOICE, _SCORE, {**_PREDICATE, "name": "declined"}]
    answers = [
        {"type": "predicate", "name": None, "probability": 0.81},
        {
            "type": "choice", "name": "pick", "choice": True, "confidence": 0.9,
            "probabilities": [{"value": True, "probability": 0.9}, {"value": "true", "probability": 0.1}],
        },
        {
            "type": "score", "name": "rate", "score": 0.75, "confidence": 0.75,
            "probabilities": [
                {"value": 0, "label": "low", "probability": 0.25},
                {"value": 1, "label": "high", "probability": 0.75},
            ],
        },
        {"type": "refusal", "name": "declined"},
    ]
    extra = {"vendor_extra": _INPUT}
    wire_answers = [answer | extra for answer in answers]
    wire_answers[0]["choice"] = True  # A documented field on the wrong variant is also extra.
    for answer in wire_answers[1:3]:
        answer["probabilities"] = [row | extra for row in answer["probabilities"]]
    wire_usage = _USAGE | extra | {
        key: _USAGE[key] | extra for key in ("input_tokens_details", "output_tokens_details")
    }
    reply["body"] = json.dumps(_result(wire_answers) | extra | {"usage": wire_usage}).encode()
    result = await decisions.decide({"input": _INPUT, "questions": questions})
    assert result == _result(answers), "only documented response fields should reach the caller"
    [sent] = requests
    assert sent.headers["authorization"] == f"Bearer {_TOKEN}"
    assert sent.headers["chatgpt-account-id"] == "selected-account"
    assert sent.headers["accept"] == "application/json"
    assert json.loads(sent.content) == {"model": "gpt-6-luna", "input": _INPUT, "questions": questions}


def _assert_private(error, logs):
    diagnostic = "".join(traceback.format_exception(error)) + repr(vars(error)) + logs
    assert _TOKEN not in diagnostic and _INPUT not in diagnostic, "secret reached diagnostics"
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
async def test_status_mapping_does_not_expose_error_body_or_headers(fake_server, caplog, status):
    requests, reply = fake_server
    caplog.set_level(logging.DEBUG, logger="httpcore.http11")
    reply.update(
        status=status,
        headers={"Retry-After": "30", "X-Reflected": f"{_TOKEN} {_INPUT}"},
        body=f"{_TOKEN} {_INPUT}".encode(),
    )
    error_type = decisions.DecisionsOAuthClosedError if status in (401, 403) else CodexHTTPError
    with pytest.raises(error_type) as caught:
        await decisions.decide({"input": _INPUT, "questions": [_PREDICATE]})
    assert caught.value.status_code == status
    if status in (401, 403):
        assert caught.value.code == "decisions_oauth_closed"
        assert "closed for this Codex account" in str(caught.value)
    else:
        assert caught.value.retryable and caught.value.retry_after == 30
        assert caught.value.response_body is None
    assert len(requests) == 1
    _assert_private(caught.value, caplog.text)


@pytest.mark.parametrize(
    ("question", "response"),
    [
        (_PREDICATE, f"not JSON: {_TOKEN} {_INPUT}".encode()),
        (_PREDICATE, json.dumps(_result([])).encode()),
        (_PREDICATE, json.dumps(_result([{"type": "refusal"}])).encode()),
        (_PREDICATE, json.dumps(_result([{"type": "predicate", "name": None, "probability": True}])).encode()),
        (_PREDICATE, json.dumps(_result([{"type": "predicate", "name": None, "probability": float("nan")}])).encode()),
        (_PREDICATE, json.dumps(_result([{"type": "predicate", "name": _INPUT, "probability": 0.5}])).encode()),
        (_CHOICE, json.dumps(_result([{"type": "choice", "name": "pick", "choice": _INPUT, "confidence": 1, "probabilities": []}])).encode()),
        (_SCORE, json.dumps(_result([{"type": "score", "name": "rate", "score": 2, "confidence": 1, "probabilities": []}])).encode()),
        (_PREDICATE, json.dumps({**_result([{"type": "refusal", "name": None}]), "usage": _INPUT}).encode()),
    ],
)
async def test_invalid_response_is_not_returned_or_exposed(fake_server, caplog, question, response):
    _, reply = fake_server
    reply["body"] = response
    with pytest.raises(CodexHTTPError, match="invalid response") as caught:
        await decisions.decide({"input": _INPUT, "questions": [question]})
    _assert_private(caught.value, caplog.text)


async def test_transport_error_does_not_chain_request_details(fake_server, caplog):
    _, reply = fake_server
    reply["error"] = httpx.ReadError(f"transport diagnostic: {_TOKEN} {_INPUT}")
    with pytest.raises(CodexHTTPError, match="failed in transport") as caught:
        await decisions.decide({"input": _INPUT, "questions": [_PREDICATE]})
    assert caught.value.retryable
    _assert_private(caught.value, caplog.text)


@pytest.mark.parametrize(
    ("status", "body", "error_type", "message"),
    [
        pytest.param(
            200, json.dumps(_result([{"type": "refusal", "name": None}])).encode(),
            CodexHTTPError, "could not close", id="success",
        ),
        pytest.param(
            401, b"", decisions.DecisionsOAuthClosedError, "closed for this Codex account",
            id="auth-error",
        ),
        pytest.param(200, b"invalid JSON", CodexHTTPError, "invalid response", id="parse-error"),
    ],
)
async def test_client_close_failure_precedence(
    fake_server, monkeypatch, caplog, status, body, error_type, message
):
    _, reply = fake_server
    reply.update(status=status, body=body)

    async def fail_close(_transport):
        raise OSError(f"close diagnostic: {_TOKEN} {_INPUT}")

    monkeypatch.setattr(httpx.MockTransport, "aclose", fail_close)
    error = None
    try:
        await decisions.decide({"input": _INPUT, "questions": [_PREDICATE]})
    except (CodexBackendError, OSError) as exc:
        error = exc
    assert type(error) is error_type and message in str(error), "wrong outcome after client close failed"
    _assert_private(error, caplog.text)


async def test_cancelled_constructor_closes_owned_client(fake_server, monkeypatch):
    requests, _ = fake_server
    loop = asyncio.get_running_loop()
    constructed = asyncio.Event()
    closed = asyncio.Event()
    release = threading.Event()
    leases = []
    real_lease = decisions.HTTPClientLease

    def blocked_handoff(*args, **kwargs):
        lease = real_lease(*args, **kwargs)
        leases.append(lease)
        close = lease.client.aclose

        async def track_close():
            await close()
            closed.set()

        lease.client.aclose = track_close
        loop.call_soon_threadsafe(constructed.set)
        assert release.wait(10), "test did not release the constructor"
        return lease

    monkeypatch.setattr(decisions, "HTTPClientLease", blocked_handoff)
    task = asyncio.create_task(decisions.decide({"input": _INPUT, "questions": [_PREDICATE]}))
    try:
        await asyncio.wait_for(constructed.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        release.set()
        try:
            await asyncio.wait_for(closed.wait(), 10)
        except TimeoutError:
            pytest.fail("cancelled construction leaked its client")
        assert leases[0].client.is_closed
        assert not requests
    finally:
        release.set()
        task.cancel()
        try:
            await asyncio.wait_for(task, 10)
        except asyncio.CancelledError:
            pass
        for lease in leases:
            await lease.aclose()


@pytest.fixture
def expired_credential(fake_server, tmp_path):
    account = AccountId("codex", "selected")
    disk = AccountCredentials(AccountStore(tmp_path), account, CodexCredentialDriver())
    disk.save(OAuthTokens(_TOKEN, "fake-refresh", time.time() - 1))
    return disk


async def test_refresh_owner_does_not_log_private_errors(fake_server, expired_credential, caplog):
    requests, reply = fake_server
    caplog.set_level(logging.INFO, logger="zeta.accounts.home")

    async def handle(_request):
        raise RuntimeError(f"refresh diagnostic: {_TOKEN} {_INPUT}")

    reply["oauth"] = handle
    with pytest.raises(CodexAuthError, match="Could not load the Codex OAuth credential") as caught:
        await decisions.decide({"input": _INPUT, "questions": [_PREDICATE]})
    _assert_private(caught.value, caplog.text)
    assert not requests


async def test_cancelled_decisions_publishes_the_owned_refresh(
    fake_server, expired_credential, tmp_path, monkeypatch,
):
    requests, reply = fake_server
    disk = expired_credential
    fresh_token = f"{_TOKEN}-rotated"
    grant_started = asyncio.Event()
    release_grant = asyncio.Event()
    cleanup_started = asyncio.Event()
    grants = []

    async def handle(request):
        assert str(request.url) == CODEX_TOKEN_URL
        grants.append(request)
        if len(grants) > 1:
            # The first grant already rotated the old refresh token.
            return httpx.Response(400, json={"error": "invalid_grant"})
        grant_started.set()
        await asyncio.wait_for(release_grant.wait(), 10)
        return httpx.Response(200, json={
            "access_token": fresh_token, "refresh_token": "rotated-refresh", "expires_in": 3600,
        })

    reply["oauth"] = handle
    opened = []
    closed = []
    clients_closed = []
    open_home = AccountHomes.open
    close_homes = AccountHomes.close
    close_lease = HTTPClientLease.aclose

    def track_open(owner, path):
        bound = open_home(owner, path)
        opened.append((owner, bound))
        return bound

    async def track_close(owner):
        cleanup_started.set()
        await close_homes(owner)
        closed.append(owner)

    async def track_client_close(lease, *args, **kwargs):
        cleanup_started.set()
        await close_lease(lease, *args, **kwargs)
        clients_closed.append(lease.client.is_closed)

    monkeypatch.setattr(AccountHomes, "open", track_open)
    monkeypatch.setattr(AccountHomes, "close", track_close)
    monkeypatch.setattr(HTTPClientLease, "aclose", track_client_close)
    fallback = AccountHomes()
    caller = asyncio.create_task(decisions.decide({"input": _INPUT, "questions": [_PREDICATE]}))
    waiter = None
    try:
        await asyncio.wait_for(grant_started.wait(), 10)
        # On the old route there is no owner to join. Still start a waiter on the same disk account.
        bound = opened[0][1] if opened else await asyncio.to_thread(open_home, fallback, tmp_path)
        credentials = await asyncio.to_thread(bound.credentials, "codex", disk.account)
        async with httpx.AsyncClient() as client:
            waiter = asyncio.create_task(credentials.access_token(client))
            # The active refresh slot is ready; let the waiter join it before closing the owner.
            await asyncio.sleep(0)
            caller.cancel()
            await asyncio.wait_for(cleanup_started.wait(), 10)
            release_grant.set()
            caller_result, waiter_result = await asyncio.wait_for(
                asyncio.gather(caller, waiter, return_exceptions=True), 10
            )
        assert len(grants) == 1, "cancelling Decisions lost the first grant and triggered a second"
        assert isinstance(caller_result, asyncio.CancelledError)
        assert waiter_result == fresh_token
        tokens = await asyncio.wait_for(asyncio.to_thread(disk.read), 10)
        assert tokens is not None and tokens.is_valid()
        assert (tokens.access_token, tokens.refresh_token) == (fresh_token, "rotated-refresh")
        assert closed == [opened[0][0]]
        assert clients_closed == [True]
        assert not requests
    finally:
        release_grant.set()
        caller.cancel()
        await asyncio.wait_for(asyncio.gather(caller, return_exceptions=True), 10)
        if waiter is not None:
            waiter.cancel()
            await asyncio.wait_for(asyncio.gather(waiter, return_exceptions=True), 10)
        await fallback.close()
