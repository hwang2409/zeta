import base64
import json
import logging
import time
import traceback

import httpx
import pytest

from zeta import decisions
from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.codex import CodexCredentialDriver, CodexHTTPError
from zeta.oauth import OAuthTokens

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

    def handle(request):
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
        ({"input": [_INPUT], "questions": [_PREDICATE]}, "text input"),
        ({"input": _INPUT, "questions": [_PREDICATE], "model": _INPUT}, "text input"),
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


async def test_request_accepts_documented_upper_limits(fake_server):
    requests, reply = fake_server
    questions = [
        {**_CHOICE, "choices": [{"value": str(i)} for i in range(255)]},
        {**_SCORE, "levels": [{"label": str(i)} for i in range(10)]},
        *([_PREDICATE] * 398),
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
    reply["body"] = json.dumps(_result(answers)).encode()
    result = await decisions.decide({"input": _INPUT, "questions": questions})
    assert result == _result(answers)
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
