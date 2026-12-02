"""Text Decisions calls using the selected Codex account, independent of Responses."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import httpx

from .accounts import AccountId
from .codex import CodexAuthError, CodexHTTPError, CodexLoginRequiredError
from .core.http_privacy import private_http_io
from .providers.factory import credential_store
from .providers.transport import HTTPClientLease, retry_after_seconds

_URL = "https://api.openai.com/v1/decisions"
_MODEL = "gpt-6-luna"
_MAX_FIELD_LENGTH = 1_048_576


class _Question(TypedDict):
    instructions: str
    name: NotRequired[str]


class PredicateQuestion(_Question):
    type: Literal["predicate"]


class _Choice(TypedDict):
    value: str | bool
    description: NotRequired[str]


class ChoiceQuestion(_Question):
    type: Literal["choice"]
    choices: list[_Choice]


class _Level(TypedDict):
    label: str
    description: NotRequired[str]


class ScoreQuestion(_Question):
    type: Literal["score"]
    levels: list[_Level]


type Question = PredicateQuestion | ChoiceQuestion | ScoreQuestion


class DecisionsRequest(TypedDict):
    input: str
    questions: list[Question]


class _Answer(TypedDict):
    name: str | None


class PredicateAnswer(_Answer):
    type: Literal["predicate"]
    probability: float


class _ChoiceProbability(TypedDict):
    value: str | bool
    probability: float


class ChoiceAnswer(_Answer):
    type: Literal["choice"]
    choice: str | bool
    confidence: float
    probabilities: list[_ChoiceProbability]


class _ScoreProbability(TypedDict):
    value: int
    label: str
    probability: float


class ScoreAnswer(_Answer):
    type: Literal["score"]
    score: float
    confidence: float
    probabilities: list[_ScoreProbability]


class RefusalAnswer(_Answer):
    type: Literal["refusal"]


type Answer = PredicateAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer


class _InputUsage(TypedDict):
    cached_tokens: int
    cache_write_tokens: int


class _OutputUsage(TypedDict):
    reasoning_tokens: int


class _Usage(TypedDict):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_tokens_details: _InputUsage
    output_tokens_details: _OutputUsage


class DecisionsResponse(TypedDict):
    answers: list[Answer]
    model: str
    usage: _Usage


class DecisionsOAuthClosedError(CodexAuthError):
    """The Decisions endpoint rejected this account's Codex OAuth credential."""

    code = "decisions_oauth_closed"


def _text(value: object, limit: int = _MAX_FIELD_LENGTH) -> bool:
    return type(value) is str and len(value) <= limit


def _choice_value(value: object) -> bool:
    return type(value) is bool or _text(value)


def _encode(request: DecisionsRequest) -> bytes:
    if (
        type(request) is not dict
        or request.keys() != {"input", "questions"}
        or not _text(request["input"], 10_485_760)
    ):
        raise ValueError("Decisions requires a text input and questions.")
    questions = request["questions"]
    if type(questions) is not list or not 1 <= len(questions) <= 400:
        raise ValueError("Decisions requires 1–400 questions.")
    for question in questions:
        if (
            type(question) is not dict
            or not _text(question.get("instructions"))
            or ("name" in question and not _text(question["name"]))
        ):
            raise ValueError("Invalid Decisions question.")
        kind = question.get("type")
        allowed = {"type", "name", "instructions"}
        if type(kind) is not str:
            raise ValueError("Unknown Decisions question type.")
        if kind == "choice":
            allowed.add("choices")
            choices = question.get("choices")
            if type(choices) is not list or not 2 <= len(choices) <= 255:
                raise ValueError("A Decisions choice question requires 2–255 choices.")
            for option in choices:
                if (
                    type(option) is not dict
                    or not option.keys() <= {"value", "description"}
                    or not _choice_value(option.get("value"))
                    or ("description" in option and not _text(option["description"]))
                ):
                    raise ValueError("Invalid Decisions choice.")
            if len({option["value"] for option in choices}) != len(choices):
                raise ValueError("Decisions choice values must be unique.")
        elif kind == "score":
            allowed.add("levels")
            levels = question.get("levels")
            if type(levels) is not list or not 2 <= len(levels) <= 10:
                raise ValueError("A Decisions score question requires 2–10 levels.")
            for level in levels:
                if (
                    type(level) is not dict
                    or not level.keys() <= {"label", "description"}
                    or not _text(level.get("label"))
                    or ("description" in level and not _text(level["description"]))
                ):
                    raise ValueError("Invalid Decisions score level.")
        elif kind != "predicate":
            raise ValueError("Unknown Decisions question type.")
        if not question.keys() <= allowed:
            raise ValueError("Invalid Decisions question fields.")
    try:
        return json.dumps(
            {"model": _MODEL, **request}, ensure_ascii=False, separators=(",", ":")
        ).encode()
    except UnicodeEncodeError:
        pass
    raise ValueError("Decisions text must be valid UTF-8.")


def _number(value: object, maximum: int) -> bool:
    return type(value) in (float, int) and 0 <= value <= maximum


def _valid_answer(answer: object, question: Question) -> bool:
    if type(answer) is not dict or "name" not in answer or answer["name"] != question.get("name"):
        return False
    kind = answer.get("type")
    if kind == "refusal":
        return True
    if kind != question["type"]:
        return False
    if kind == "predicate":
        return _number(answer.get("probability"), 1)
    entries = answer.get("probabilities")
    if (
        not _number(answer.get("confidence"), 1)
        or type(entries) is not list
        or any(type(row) is not dict or not _number(row.get("probability"), 1) for row in entries)
    ):
        return False
    if question["type"] == "choice":
        values = {option["value"] for option in question["choices"]}
        choice = answer.get("choice")
        return (
            _choice_value(choice)
            and choice in values
            and len(entries) == len(values)
            and all(_choice_value(row.get("value")) for row in entries)
            and {row["value"] for row in entries} == values
        )
    if question["type"] == "score":
        levels = question["levels"]
        return (
            _number(answer.get("score"), len(levels) - 1)
            and len(entries) == len(levels)
            and all(type(row.get("value")) is int for row in entries)
            and {row["value"]: row.get("label") for row in entries}
            == {index: level["label"] for index, level in enumerate(levels)}
        )
    return False


def _counts(value: object, *keys: str) -> bool:
    return type(value) is dict and all(
        type(value.get(key)) is int and 0 <= value[key] <= 2_147_483_647 for key in keys
    )


def _parse(body: bytes, questions: list[Question]) -> DecisionsResponse:
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        value = None
    if type(value) is dict and value.get("model") == _MODEL:
        usage = value.get("usage")
        answers = value.get("answers")
        if (
            _counts(usage, "input_tokens", "output_tokens", "total_tokens")
            and _counts(usage.get("input_tokens_details"), "cached_tokens", "cache_write_tokens")
            and _counts(usage.get("output_tokens_details"), "reasoning_tokens")
            and type(answers) is list
            and len(answers) == len(questions)
            and all(
                _valid_answer(answer, question)
                for answer, question in zip(answers, questions, strict=True)
            )
        ):
            return cast(DecisionsResponse, value)
    raise CodexHTTPError("Decisions returned an invalid response.")


async def decide(
    request: DecisionsRequest,
    *,
    home: str | Path | None = None,
    account: AccountId | None = None,
) -> DecisionsResponse:
    """Validate and send one text request; never retry or fall back to an API key."""
    payload = await asyncio.to_thread(_encode, request)
    lease = await asyncio.to_thread(HTTPClientLease, None, timeout=30.0)
    with private_http_io():
        try:
            async with lease.borrow("Decisions") as client:
                headers = await _auth_headers(lease, home, account)
                body = await _post(client, payload, headers)
        finally:
            await lease.aclose()
    return await asyncio.to_thread(_parse, body, request["questions"])


async def _auth_headers(
    lease: HTTPClientLease, home: str | Path | None, account: AccountId | None
) -> dict[str, str]:
    try:
        store = await asyncio.to_thread(credential_store, "codex", home=home, account=account)
        assert store is not None  # The factory always supplies credentials for Codex.
        token = await lease.turn_token(store.access_token)
        headers = store.auth_headers(token)
        return {
            "authorization": headers["authorization"],
            "chatgpt-account-id": headers["chatgpt-account-id"],
            "accept": "application/json",
            "content-type": "application/json",
        }
    except CodexLoginRequiredError:
        error = CodexLoginRequiredError("No Codex OAuth login is available; log in first.")
    except CodexHTTPError as exc:
        error = CodexHTTPError("Codex OAuth refresh failed.", retryable=exc.retryable)
    except Exception:  # noqa: BLE001 - never surface credential or transport exception detail
        error = CodexAuthError("Could not load the Codex OAuth credential for Decisions.")
    raise error


async def _post(client: httpx.AsyncClient, payload: bytes, headers: dict[str, str]) -> bytes:
    try:
        async with (
            asyncio.timeout(30),
            client.stream("POST", _URL, headers=headers, content=payload) as response,
        ):
            status = response.status_code
            if status in (401, 403):
                error = DecisionsOAuthClosedError(
                    "The Decisions OAuth path is closed for this Codex account.", status_code=status
                )
            elif not response.is_success:
                error = CodexHTTPError(
                    f"Decisions request failed (HTTP {status}).",
                    status_code=status,
                    retryable=status == 429 or 500 <= status <= 599,
                    retry_after=retry_after_seconds(response.headers),
                )
            else:
                return await response.aread()
    except (httpx.HTTPError, TimeoutError, ValueError):
        error = CodexHTTPError("Decisions request failed in transport.", retryable=True)
    raise error
