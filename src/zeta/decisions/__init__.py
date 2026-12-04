"""Decisions calls using the selected Codex account, independent of Responses."""

from __future__ import annotations

import asyncio
import json
import math
import re
from functools import partial
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import httpx
import orjson

from ..accounts import AccountId
from ..accounts.home import AccountHomes
from ..codex import CodexAuthError, CodexHTTPError, CodexLoginRequiredError
from ..core.http_privacy import private_http_io
from ..core.session import account_home
from ..core.thread_call import run_owned_thread_call
from ..protocol import _fast_json as fast_json
from ..providers.factory import credential_store
from ..providers.transport import HTTPClientLease, retry_after_seconds
from ..runtime._async_close import merge_exception, report_loop_cleanup_failure
from ..runtime.cleanup import CloseOnce

_URL = "https://api.openai.com/v1/decisions"
_MODEL = "gpt-6-luna"
_MAX_FIELD_LENGTH = 1_048_576
_MAX_INPUT_TEXT = 10_485_760
_MAX_PARTS = 16_384


type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]


class InputText(TypedDict):
    type: Literal["input_text"]
    text: str


class InputImage(TypedDict):
    type: Literal["input_image"]
    image_url: str
    detail: NotRequired[Literal["low", "high", "auto", "original"] | None]


class InputJSON(TypedDict):
    type: Literal["input_json"]
    data: dict[str, JSONValue] | list[dict[str, JSONValue]]


type InputPart = InputText | InputImage | InputJSON


class OutputText(TypedDict):
    type: Literal["output_text"]
    text: str


class RefusalPart(TypedDict):
    type: Literal["refusal"]
    refusal: str


class _Message(TypedDict):
    type: NotRequired[Literal["message"]]


class UserMessage(_Message):
    role: Literal["user"]
    content: str | list[InputPart]


class InstructionMessage(_Message):
    role: Literal["developer", "system"]
    content: str | list[InputText]


class AssistantMessage(_Message):
    role: Literal["assistant"]
    content: str | list[OutputText | RefusalPart]
    phase: NotRequired[Literal["commentary", "final_answer"] | None]


class _ToolItem(TypedDict):
    call_id: str
    id: NotRequired[str | None]
    status: NotRequired[Literal["in_progress", "completed", "incomplete"] | None]


class _ToolCall(_ToolItem):
    name: str
    namespace: NotRequired[str | None]


class FunctionCall(_ToolCall):
    type: Literal["function_call"]
    arguments: str


class CustomToolCall(_ToolCall):
    type: Literal["custom_tool_call"]
    input: str


class ToolOutput(_ToolItem):
    type: Literal["function_call_output", "custom_tool_call_output"]
    output: str | list[InputText | InputImage]


type InputItem = (
    UserMessage | InstructionMessage | AssistantMessage | FunctionCall | CustomToolCall | ToolOutput
)


class _Question(TypedDict):
    instructions: str | list[InputPart]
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
    input: str | list[InputItem]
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


def _array(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is list and minimum <= len(value) <= maximum


def _compact_json(value: object) -> bytes:
    try:
        return orjson.dumps(value)
    except TypeError:
        return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


_JSON_SCALARS = (bool, int, str)


def _valid_json_tree(root: object) -> bool:
    count = 0
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        value, depth = stack.pop()
        count += 1
        if count > 10_000:
            return False
        t = type(value)
        if t is dict:
            if depth == 32:
                return False
            next_depth = depth + 1
            for k, v in value.items():
                if type(k) is not str:
                    return False
                stack.append((v, next_depth))
        elif t is list:
            if depth == 32:
                return False
            next_depth = depth + 1
            for v in value:
                stack.append((v, next_depth))
        elif value is None or t in _JSON_SCALARS:
            continue
        elif t is float:
            if not math.isfinite(value):
                return False
        else:
            return False
    return True


def _valid_json_part(data: object) -> bool:
    if type(data) is not dict and not (
        _array(data, 0, 9_999) and all(type(item) is dict for item in data)
    ):
        return False
    if not _valid_json_tree(data):
        return False
    try:
        return len(_compact_json(data)) <= 256 * 1024
    except (ValueError, UnicodeEncodeError):
        return False


_INPUT_PARTS = ("input_text", "input_image", "input_json")
_TEXT_PART_FIELDS = frozenset({"type", "text"})
_REFUSAL_PART_FIELDS = frozenset({"type", "refusal"})
_JSON_PART_FIELDS = frozenset({"type", "data"})
_IMAGE_PART_FIELDS = frozenset({"type", "image_url", "detail"})


def _valid_part(part: object, kinds: tuple[str, ...]) -> bool:
    if type(part) is not dict:
        return False
    kind = part.get("type")
    if kind not in kinds:
        return False
    if kind == "input_text" or kind == "output_text":
        return part.keys() == _TEXT_PART_FIELDS and _text(part["text"], _MAX_INPUT_TEXT)
    if kind == "refusal":
        return part.keys() == _REFUSAL_PART_FIELDS and _text(part["refusal"], _MAX_INPUT_TEXT)
    if kind == "input_json":
        return part.keys() == _JSON_PART_FIELDS and _valid_json_part(part["data"])
    if kind == "input_image":
        return _valid_image(part)
    return False


def _valid_image(part: dict) -> bool:
    url = part.get("image_url")
    return (
        part.keys() <= _IMAGE_PART_FIELDS
        and _text(url, 1_073_741_824)
        and url.startswith(("data:", "http://", "https://"))
        and part.get("detail") in (None, "low", "high", "auto", "original")
    )


def _valid_content(
    value: object, kinds: tuple[str, ...], *, text_limit: int = _MAX_INPUT_TEXT, min_parts: int = 0
) -> bool:
    return _text(value, text_limit) or (
        _array(value, min_parts, _MAX_PARTS) and all(_valid_part(part, kinds) for part in value)
    )


_MESSAGE_PARTS = {
    "user": _INPUT_PARTS,
    "developer": ("input_text",),
    "system": ("input_text",),
    "assistant": ("output_text", "refusal"),
}


_MESSAGE_FIELDS = frozenset({"type", "role", "content"})
_ASSISTANT_MESSAGE_FIELDS = frozenset({"type", "role", "content", "phase"})


def _valid_message(item: dict) -> bool:
    role = item.get("role")
    kinds = _MESSAGE_PARTS.get(role) if type(role) is str else None
    fields = _ASSISTANT_MESSAGE_FIELDS if role == "assistant" else _MESSAGE_FIELDS
    return (
        kinds is not None
        and item.keys() <= fields
        and item.get("phase") in (None, "commentary", "final_answer")
        and _valid_content(item.get("content"), kinds)
    )


_CALL_FIELDS = frozenset({"type", "call_id", "id", "status"})
_FUNCTION_CALL_FIELDS = _CALL_FIELDS | {"name", "namespace", "arguments"}
_CUSTOM_TOOL_CALL_FIELDS = _CALL_FIELDS | {"name", "namespace", "input"}
_CALL_OUTPUT_FIELDS = _CALL_FIELDS | {"output"}
_FUNCTION_NAME_RE = re.compile(r"[a-zA-Z0-9_.-]+")
_IDENTIFIER_RE = re.compile(r"[a-zA-Z0-9_-]+")
_CALL_OUTPUT_TYPES = {
    "function_call_output": "function_call",
    "custom_tool_call_output": "custom_tool_call",
}


def _optional_text(value: object) -> bool:
    return value is None or _text(value)


def _valid_tool_item(item: dict) -> bool:
    call_id = item.get("call_id")
    return (
        _text(call_id, 64)
        and bool(call_id)
        and _optional_text(item.get("id"))
        and item.get("status") in (None, "in_progress", "completed", "incomplete")
    )


def _identifier(value: object, limit: int, pattern: re.Pattern[str]) -> bool:
    return _text(value, limit) and pattern.fullmatch(value) is not None


def _valid_call(item: dict, kind: str) -> bool:
    function = kind == "function_call"
    field = "arguments" if function else "input"
    fields = _FUNCTION_CALL_FIELDS if function else _CUSTOM_TOOL_CALL_FIELDS
    limit = 128 if function else 64
    namespace = item.get("namespace")
    return (
        item.keys() <= fields
        and _text(item.get(field))
        and _identifier(item.get("name"), limit, _FUNCTION_NAME_RE if function else _IDENTIFIER_RE)
        and (namespace is None or _identifier(namespace, limit, _IDENTIFIER_RE))
    )


def _valid_output(item: dict, calls: set[tuple[str, str]], call_kind: str) -> bool:
    return (
        item.keys() <= _CALL_OUTPUT_FIELDS
        and (call_kind, item["call_id"]) in calls
        and _valid_content(item.get("output"), ("input_text", "input_image"))
    )


def _valid_input_item(item: object, calls: set[tuple[str, str]]) -> bool:
    if type(item) is not dict:
        return False
    kind = item.get("type", "message")
    if kind == "message":
        return _valid_message(item)
    if type(kind) is not str or not _valid_tool_item(item):
        return False
    if kind in _CALL_OUTPUT_TYPES:
        return _valid_output(item, calls, _CALL_OUTPUT_TYPES[kind])
    if kind in ("function_call", "custom_tool_call") and _valid_call(item, kind):
        calls.add((kind, item["call_id"]))
        return True
    return False


def _valid_input(value: object) -> bool:
    calls: set[tuple[str, str]] = set()
    return _text(value, _MAX_INPUT_TEXT) or (
        _array(value, 0, 131_072) and all(_valid_input_item(item, calls) for item in value)
    )


_QUESTION_FIELDS = frozenset({"type", "name", "instructions"})
_CHOICE_QUESTION_FIELDS = _QUESTION_FIELDS | {"choices"}
_SCORE_QUESTION_FIELDS = _QUESTION_FIELDS | {"levels"}
_CHOICE_OPTION_FIELDS = frozenset({"value", "description"})
_SCORE_OPTION_FIELDS = frozenset({"label", "description"})
_REQUEST_FIELDS = frozenset({"input", "questions"})


def _validate_predicate(question: dict) -> None:
    if not question.keys() <= _QUESTION_FIELDS:
        raise ValueError("Invalid Decisions predicate fields.")


def _valid_option(option: object, fields: frozenset[str]) -> bool:
    return (
        type(option) is dict
        and option.keys() <= fields
        and ("description" not in option or _text(option["description"]))
    )


def _validate_choice(question: dict) -> None:
    choices = question.get("choices")
    if not _array(choices, 2, 255):
        raise ValueError("A Decisions choice question requires 2–255 choices.")
    if not question.keys() <= _CHOICE_QUESTION_FIELDS or not all(
        _valid_option(option, _CHOICE_OPTION_FIELDS) and _choice_value(option.get("value"))
        for option in choices
    ):
        raise ValueError("Invalid Decisions choice.")
    if len({option["value"] for option in choices}) != len(choices):
        raise ValueError("Decisions choice values must be unique.")


def _validate_score(question: dict) -> None:
    levels = question.get("levels")
    if not _array(levels, 2, 10):
        raise ValueError("A Decisions score question requires 2–10 levels.")
    if not question.keys() <= _SCORE_QUESTION_FIELDS or not all(
        _valid_option(level, _SCORE_OPTION_FIELDS) and _text(level.get("label")) for level in levels
    ):
        raise ValueError("Invalid Decisions score level.")


_QUESTION_VALIDATORS = {
    "predicate": _validate_predicate,
    "choice": _validate_choice,
    "score": _validate_score,
}


def _validate_question(question: object) -> None:
    if (
        type(question) is not dict
        or not _valid_content(
            question.get("instructions"), _INPUT_PARTS, text_limit=_MAX_FIELD_LENGTH, min_parts=1
        )
        or ("name" in question and not _text(question["name"]))
    ):
        raise ValueError("Invalid Decisions question.")
    kind = question.get("type")
    if type(kind) is not str or kind not in _QUESTION_VALIDATORS:
        raise ValueError("Unknown Decisions question type.")
    _QUESTION_VALIDATORS[kind](question)


def _encode(request: DecisionsRequest) -> bytes:
    if type(request) is not dict or request.keys() != _REQUEST_FIELDS:
        raise ValueError("Decisions requires input and questions.")
    if not _valid_input(request["input"]):
        raise ValueError("Invalid Decisions input.")
    questions = request["questions"]
    if not _array(questions, 1, 400):
        raise ValueError("Decisions requires 1–400 questions.")
    for question in questions:
        _validate_question(question)
    try:
        return _compact_json({"model": _MODEL, **request})
    except UnicodeEncodeError:
        pass
    raise ValueError("Decisions text must be valid UTF-8.")


def _number(value: object, maximum: int) -> bool:
    return type(value) in (float, int) and 0 <= value <= maximum


def _valid_predicate_answer(answer: dict, _question: Question) -> bool:
    return _number(answer.get("probability"), 1)


def _valid_refusal_answer(_answer: dict, _question: Question) -> bool:
    return True


def _probabilities(answer: dict, count: int) -> list[dict] | None:
    entries = answer.get("probabilities")
    if (
        _number(answer.get("confidence"), 1)
        and _array(entries, count, count)
        and all(type(row) is dict and _number(row.get("probability"), 1) for row in entries)
    ):
        return entries
    return None


def _valid_choice_answer(answer: dict, question: Question) -> bool:
    values = {option["value"] for option in cast(ChoiceQuestion, question)["choices"]}
    choice = answer.get("choice")
    entries = _probabilities(answer, len(values))
    return (
        entries is not None
        and _choice_value(choice)
        and choice in values
        and all(_choice_value(row.get("value")) for row in entries)
        and {row["value"] for row in entries} == values
    )


def _valid_score_answer(answer: dict, question: Question) -> bool:
    levels = cast(ScoreQuestion, question)["levels"]
    entries = _probabilities(answer, len(levels))
    return (
        entries is not None
        and _number(answer.get("score"), len(levels) - 1)
        and all(type(row.get("value")) is int for row in entries)
        and {row["value"]: row.get("label") for row in entries}
        == {index: level["label"] for index, level in enumerate(levels)}
    )


_ANSWER_VALIDATORS = {
    "predicate": _valid_predicate_answer,
    "choice": _valid_choice_answer,
    "score": _valid_score_answer,
    "refusal": _valid_refusal_answer,
}


def _valid_answer(answer: object, question: Question) -> bool:
    if type(answer) is not dict or "name" not in answer or answer["name"] != question.get("name"):
        return False
    kind = answer.get("type")
    return kind in (question["type"], "refusal") and _ANSWER_VALIDATORS[kind](answer, question)


def _documented_answer(answer: dict) -> Answer:
    name = answer["name"]
    match answer["type"]:
        case "predicate":
            return {"type": "predicate", "name": name, "probability": answer["probability"]}
        case "choice":
            return {
                "type": "choice",
                "name": name,
                "choice": answer["choice"],
                "confidence": answer["confidence"],
                "probabilities": [
                    {"value": row["value"], "probability": row["probability"]}
                    for row in answer["probabilities"]
                ],
            }
        case "score":
            return {
                "type": "score",
                "name": name,
                "score": answer["score"],
                "confidence": answer["confidence"],
                "probabilities": [
                    {"value": row["value"], "label": row["label"], "probability": row["probability"]}
                    for row in answer["probabilities"]
                ],
            }
        case _:
            return {"type": "refusal", "name": name}


def _counts(value: object, *keys: str) -> bool:
    return type(value) is dict and all(
        type(value.get(key)) is int and 0 <= value[key] <= 2_147_483_647 for key in keys
    )


def _parse(body: bytes, questions: list[Question]) -> DecisionsResponse:
    try:
        value = fast_json.loads(body)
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
            input_details = usage["input_tokens_details"]
            return {
                "model": value["model"],
                "answers": [_documented_answer(answer) for answer in answers],
                "usage": {
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "input_tokens_details": {
                        "cached_tokens": input_details["cached_tokens"],
                        "cache_write_tokens": input_details["cache_write_tokens"],
                    },
                    "output_tokens_details": {
                        "reasoning_tokens": usage["output_tokens_details"]["reasoning_tokens"],
                    },
                },
            }
    raise CodexHTTPError("Decisions returned an invalid response.")


async def decide(
    request: DecisionsRequest,
    *,
    home: str | Path | None = None,
    account: AccountId | None = None,
) -> DecisionsResponse:
    """Validate and send one request; never retry or fall back to an API key."""
    payload = await asyncio.to_thread(_encode, request)
    loop = asyncio.get_running_loop()
    # The handoff callback may run on the worker; the lease closes on the loop.
    lease = await run_owned_thread_call(
        partial(HTTPClientLease, None, timeout=30.0),
        close_on_cancel=lambda abandoned: loop.call_soon_threadsafe(abandoned.start_close),
        close_is_thread_safe=True,
    )
    homes = AccountHomes()

    async def close() -> None:
        try:
            await homes.close()
        finally:
            await lease.aclose()

    # Lifecycle refresh tasks also log failures; keep their raw detail private.
    with private_http_io("zeta.accounts.home"):
        primary = cleanup = None
        try:
            async with lease.borrow("Decisions") as client:
                headers = await _auth_headers(lease, homes, home, account)
                body = await _post(client, payload, headers)
            return await asyncio.to_thread(_parse, body, request["questions"])
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                await CloseOnce(
                    close(),
                    lambda error: report_loop_cleanup_failure(error, stage="decisions_close", index=0),
                ).wait(finish_before_cancel=True)
            except BaseException as exc:  # noqa: BLE001 - preserve control exceptions
                cleanup = (
                    CodexHTTPError("Decisions could not close its HTTP client.")
                    if isinstance(exc, Exception)
                    else exc
                )
            if cleanup is not None and merge_exception(primary, cleanup) is cleanup:
                raise cleanup


async def _auth_headers(
    lease: HTTPClientLease, homes: AccountHomes, home: str | Path | None, account: AccountId | None
) -> dict[str, str]:
    try:
        def credentials():
            return credential_store(
                "codex", account=account, account_runtime=homes.open(account_home(home))
            )

        store = await asyncio.to_thread(credentials)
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
