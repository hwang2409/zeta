"""OpenAI-compatible Chat Completions over the completion owner's HTTP lease."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..accounts.registry import AccountError
from ..accounts.static import StaticCredentials
from ..core.http_privacy import private_http_io
from ..models.catalog import OpenAIModelMetadata, OpenAIModelName
from ..protocol.types import (
    CompletionBackend,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolSchema,
    ToolUseContent,
)
from ..protocol.usage import normalize_usage
from .completion import (
    MAX_STALL_RETRIES,
    TRANSPORT_IDLE_SECONDS,
    CompletionControl,
    CompletionRun,
    IteratorProviderAttempt,
    TransportActivity,
    report_transport_activity,
)
from .completion import complete as own_completion
from .openai_errors import OpenAICompatError, response_error, upstream_error
from .openai_payload import REASONING_FIELDS, chat_payload, reasoning_metadata
from .transport import (
    HTTPClientLease,
    SSEEventAccumulator,
    cleanup_transport,
    close_transport_resources,
    sse_lines,
)


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise OpenAICompatError("OpenAI-compatible endpoint returned a non-object")
    return value


def _text(value: object) -> str:
    if value is None:
        return ""
    if type(value) is not str:
        raise OpenAICompatError("OpenAI-compatible endpoint returned invalid text")
    try:
        value.encode()
    except UnicodeError:
        raise OpenAICompatError("OpenAI-compatible endpoint returned invalid text") from None
    return value


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


@dataclass
class _ToolDelta:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)
    opaque: dict[str, Any] = field(default_factory=dict)

    def finish(self) -> ToolCall:
        if not self.name or not self.id:
            raise OpenAICompatError("OpenAI-compatible tool call has no id or name")
        try:
            args = json.loads("".join(self.arguments), object_pairs_hook=_strict_object)
            # Reject non-finite numbers (including overflow) and escaped lone surrogates.
            json.dumps(args, ensure_ascii=False, allow_nan=False).encode()
        except (ValueError, RecursionError):
            raise OpenAICompatError("OpenAI-compatible tool arguments are malformed JSON") from None
        if type(args) is not dict:
            raise OpenAICompatError("OpenAI-compatible tool arguments must be an object")
        return ToolCall(self.id, self.name, args)


def _collect_opaque(source: dict, target: dict) -> None:
    for key in REASONING_FIELDS:
        value = source.get(key)
        if value is None:
            continue
        if key == "reasoning_details":
            if type(value) is not list or any(type(item) is not dict for item in value):
                raise OpenAICompatError("OpenAI-compatible reasoning details are malformed")
            target.setdefault(key, []).extend(value)
        elif key in target and target[key] != value:
            raise OpenAICompatError("OpenAI-compatible reasoning signature changed within a turn")
        else:
            target[key] = value


@dataclass
class _ChatTurn:
    model: str
    scope: str
    text: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    calls: dict[int, _ToolDelta] = field(default_factory=dict)
    opaque: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = ""
    started: bool = False

    def feed(self, item: dict, *, streaming: bool) -> list[StreamEvent]:
        if item.get("error") is not None:
            raise upstream_error(item["error"])
        if item.get("usage") is not None:
            usage = _object(item["usage"])
            try:
                json.dumps(usage, allow_nan=False, ensure_ascii=False).encode()
            except (ValueError, RecursionError):
                raise OpenAICompatError("OpenAI-compatible endpoint returned invalid usage") from None
            self.usage.update(usage)
        choices = item.get("choices", [])
        if type(choices) is not list or len(choices) > 1:
            raise OpenAICompatError("OpenAI-compatible endpoint returned invalid choices")
        if not choices:
            return []
        choice = _object(choices[0])
        if choice.get("error") is not None:
            raise upstream_error(choice["error"])
        reason = _text(choice.get("finish_reason"))
        if reason in {"error", "content_filter"}:
            raise response_error(403) if reason == "content_filter" else upstream_error(None)
        delta = choice.get("delta" if streaming else "message")
        delta = _object(delta) if delta is not None else {}
        text, thinking, has_calls = self._consume_delta(delta, streaming=streaming)
        if reason:
            self.finish_reason = reason
        if text or thinking or has_calls or reason:
            report_transport_activity(TransportActivity.MODEL_PROGRESS)
        events = []
        if not self.started:
            self.started = True
            events.append(StreamEvent(StreamEventType.MESSAGE_START, data={"model": self.model}))
        if thinking:
            self.thinking.append(thinking)
            events.append(StreamEvent(StreamEventType.MESSAGE_UPDATE, content=ThinkingContent(thinking)))
        if text:
            self.text.append(text)
            events.append(StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=text))
        return events

    def _consume_delta(self, delta: dict, *, streaming: bool) -> tuple[str, str, bool]:
        text = _text(delta.get("content"))
        thinking = _text(delta.get("reasoning")) or _text(delta.get("reasoning_content"))
        _collect_opaque(delta, self.opaque)
        calls = delta.get("tool_calls")
        if calls is not None:
            if type(calls) is not list:
                raise OpenAICompatError("OpenAI-compatible tool calls must be an array")
            for position, raw in enumerate(calls):
                raw = _object(raw)
                index = raw.get("index") if streaming else position
                if type(index) is not int or index < 0 or raw.get("type") not in (None, "function"):
                    raise OpenAICompatError("OpenAI-compatible tool call is malformed")
                call = self.calls.setdefault(index, _ToolDelta())
                call.id += _text(raw.get("id"))
                function = raw.get("function")
                if function is not None:
                    function = _object(function)
                    call.name += _text(function.get("name"))
                    args = _text(function.get("arguments"))
                    if args:
                        call.arguments.append(args)
                _collect_opaque(raw, call.opaque)
        if any(key in delta for key in REASONING_FIELDS) or calls:
            reasoning_metadata(self.scope, self.opaque, {
                str(i): call.opaque for i, call in self.calls.items() if call.opaque
            })
        return text, thinking, bool(calls)

    def end(self) -> list[StreamEvent]:
        calls = [(delta.finish(), delta.opaque) for _, delta in sorted(self.calls.items())]
        if len({call.id for call, _ in calls}) != len(calls):
            raise OpenAICompatError("OpenAI-compatible endpoint returned duplicate tool call ids")
        if not calls and self.finish_reason in {"tool_calls", "function_call"}:
            raise OpenAICompatError("OpenAI-compatible endpoint did not return completed tool calls")
        metadata = reasoning_metadata(self.scope, self.opaque, {
            call.id: opaque for call, opaque in calls if opaque
        })
        content = [ThinkingContent("".join(self.thinking))] if self.thinking else []
        if self.text:
            content.append(TextContent("".join(self.text)))
        content.extend(ToolUseContent(call) for call, _ in calls)
        return [
            *(StreamEvent(StreamEventType.MESSAGE_UPDATE, tool_call=call) for call, _ in calls),
            StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, content, metadata=metadata),
                data={"usage": normalize_usage(self.usage), "stop_reason": (
                    "max_tokens" if self.finish_reason == "length" else "tool_use" if calls else "end_turn"
                )},
            ),
        ]


class OpenAICompatBackend(CompletionBackend):
    provider = "openai"

    def __init__(
        self, *, model: str, base_url: str, capabilities: OpenAIModelMetadata,
        client: httpx.AsyncClient | None = None, credential: StaticCredentials | None = None,
        stall_seconds: float = TRANSPORT_IDLE_SECONDS, stall_retries: int = MAX_STALL_RETRIES,
    ) -> None:
        name = OpenAIModelName.parse(model)
        if stall_seconds <= 0 or stall_retries < 0:
            raise ValueError("OpenAI-compatible stall seconds must be positive and retries nonnegative")
        self.model, self.remote_model = model, name.remote_id
        self.capabilities = capabilities
        self._credential = credential
        self.model_context_window = capabilities.window
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        # Exact remote id is the only proven model family identity in a generic catalog.
        self._scope = hashlib.sha256(f"{self.provider}\0{model}\0{self.url}".encode()).hexdigest()
        self.stall_seconds, self.stall_retries = stall_seconds, stall_retries
        self._timeout = httpx.Timeout(None, connect=10.0, write=10.0, pool=10.0)
        self._lease = HTTPClientLease(client, timeout=self._timeout, trust_env=False)

    @property
    def connection_setup_count(self) -> int:
        return self._lease.connection_setup_count

    def retire(self) -> None:
        self._lease.retire()

    async def aclose(self, *, report_failure=None):
        self._lease.start_close()
        return await close_transport_resources(self._lease.aclose(report_failure), report_failure=report_failure)

    def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema], *, control: CompletionControl,
    ) -> CompletionRun:
        return own_completion(
            self, messages, tool_schemas, control=control,
            transport_idle=self.stall_seconds, max_stall_retries=self.stall_retries,
        )

    def create_attempt(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema], token: str | None = None,
    ) -> IteratorProviderAttempt:
        return IteratorProviderAttempt(self._complete_once(messages, tool_schemas))

    async def _complete_once(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        payload = chat_payload(messages, tool_schemas, model=self.remote_model, capabilities=self.capabilities, scope=self._scope)
        turn = _ChatTurn(self.model, self._scope)
        key = None
        if self._credential is not None:
            try:
                key = await self._credential.access_token()
            except (AccountError, OSError):
                raise OpenAICompatError(str(self._credential.login_required_error()), code="auth_error") from None
        async with self._lease.borrow("openai completion") as client:
            context = client.stream(
                "POST", self.url, json=payload, timeout=self._timeout, follow_redirects=False,
                headers={"Authorization": f"Bearer {key}"} if key is not None else None,
            )
            entered = False
            primary = None
            try:
                with private_http_io():
                    response = await context.__aenter__()
                entered = True
                if not response.is_success:
                    # Status and Retry-After suffice. Never read the untrusted error body.
                    raise response_error(response.status_code, headers=response.headers)
                if payload.get("stream"):
                    async for item in self._frames(response):
                        for event in turn.feed(item, streaming=True):
                            yield event
                else:
                    try:
                        raw = await response.aread()
                        item = _object(json.loads(raw))
                    except (ValueError, RecursionError):
                        raise OpenAICompatError("OpenAI-compatible endpoint returned invalid JSON") from None
                    for event in turn.feed(item, streaming=False):
                        yield event
            except OpenAICompatError as exc:
                primary = exc
                if exc.status_code == 401 and self._credential is not None and key is not None:
                    try:
                        await asyncio.to_thread(self._credential.reject, key)
                    except (AccountError, OSError, ValueError):
                        # Preserve the terminal auth error even when its local status cannot be saved.
                        pass
                    primary = OpenAICompatError(
                        str(self._credential.login_required_error()), code="auth_error", status_code=401,
                    )
            except httpx.TimeoutException:
                primary = OpenAICompatError("OpenAI-compatible request timed out", code="timeout", retryable=True)
            except httpx.HTTPError:
                primary = OpenAICompatError("OpenAI-compatible connection failed", code="transport_error", retryable=True)
            except BaseException as exc:  # noqa: BLE001 - cleanup preserves control exceptions
                primary = exc
            finally:
                primary = await cleanup_transport(
                    stream_context=context, entered=entered, client=client, owns_client=False,
                    primary_exception=primary, http_error_type=OpenAICompatError, provider=self.provider,
                )
                if primary is not None:
                    raise primary from None
        if turn.started and turn.finish_reason:
            for event in turn.end():
                yield event

    @staticmethod
    async def _frames(response: httpx.Response) -> AsyncIterator[dict]:
        frames = SSEEventAccumulator("OpenAI-compatible endpoint", OpenAICompatError)
        try:
            async for line in sse_lines(response):
                frame = frames.feed(line)
                if frame is None:
                    continue
                event, item = frame
                if item == {"type": "done"}:
                    return
                if event == "error" or item.get("type") == "error":
                    raise upstream_error(item.get("error", item))
                yield item
            frame = frames.finish()
        except (json.JSONDecodeError, RecursionError, ValueError):
            raise OpenAICompatError("OpenAI-compatible endpoint returned invalid SSE JSON") from None
        if frame is not None:
            event, item = frame
            if event == "error" or item.get("type") == "error":
                raise upstream_error(item.get("error", item))
            if item != {"type": "done"}:
                yield item
