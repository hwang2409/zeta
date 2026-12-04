"""Ollama /api/chat streaming backend (text and tool calls only)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from zeta.protocol._fast_json import loads as fast_json_loads

from ..core.slash import DEFAULT_OLLAMA_TOKEN_BUDGET, context_window
from ..protocol.tool_batches import complete_tool_batches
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
from .completion import (
    MAX_STALL_RETRIES,
    TRANSPORT_IDLE_SECONDS,
    CompletionControl,
    CompletionRun,
    IteratorProviderAttempt,
    ProviderAttempt,
    TransportActivity,
    report_transport_activity,
)
from .completion import (
    complete as own_completion,
)
from .payload_common import (
    HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER,
    is_harness_notification,
    provider_messages,
)
from .transport import (
    HTTPClientLease,
    cleanup_transport,
    close_transport_resources,
    retry_after_seconds,
)
from .usage import normalize_usage

OLLAMA_API_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
OLLAMA_SHOW_TIMEOUT_SECONDS = 2.0
OLLAMA_MAX_STREAM_LINE_BYTES = 1024 * 1024
_OLLAMA_USAGE_FIELDS = (
    ("prompt_eval_count", "prompt_tokens"),
    ("eval_count", "completion_tokens"),
    ("prompt_eval_cached_count", "prompt_tokens_details"),
)


class OllamaError(RuntimeError):
    """A malformed or failed Ollama request/stream."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable


async def _bounded_stream_lines(response: httpx.Response) -> AsyncIterator[bytes]:
    buffer = bytearray()
    chunks = response.aiter_bytes()
    async for chunk in chunks:
        report_transport_activity()
        chunk_len = len(chunk)
        start = 0
        mv: memoryview | None = None
        while start < chunk_len:
            newline = chunk.find(b"\n", start)
            if not buffer and newline >= 0:
                if newline - start > OLLAMA_MAX_STREAM_LINE_BYTES:
                    raise OllamaError(
                        "Ollama stream line exceeded "
                        f"{OLLAMA_MAX_STREAM_LINE_BYTES} bytes"
                    )
                yield chunk[start:newline]
                start = newline + 1
                continue
            end = chunk_len if newline < 0 else newline
            if len(buffer) + end - start > OLLAMA_MAX_STREAM_LINE_BYTES:
                raise OllamaError(
                    "Ollama stream line exceeded "
                    f"{OLLAMA_MAX_STREAM_LINE_BYTES} bytes"
                )
            if mv is None:
                mv = memoryview(chunk)
            buffer.extend(mv[start:end])
            if newline < 0:
                break
            yield bytes(buffer)
            buffer.clear()
            start = newline + 1
    if buffer:
        yield bytes(buffer)


def _content(message: Message) -> str:
    # Ollama reasoning is display-only: it has no portable signature and must
    # never be sent back as prompt content on a follow-up turn.
    parts: list[str] = []
    for block in message.content:
        block_type = type(block)
        if block_type is TextContent:
            parts.append(block.text)
        elif block_type is ThinkingContent or block_type is ToolUseContent:
            continue
        elif isinstance(block, TextContent):
            parts.append(block.text)
        elif not isinstance(block, (ThinkingContent, ToolUseContent)):
            raise OllamaError(
                "Ollama provider supports text only; images/reasoning are unsupported"
            )
    return "".join(parts)


def _messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    messages = provider_messages(complete_tool_batches(messages))
    result: list[dict[str, Any]] = []
    prior_calls: dict[str, ToolCall] = {}
    for message in messages:
        role = message.role
        if role is MessageRole.SYSTEM:
            content = _content(message)
            if is_harness_notification(message):
                content = f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{content}"
                result.append({"role": "user", "content": content})
            else:
                result.append({"role": "system", "content": content})
        elif role is MessageRole.TOOL_RESULT:
            tool_result = message.tool_result
            if tool_result is None:
                raise OllamaError("tool result message is missing its result")
            call_id = tool_result.tool_call_id
            call = prior_calls.get(call_id)
            if call is None:
                raise OllamaError(
                    f"tool result {call_id!r} does not match a prior tool call"
                )
            result.append(
                {
                    "role": "tool",
                    "tool_name": call.name,
                    "content": tool_result.content,
                }
            )
        elif role is MessageRole.USER or role is MessageRole.ASSISTANT:
            parts: list[str] = []
            calls: list[ToolCall] = []
            for block in message.content:
                block_type = type(block)
                if block_type is TextContent:
                    parts.append(block.text)
                elif block_type is ToolUseContent:
                    calls.append(block.tool_call)
                elif block_type is ThinkingContent:
                    continue
                elif isinstance(block, TextContent):
                    parts.append(block.text)
                elif isinstance(block, ToolUseContent):
                    calls.append(block.tool_call)
                elif not isinstance(block, ThinkingContent):
                    raise OllamaError(
                        "Ollama provider supports text only; images/reasoning are unsupported"
                    )
            row: dict[str, Any] = {
                "role": role.value,
                "content": "".join(parts),
            }
            if calls:
                for call in calls:
                    if call.id in prior_calls:
                        raise OllamaError(f"tool call id {call.id!r} is ambiguous")
                    prior_calls[call.id] = call
                row["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}}
                    for c in calls
                ]
            result.append(row)
        else:
            text = _content(message)
            if text:
                result.append({"role": "user", "content": text})
    return result


def model_context_window(model: str, base_url: str) -> int:
    """Read an unknown model's effective context window from Ollama once."""

    try:
        with httpx.Client(timeout=OLLAMA_SHOW_TIMEOUT_SECONDS) as client:
            response = client.post(f"{base_url.rstrip('/')}/api/show", json={"model": model})
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError):
        return DEFAULT_OLLAMA_TOKEN_BUDGET
    if not isinstance(payload, Mapping):
        return DEFAULT_OLLAMA_TOKEN_BUDGET
    model_info = payload.get("model_info")
    if not isinstance(model_info, Mapping):
        return DEFAULT_OLLAMA_TOKEN_BUDGET
    windows = [
        value
        for key, value in model_info.items()
        if isinstance(key, str)
        and key.endswith(".context_length")
        and type(value) is int
        and value > 0
    ]
    if len(windows) != 1:
        return DEFAULT_OLLAMA_TOKEN_BUDGET
    window = windows[0]
    parameters = payload.get("parameters")
    if isinstance(parameters, str):
        for line in parameters.splitlines():
            parts = line.split()
            if len(parts) != 2 or parts[0] != "num_ctx":
                continue
            try:
                num_ctx = int(parts[1])
            except ValueError:
                return DEFAULT_OLLAMA_TOKEN_BUDGET
            if num_ctx <= 0:
                return DEFAULT_OLLAMA_TOKEN_BUDGET
            window = min(window, num_ctx)
            break
    return window


def _tools(schemas: Sequence[ToolSchema]) -> list[dict[str, Any]]:
    tools = []
    for schema in schemas:
        name = schema.get("name")
        if type(name) is not str or not name:
            raise OllamaError("tool schema name must be a nonempty string")
        if "input_schema" in schema:
            parameters = schema["input_schema"]
        else:
            parameters = schema.get("parameters", {})
        if type(parameters) is not dict and not isinstance(parameters, Mapping):
            raise OllamaError(f"tool schema {name!r} parameters must be an object")
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": schema.get("description", ""),
                    "parameters": dict(parameters),
                },
            }
        )
    return tools


class OllamaBackend(CompletionBackend):
    provider = "ollama"

    def __init__(
        self,
        *,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = OLLAMA_API_URL,
        client: httpx.AsyncClient | None = None,
        timeout: float | None = None,
        stall_seconds: float = TRANSPORT_IDLE_SECONDS,
        stall_retries: int = MAX_STALL_RETRIES,
        diagnostics_path: str | Path | None = None,
        token_budget: int | None = None,
        model_context_window: int | None = None,
    ) -> None:
        if not base_url or any(ch.isspace() for ch in base_url):
            raise ValueError("Ollama base URL must be a nonempty URL")
        if stall_seconds <= 0 or stall_retries < 0:
            raise ValueError(
                "Ollama stall seconds must be positive and stall retries nonnegative"
            )
        if model_context_window is None:
            model_context_window = (
                context_window("ollama", model) or DEFAULT_OLLAMA_TOKEN_BUDGET
            )
        if model_context_window <= 0:
            raise ValueError("Ollama model context window must be positive")
        self.model, self.base_url, self.client = model, base_url.rstrip("/"), client
        self.diagnostics_path = (
            Path(diagnostics_path) if diagnostics_path is not None else None
        )
        self.model_context_window = model_context_window
        self.stall_seconds, self.stall_retries = stall_seconds, stall_retries
        self.set_token_budget(token_budget)
        # The completion owner enforces stall_seconds. Keep HTTPX from racing it.
        self.timeout = (
            httpx.Timeout(None, connect=10.0, write=10.0, pool=10.0)
            if timeout is None
            else httpx.Timeout(timeout, read=None)
        )
        self._lease = HTTPClientLease(client, timeout=self.timeout)

    def set_token_budget(self, token_budget: int | None) -> None:
        """Align Ollama's allocated context with the model/session budget."""

        self.token_budget = token_budget or DEFAULT_OLLAMA_TOKEN_BUDGET

    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        return own_completion(
            self,
            messages,
            tool_schemas,
            control=control,
            transport_idle=self.stall_seconds,
            max_stall_retries=self.stall_retries,
        )

    def create_attempt(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        token: str | None = None,
    ) -> ProviderAttempt:
        del token
        return IteratorProviderAttempt(self._complete_once(messages, tool_schemas))

    @property
    def connection_setup_count(self) -> int:
        return self._lease.connection_setup_count

    def retire(self) -> None:
        self._lease.retire()

    async def aclose(self, *, report_failure=None):
        self._lease.start_close()
        return await close_transport_resources(
            self._lease.aclose(report_failure), report_failure=report_failure
        )

    async def _complete_once(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema], *, probe: bool = False
    ) -> AsyncIterator[StreamEvent]:
        async with self._lease.borrow("ollama completion") as client:
            events = self._complete_once_with_client(client, messages, tool_schemas, probe=probe)
            try:
                async for event in events:
                    yield event
            finally:
                await events.aclose()

    async def _complete_once_with_client(
        self,
        client: httpx.AsyncClient,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        probe: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _messages(messages),
            "stream": True,
            "options": {"num_ctx": self.token_budget},
        }
        if probe:
            payload["options"]["num_predict"] = 1
        tools = _tools(tool_schemas)
        if tools:
            payload["tools"] = tools
        stream = None
        entered = False
        primary_exception: BaseException | None = None
        try:
            stream = client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
            )
            response = await stream.__aenter__()
            entered = True
            try:
                if response.status_code >= 400:
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        report_transport_activity()
                        body.extend(chunk[: 500 - len(body)])
                        if len(body) >= 500:
                            break
                    raise OllamaError(
                        f"Ollama HTTP {response.status_code}: "
                        f"{bytes(body).decode('utf-8', 'replace')}",
                        status_code=response.status_code,
                        retry_after=retry_after_seconds(response.headers),
                        retryable=response.status_code >= 500,
                    )
                text_parts: list[str] = []
                thinking_parts: list[str] = []
                started = False
                calls: list[ToolCall] = []
                usage: dict[str, Any] = {}
                stop_reason: str | None = None
                done = False
                async for line in _bounded_stream_lines(response):
                    if not line.strip():
                        continue
                    try:
                        item = fast_json_loads(line)
                    except ValueError as exc:
                        raise OllamaError(
                            "Ollama stream contained malformed JSON"
                        ) from exc
                    if type(item) is not dict and not isinstance(item, Mapping):
                        raise OllamaError("Ollama stream item must be an object")
                    report_transport_activity(TransportActivity.MODEL_PROGRESS)
                    if "error" in item:
                        raise OllamaError(f"Ollama error: {item['error']}")
                    message = item.get("message")
                    if type(message) is not dict and not isinstance(message, Mapping):
                        raise OllamaError("Ollama stream message is invalid")
                    # Validate the complete frame before publishing anything. In
                    # particular, a malformed field must not leak a text delta or
                    # even the initial MESSAGE_START event.
                    chunk = message.get("content", "")
                    if type(chunk) is not str:
                        raise OllamaError("Ollama text delta is not a string")
                    thinking_chunk = message.get("thinking", "")
                    if type(thinking_chunk) is not str:
                        raise OllamaError("Ollama thinking delta is not a string")
                    frame_calls: list[ToolCall] | None = None
                    if "tool_calls" in message:
                        raw_tool_calls = message["tool_calls"]
                        if type(raw_tool_calls) is not list:
                            raise OllamaError("Ollama tool_calls must be an array")
                        if raw_tool_calls:
                            frame_calls = []
                            for raw in raw_tool_calls:
                                if type(raw) is not dict and not isinstance(
                                    raw, Mapping
                                ):
                                    raise OllamaError("Ollama tool call is malformed")
                                function = raw.get("function")
                                if type(function) is not dict and not isinstance(
                                    function, Mapping
                                ):
                                    raise OllamaError("Ollama tool call is malformed")
                                name = function.get("name")
                                args = function.get("arguments", {})
                                if type(name) is not str or not name:
                                    raise OllamaError("Ollama tool call name is invalid")
                                if type(args) is str:
                                    try:
                                        args = fast_json_loads(args)
                                    except ValueError as exc:
                                        raise OllamaError(
                                            "Ollama tool arguments are malformed JSON"
                                        ) from exc
                                if type(args) is not dict and not isinstance(
                                    args, Mapping
                                ):
                                    raise OllamaError(
                                        "Ollama tool arguments must be an object"
                                    )
                                frame_calls.append(
                                    ToolCall(f"ollama-{uuid.uuid4()}", name, dict(args))
                                )
                    if "done" in item and type(item["done"]) is not bool:
                        raise OllamaError("Ollama done must be a boolean")
                    frame_done = item.get("done", False)
                    frame_usage: dict[str, Any] | None = None
                    for field, normalized in _OLLAMA_USAGE_FIELDS:
                        if field not in item:
                            continue
                        value = item[field]
                        if type(value) is not int or value < 0:
                            raise OllamaError(
                                f"Ollama {field} must be a non-negative integer"
                            )
                        if frame_usage is None:
                            frame_usage = {}
                        frame_usage[normalized] = (
                            {"cached_tokens": value}
                            if field == "prompt_eval_cached_count"
                            else value
                        )

                    if not started:
                        started = True
                        yield StreamEvent(
                            StreamEventType.MESSAGE_START, data={"model": self.model}
                        )
                    if thinking_chunk:
                        thinking_parts.append(thinking_chunk)
                        yield StreamEvent(
                            StreamEventType.MESSAGE_UPDATE,
                            content=ThinkingContent(thinking_chunk),
                        )
                    if chunk:
                        text_parts.append(chunk)
                        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=chunk)
                    if frame_calls:
                        for call in frame_calls:
                            calls.append(call)
                            yield StreamEvent(
                                StreamEventType.MESSAGE_UPDATE, tool_call=call
                            )
                    if frame_usage:
                        usage.update(frame_usage)
                    if frame_done:
                        done = True
                        done_reason = item.get("done_reason")
                        if calls:
                            stop_reason = "tool_use"
                        elif done_reason == "length":
                            stop_reason = "max_tokens"
                        else:
                            stop_reason = "end_turn"
                        break
                if not done:
                    raise OllamaError("Ollama stream ended before done")
                # Keep thinking on MESSAGE_END for live display consumers; the
                # agent loop strips unsigned thinking before persisting or replay.
                thinking = "".join(thinking_parts)
                text = "".join(text_parts)
                content = ([ThinkingContent(thinking)] if thinking else [])
                content.extend([TextContent(text)] if text else [])
                content.extend(ToolUseContent(call) for call in calls)
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, content),
                    data={"usage": normalize_usage(usage), "stop_reason": stop_reason},
                )
            except httpx.TransportError as exc:
                primary_exception = OllamaError(
                    f"Ollama connection failed: {exc}", retryable=True
                )
                primary_exception.__cause__ = exc
            except BaseException as exc:  # noqa: BLE001 - cleanup preserves control
                primary_exception = exc
        except httpx.TransportError as exc:
            primary_exception = OllamaError(
                f"Ollama connection failed: {exc}", retryable=True
            )
            primary_exception.__cause__ = exc
        except BaseException as exc:  # noqa: BLE001 - cleanup preserves control
            primary_exception = exc
        finally:
            primary_exception = await cleanup_transport(
                stream_context=stream,
                entered=entered,
                client=client,
                owns_client=False,
                primary_exception=primary_exception,
                http_error_type=OllamaError,
                diagnostics_path=self.diagnostics_path,
                provider="ollama",
            )
            if primary_exception is not None:
                raise primary_exception


__all__ = ["DEFAULT_OLLAMA_MODEL", "OLLAMA_API_URL", "OllamaBackend", "OllamaError"]
