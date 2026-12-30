"""Ollama /api/chat streaming backend (text and tool calls only)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from ..core.slash import DEFAULT_OLLAMA_TOKEN_BUDGET, context_window
from ..protocol.harness_data import in_system_prompt, marked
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
from ..protocol.usage import normalize_usage
from ..telemetry.attempt_output import (
    AttemptOutput,
    finish_provider_output,
    observed_event,
    reject_line,
    reject_line_limit,
)
from ..telemetry.final_body import observe_final_body
from .completion import (
    MAX_STALL_RETRIES,
    TRANSPORT_IDLE_SECONDS,
    CompletionControl,
    CompletionRun,
    IteratorProviderAttempt,
    ProviderAttempt,
    TransportActivity,
    report_attempt_usage,
    report_transport_activity,
)
from .completion import (
    complete as own_completion,
)
from .payload_common import provider_messages
from .transport import (
    CompletionBody,
    HTTPClientLease,
    cleanup_transport,
    close_transport_resources,
    retry_after_seconds,
)

OLLAMA_API_URL = "http://127.0.0.1:11434"


def ollama_endpoint(configured: str | None) -> str:
    url = configured or os.environ.get("OLLAMA_HOST") or OLLAMA_API_URL
    return url if "://" in url else f"http://{url}"

DEFAULT_OLLAMA_MODEL = "qwen3:4b"
OLLAMA_SHOW_TIMEOUT_SECONDS = 2.0
OLLAMA_MAX_STREAM_LINE_BYTES = 1024 * 1024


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


async def _bounded_stream_lines(body: CompletionBody, observation: AttemptOutput | None = None) -> AsyncIterator[bytes]:
    buffer = bytearray()
    async for chunk in body.chunks:
        report_transport_activity()
        start = 0
        while start < len(chunk):
            newline = chunk.find(b"\n", start)
            end = len(chunk) if newline < 0 else newline
            if len(buffer) + end - start > OLLAMA_MAX_STREAM_LINE_BYTES:
                reject_line_limit(observation, buffer, chunk, start, end)
                raise OllamaError(
                    "Ollama stream line exceeded "
                    f"{OLLAMA_MAX_STREAM_LINE_BYTES} bytes"
                )
            buffer.extend(memoryview(chunk)[start:end])
            if newline < 0:
                break
            body.at_chunk_end = newline + 1 == len(chunk)
            yield bytes(buffer)
            buffer.clear()
            start = newline + 1
    if buffer:
        body.at_chunk_end = False
        yield bytes(buffer)


def _content(message: Message) -> str:
    # Ollama reasoning is display-only: it has no portable signature and must
    # never be sent back as prompt content on a follow-up turn.
    parts = [block.text for block in message.content if isinstance(block, TextContent)]
    if any(
        not isinstance(block, (TextContent, ThinkingContent, ToolUseContent))
        for block in message.content
    ):
        raise OllamaError(
            "Ollama provider supports text only; images/reasoning are unsupported"
        )
    return "".join(parts)


def _messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    messages = provider_messages(complete_tool_batches(messages))
    result: list[dict[str, Any]] = []
    prior_calls: dict[str, ToolCall] = {}
    system_at_head = True
    for message in messages:
        if message.role is MessageRole.SYSTEM:
            content = _content(message)
            if in_system_prompt(message, at_head=system_at_head):
                result.append({"role": "system", "content": content})
            else:
                result.append({"role": "user", "content": marked(content)})
                system_at_head = False
            continue
        system_at_head = False
        if message.role is MessageRole.TOOL_RESULT:
            if message.tool_result is None:
                raise OllamaError("tool result message is missing its result")
            call_id = message.tool_result.tool_call_id
            call = prior_calls.get(call_id)
            if call is None:
                raise OllamaError(
                    f"tool result {call_id!r} does not match a prior tool call"
                )
            result.append(
                {
                    "role": "tool",
                    "tool_name": call.name,
                    "content": message.tool_result.content,
                }
            )
        elif message.role in (MessageRole.USER, MessageRole.ASSISTANT):
            row: dict[str, Any] = {
                "role": message.role.value,
                "content": _content(message),
            }
            calls = [
                block.tool_call
                for block in message.content
                if isinstance(block, ToolUseContent)
            ]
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
        parameters = schema.get("input_schema", schema.get("parameters", {}))
        if not isinstance(parameters, Mapping):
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
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        stream = None
        entered = False
        observation: AttemptOutput | None = None
        completed = False
        pending_line: bytes | None = None
        primary_exception: BaseException | None = None
        try:
            observation = observe_final_body(
                body,
                endpoint_class="probe" if probe else "chat",
                serializer_version="ollama-chat-v1",
                adapter="ollama-chat", provider=self.provider, model=self.model,
            )
            stream = client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                headers={"content-type": "application/json"},
                content=body,
                timeout=self.timeout,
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
                text = ""
                thinking = ""
                started = False
                calls: list[ToolCall] = []
                usage: dict[str, Any] = {}
                normalized_usage: dict[str, Any] = {}
                stop_reason: str | None = None
                done = False
                stream_body = CompletionBody(response, owned=self._lease.owned)
                async for line in _bounded_stream_lines(stream_body, observation):
                    pending_line = line
                    if not line.strip():
                        pending_line = None
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaError(
                            "Ollama stream contained malformed JSON"
                        ) from exc
                    if not isinstance(item, Mapping):
                        raise OllamaError("Ollama stream item must be an object")
                    report_transport_activity(TransportActivity.MODEL_PROGRESS)
                    if "error" in item:
                        raise OllamaError(f"Ollama error: {item['error']}")
                    message = item.get("message")
                    if not isinstance(message, Mapping):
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
                    if "tool_calls" in message and not isinstance(
                        message["tool_calls"], list
                    ):
                        raise OllamaError("Ollama tool_calls must be an array")
                    frame_calls: list[ToolCall] = []
                    for raw in message.get("tool_calls", []):
                        if not isinstance(raw, Mapping) or not isinstance(
                            raw.get("function"), Mapping
                        ):
                            raise OllamaError("Ollama tool call is malformed")
                        function = raw["function"]
                        name, args = function.get("name"), function.get("arguments", {})
                        if type(name) is not str or not name:
                            raise OllamaError("Ollama tool call name is invalid")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError as exc:
                                raise OllamaError(
                                    "Ollama tool arguments are malformed JSON"
                                ) from exc
                        if not isinstance(args, Mapping):
                            raise OllamaError("Ollama tool arguments must be an object")
                        frame_calls.append(
                            ToolCall(f"ollama-{uuid.uuid4()}", name, dict(args))
                        )
                    if "done" in item and type(item["done"]) is not bool:
                        raise OllamaError("Ollama done must be a boolean")
                    frame_done = item.get("done", False)
                    frame_usage: dict[str, Any] = {}
                    for field, normalized in (
                        ("prompt_eval_count", "prompt_tokens"),
                        ("eval_count", "completion_tokens"),
                        ("prompt_eval_cached_count", "prompt_tokens_details"),
                    ):
                        if field not in item:
                            continue
                        value = item[field]
                        if type(value) is not int or value < 0:
                            raise OllamaError(
                                f"Ollama {field} must be a non-negative integer"
                            )
                        frame_usage[normalized] = (
                            {"cached_tokens": value}
                            if field == "prompt_eval_cached_count"
                            else value
                        )

                    if frame_usage:
                        usage.update(frame_usage)
                        normalized_usage = normalize_usage(usage)
                    if frame_usage or frame_done:
                        report_attempt_usage(normalized_usage, terminal=frame_done)
                    pending_line = None
                    if not started:
                        started = True
                        event = StreamEvent(StreamEventType.MESSAGE_START, data={"model": self.model})
                        yield observed_event(observation, event)
                    if thinking_chunk:
                        thinking += thinking_chunk
                        event = StreamEvent(StreamEventType.MESSAGE_UPDATE, content=ThinkingContent(thinking_chunk))
                        yield observed_event(observation, event)
                    if chunk:
                        text += chunk
                        event = StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=chunk)
                        yield observed_event(observation, event)
                    for call in frame_calls:
                        calls.append(call)
                        event = StreamEvent(StreamEventType.MESSAGE_UPDATE, tool_call=call)
                        yield observed_event(observation, event)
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
                content = ([ThinkingContent(thinking)] if thinking else [])
                content.extend([TextContent(text)] if text else [])
                content.extend(ToolUseContent(call) for call in calls)
                event = StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, content),
                    data={"usage": normalized_usage, "stop_reason": stop_reason},
                )
                completed = True
                stream_body.offer_framing()
                yield observed_event(observation, event)
            except httpx.TransportError as exc:
                primary_exception = OllamaError(
                    f"Ollama connection failed: {exc}", retryable=True
                )
                primary_exception.__cause__ = exc
            except BaseException as exc:  # noqa: BLE001 - cleanup preserves control
                reject_line(observation, pending_line, exc, OllamaError)
                primary_exception = exc
        except httpx.TransportError as exc:
            primary_exception = OllamaError(
                f"Ollama connection failed: {exc}", retryable=True
            )
            primary_exception.__cause__ = exc
        except BaseException as exc:  # noqa: BLE001 - cleanup preserves control
            primary_exception = exc
        finally:
            try:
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
            except BaseException as exc:
                primary_exception = exc
                raise
            finally:
                finish_provider_output(observation, primary_exception, completed=completed)
            if primary_exception is not None:
                raise primary_exception


__all__ = ["DEFAULT_OLLAMA_MODEL", "OLLAMA_API_URL", "OllamaBackend", "OllamaError"]
