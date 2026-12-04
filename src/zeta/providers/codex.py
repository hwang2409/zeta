"""ChatGPT plan OAuth and Responses SSE support for Codex."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from ..accounts.exhaustion import classify_subscription_limit
from ..codex import (
    CODEX_API_URL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_REDIRECT_URI,
    CodexAuthError,
    CodexBackendError,
    CodexCredentialDriver,  # noqa: F401 - public provider-module export
    CodexHTTPError,
    CodexStreamError,
    build_authorization_url,
    exchange_authorization_code,
    extract_account_id,
)
from ..oauth import error_body_excerpt
from typing import Any

import httpx

from .completion import (
    _ACTIVITY_REPORTER,
    _NON_PROGRESS_EVENTS,
    MAX_STALL_RETRIES,
    TRANSPORT_IDLE_SECONDS,
    AuthIteratorProviderAttempt,
    CompletionControl,
    CompletionRun,
    ProviderAttempt,
    TransportActivity,
    complete as own_completion,
    is_completion_sentinel,
    report_provider_record,
)
from .codex_arguments import _parse_complete_object
from .must_complete_close import task_is_cancelling
from .codex_payload import (
    _cache_affinity_json,
    build_responses_payload,
)
from .stream_diagnostics import StreamDiagnostics
from .stream_errors import decode_stream_error
from .transport import (
    HTTPClientLease,
    SSEEventAccumulator,
    StreamProgressDiagnostics,
    build_response_error,
    cleanup_transport,
    close_transport_resources,
    is_control_exception,
    request_error,
    retry_after_seconds,
)
from .usage import normalize_usage
from ..protocol.types import (
    CompletionBackend,
    ContentBlock,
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

_COMPATIBILITY_EXPORTS = (
    DEFAULT_CODEX_REDIRECT_URI,
    build_authorization_url,
    exchange_authorization_code,
    extract_account_id,
)

BlockKey = tuple[int, str, int]

_CODEX_RESULT_TOKENS = re.compile(
    r"\bresulted in ([0-9][0-9,]*) tokens?\b", re.IGNORECASE
)


def _provider_prompt_tokens(detail: Mapping[str, Any]) -> int | None:
    prompt_tokens = detail.get("prompt_tokens")
    if type(prompt_tokens) is int and prompt_tokens >= 0:
        return prompt_tokens
    message = detail.get("message")
    match = _CODEX_RESULT_TOKENS.search(message) if type(message) is str else None
    return int(match.group(1).replace(",", "")) if match is not None else None


def _codex_stream_failure(
    detail: Mapping[str, Any],
    *,
    pre_output: bool,
    diagnostic_context: dict[str, object],
) -> CodexStreamError:
    # The provider's free-text message is never logged (it may carry request content);
    # only the structured code and status survive, as the stream-error tests require.
    error = decode_stream_error(detail)
    retryable = error.retry_reason is not None
    retry_reason = error.retry_reason
    if error.code == "invalid_request_error" and pre_output:
        # A provider-side "stream error" before any output is safe to retry once:
        # no text, reasoning, or tool call was exposed, so a replay cannot duplicate it.
        retryable = True
        retry_reason = "invalid_request_error"
    failure = CodexStreamError(
        error.message,
        code=error.code,
        status_code=error.status_code,
        retryable=retryable,
        retry_reason=retry_reason,
    )
    failure.provider_prompt_tokens = _provider_prompt_tokens(detail)
    failure.diagnostic_context = diagnostic_context
    return failure


@dataclass(slots=True)
class _BlockState:
    kind: str
    state: str = "active"
    text_parts: list[str] = field(default_factory=list)
    text_done: bool = False

    def joined_text(self) -> str:
        parts = self.text_parts
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        joined = "".join(parts)
        self.text_parts = [joined]
        return joined

    def set_text(self, value: str) -> None:
        self.text_parts = [value] if value else []


@dataclass(slots=True)
class _ReassemblyState:
    mismatches: int = 0

    def reconcile(self, completed: object, streamed: object) -> None:
        if completed != streamed:
            self.mismatches += 1


@dataclass(slots=True)
class _ItemState:
    kind: str
    item_id: str
    state: str = "active"
    name: str = ""
    call_id: str = ""
    text: str = ""
    arguments_parts: list[str] = field(default_factory=list)
    summary_text: str = ""
    raw_text: str = ""
    encrypted_content: str | None = None
    completed_item: dict[str, Any] | None = None
    completion_status: object = None
    blocks: set[BlockKey] = field(default_factory=set)

    def joined_arguments(self) -> str:
        parts = self.arguments_parts
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        joined = "".join(parts)
        self.arguments_parts = [joined]
        return joined

    def set_arguments(self, value: str) -> None:
        self.arguments_parts = [value] if value else []


class CodexBackend(CompletionBackend):
    """One-completion Codex Responses streaming backend."""

    provider = "codex"

    def __init__(
        self,
        *,
        model: str = DEFAULT_CODEX_MODEL,
        base_url: str = CODEX_API_URL,
        token_store: Any | None = None,
        client: httpx.AsyncClient | None = None,
        diagnostics_path: str | Path | None = None,
        stall_seconds: float = TRANSPORT_IDLE_SECONDS,
        stall_retries: int = MAX_STALL_RETRIES,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        if token_store is None:
            from .factory import credential_store

            token_store = credential_store("codex")
            assert token_store is not None
        self.token_store = token_store
        self.client = client
        self._lease = HTTPClientLease(client)
        self.diagnostics_path = (
            Path(diagnostics_path)
            if diagnostics_path is not None
            else self.token_store.path.parent / "logs" / "stream-diagnostics.jsonl"
        )
        self.stall_seconds, self.stall_retries = stall_seconds, stall_retries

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
        def map_error(error: BaseException) -> BaseException:
            if (
                token is not None
                and isinstance(error, CodexAuthError)
                and error.status_code == 401
            ):
                return CodexAuthError(
                    "Codex authentication failed after token refresh; "
                    "run `zeta login --provider codex`",
                    status_code=401,
                )
            return error

        return AuthIteratorProviderAttempt(
            self._complete_once(messages, tool_schemas, token=token),
            self._refresh_token,
            map_error,
        )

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

    async def _refresh_token(self) -> str:
        return await self._lease.refresh(self.token_store.refresh_token)

    async def _complete_once(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        token: str | None = None,
        probe: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        async with self._lease.borrow("codex completion") as client:
            events = self._complete_once_with_client(
                client, messages, tool_schemas, token=token, probe=probe
            )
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
        token: str | None = None,
        probe: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        stream_context: Any = None
        entered = False
        completed = False
        primary_exception: BaseException | None = None
        try:
            if token is None:
                if probe:
                    token = await self.token_store.access_token(client)
                else:
                    token = await self._lease.turn_token(self.token_store.access_token)
            access_token = token
            payload = build_responses_payload(
                messages,
                tool_schemas,
                model=self.model,
            )
            if probe:
                # ChatGPT-plan OAuth rejects max_output_tokens. Keep the request
                # context-free and close the stream at the first generated output.
                payload["instructions"] = "Reply with one character."
                payload["reasoning"] = {"effort": "low"}
                for key in ("include", "tool_choice", "parallel_tool_calls"):
                    payload.pop(key, None)
            static_json = _cache_affinity_json(payload, messages, self.model)
            cache_key = str(uuid.uuid5(uuid.NAMESPACE_OID, static_json))
            # ponytail: pre-5.6 key routes one prefix; shard above ~15 requests/min.
            # GPT-5.6 routes its cache without a payload key; keep session-id.
            if not self.model.startswith("gpt-5.6-"):
                payload["prompt_cache_key"] = cache_key
            headers = self.token_store.auth_headers(access_token)
            headers["session-id"] = cache_key
            stream_context = client.stream(
                "POST", self.base_url, headers=headers, json=payload
            )
            response = await stream_context.__aenter__()
            entered = True
            try:
                if response.status_code >= 400:
                    account = getattr(self.token_store, "account", None)
                    raise await build_response_error(
                        response,
                        lambda status, body, headers: _http_error(
                            status, body, headers, account=account
                        ),
                    )
                async for event in _decode_response(
                    response,
                    diagnostics_path=self.diagnostics_path,
                ):
                    completed = is_completion_sentinel(event)
                    yield event
            except CodexBackendError as exc:
                primary_exception = exc
            except httpx.HTTPError as exc:
                primary_exception = request_error(exc, CodexHTTPError)
            except GeneratorExit as exc:
                # the owner closes a completed response: the success path.
                primary_exception = None if completed else exc
            except BaseException as exc:
                if task_is_cancelling() and not is_control_exception(exc):
                    primary_exception = asyncio.CancelledError()
                    primary_exception.__cause__ = exc
                else:
                    primary_exception = exc
        except CodexBackendError as exc:
            primary_exception = exc
        except httpx.HTTPError as exc:
            primary_exception = request_error(exc, CodexHTTPError)
        except BaseException as exc:
            primary_exception = exc
        finally:
            if (
                primary_exception is not None
                and self.diagnostics_path is not None
                and getattr(primary_exception, "code", None)
                in {"server_error", "invalid_request_error"}
            ):
                primary_exception.stream_diagnostic = (
                    self.diagnostics_path,
                    self.model,
                    getattr(primary_exception, "diagnostic_context", {}),
                    1,
                )
            primary_exception = await cleanup_transport(
                stream_context=stream_context,
                entered=entered,
                client=client,
                owns_client=False,
                primary_exception=primary_exception,
                http_error_type=CodexHTTPError,
                diagnostics_path=self.diagnostics_path,
                provider="codex",
            )
            if primary_exception is not None:
                raise primary_exception

    def _record_retry_exhausted(self, error: RuntimeError, retries: int) -> None:
        if getattr(error, "stream_diagnostic", None) is not None:
            return
        StreamDiagnostics.record_retry_exhausted(
            self.diagnostics_path,
            error,
            provider="codex",
            retries=retries,
        )


def _http_error(
    status_code: int,
    body: bytes,
    headers: Mapping[str, str] | None = None,
    *,
    account: Any = None,
) -> CodexBackendError:
    error_type = CodexAuthError if status_code in {401, 403} else CodexHTTPError
    excerpt = error_body_excerpt(body)
    detail = f": {excerpt}" if excerpt else ""
    if error_type is CodexAuthError:
        return error_type(
            f"Codex HTTP request failed ({status_code}){detail}",
            status_code=status_code,
        )
    retry_after = retry_after_seconds(headers)
    error = error_type(
        f"Codex HTTP request failed ({status_code}){detail}",
        status_code=status_code,
        retry_after=retry_after,
        response_body=body,
    )
    if account is not None:
        limit = classify_subscription_limit("codex", account, error)
        if limit is not None:
            error.subscription_limit = limit
    if status_code == 400:
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            payload = None
        if isinstance(payload, Mapping):
            detail = payload.get("error")
            if (
                isinstance(detail, Mapping)
                and detail.get("code") == "context_length_exceeded"
            ):
                error.code = "context_length_exceeded"
                error.provider_prompt_tokens = _provider_prompt_tokens(detail)
    return error


async def _decode_response(
    response: httpx.Response,
    *,
    diagnostics_path: Path | None = None,
) -> AsyncIterator[StreamEvent]:
    decoder = SSEEventAccumulator("Codex", CodexStreamError)
    response_state = "not-started"
    items: dict[int, _ItemState] = {}
    blocks: dict[BlockKey, _BlockState] = {}
    usage: dict[str, Any] = {}
    response_data: dict[str, Any] = {"stream_started_at": monotonic()}
    reassembly = _ReassemblyState()
    progress = StreamProgressDiagnostics()

    def record_mismatches() -> None:
        # the completion owner closes the stream at MESSAGE_END, so record
        # reassembly diagnostics before publishing it.
        if diagnostics_path is not None and reassembly.mismatches:
            StreamDiagnostics.record_reassembly_mismatches(
                diagnostics_path, provider="codex", count=reassembly.mismatches
            )

    activity_reporter = _ACTIVITY_REPORTER.get()
    decoder_data = decoder.data
    decoder_finish = decoder.finish
    event_count = 0
    async for line in response.aiter_lines():
        if activity_reporter is not None:
            activity_reporter(TransportActivity.TRANSPORT_ONLY)
        if not line:
            record = decoder_finish()
            if record is None:
                continue
        else:
            first = line[0]
            if first == "d":
                if line.startswith("data:"):
                    decoder_data.append(
                        line[6:] if len(line) > 5 and line[5] == " " else line[5:]
                    )
            elif first == "e" and line.startswith("event:"):
                decoder.event = (
                    line[7:] if len(line) > 6 and line[6] == " " else line[6:]
                )
            continue
        event, payload = record
        event_type = payload.get("type", event)
        if activity_reporter is not None:
            activity_reporter(
                TransportActivity.TRANSPORT_ONLY
                if event_type in _NON_PROGRESS_EVENTS
                else TransportActivity.MODEL_PROGRESS
            )
        event_count += 1
        if event_type == "response.output_text.delta" and response_state == "started":
            now = monotonic()
            gap = now - progress.last_at
            progress.max_gap_s = max(progress.max_gap_s, gap)
            progress.last_at = now
            index = payload.get("output_index")
            content_index = payload.get("content_index")
            if (
                type(index) is int
                and index >= 0
                and type(content_index) is int
                and content_index >= 0
            ):
                item = items.get(index)
                if (
                    item is not None
                    and item.state == "active"
                    and item.kind == "message"
                    and ("item_id" not in payload or payload["item_id"] == item.item_id)
                ):
                    block = blocks.get((index, "message", content_index))
                    if (
                        block is not None
                        and block.kind == "output_text"
                        and block.state == "active"
                    ):
                        delta = payload.get("delta")
                        if type(delta) is str:
                            block.text_parts.append(delta)
                            yield StreamEvent(
                                StreamEventType.MESSAGE_UPDATE, delta=delta
                            )
                            continue
        else:
            progress.observe(record)
        response_data["max_progress_gap_s"] = progress.max_gap_s
        response_data["event_count"] = event_count
        translated, response_state = _translate_event(
            event,
            payload,
            response_state,
            items,
            blocks,
            usage,
            response_data,
            reassembly,
        )
        if translated is not None:
            if translated.type is StreamEventType.MESSAGE_END:
                record_mismatches()
            yield translated
    record = decoder.finish()
    if record is not None:
        report_provider_record(record[1].get("type", record[0]))
        progress.observe(record)
        event_count += 1
        response_data["max_progress_gap_s"] = progress.maximum_gap_s()
        response_data["event_count"] = event_count
        translated, response_state = _translate_event(
            record[0],
            record[1],
            response_state,
            items,
            blocks,
            usage,
            response_data,
            reassembly,
        )
        if translated is not None:
            if translated.type is StreamEventType.MESSAGE_END:
                record_mismatches()
            yield translated
    if response_state != "stopped":
        if any(
            item.kind == "function_call" and item.state != "stopped"
            for item in items.values()
        ):
            raise _stream_inconsistent(
                "Codex stream ended with an incomplete function call"
            )
        raise CodexStreamError(
            "Codex stream ended before response completion", retryable=True
        )


def _stream_age(response_data: Mapping[str, Any]) -> float:
    started_at = response_data.get("stream_started_at")
    if not isinstance(started_at, (int, float)):
        return 0.0
    return max(0.0, monotonic() - started_at)


def _translate_event(
    event: str,
    payload: Mapping[str, Any],
    response_state: str,
    items: dict[int, _ItemState],
    blocks: dict[BlockKey, _BlockState],
    usage: dict[str, Any],
    response_data: dict[str, Any],
    reassembly: _ReassemblyState | None = None,
) -> tuple[StreamEvent | None, str]:
    reassembly = reassembly or _ReassemblyState()
    event_type = payload.get("type", event)
    if type(event_type) is not str:
        raise CodexStreamError("Codex SSE event type is invalid")
    if event_type == "done":
        return None, response_state
    if event_type in {"keepalive", "response.in_progress", "response.metadata"}:
        # No-op liveness events; tolerate them before response.created too.
        if response_state == "stopped":
            raise CodexStreamError("Codex event follows response completion")
        return None, response_state
    if event_type == "error":
        detail = payload.get("error")
        if not isinstance(detail, Mapping):
            detail = {key: value for key, value in payload.items() if key != "type"}
        raise _codex_stream_failure(
            detail,
            pre_output=not items,
            diagnostic_context={
                "response_id": response_data.get("id"),
                "terminal_event_type": None,
                "last_event_type": event_type,
                "event_count": 1,
                "stream_age_seconds": _stream_age(response_data),
                "max_progress_gap_s": response_data.get("max_progress_gap_s", 0.0),
            },
        )
    if event_type == "response.created":
        if response_state != "not-started":
            raise CodexStreamError("Codex response.created is duplicated")
        response = payload.get("response")
        if not isinstance(response, Mapping):
            raise CodexStreamError("Codex response.created is invalid")
        response_data.update(
            {key: response[key] for key in ("id", "model", "status") if key in response}
        )
        return StreamEvent(
            StreamEventType.MESSAGE_START, data=dict(response_data)
        ), "started"
    _require_response_started(response_state)
    if response_state == "stopped":
        raise CodexStreamError("Codex event follows response completion")
    if event_type in {
        "response.completed",
        "response.done",
        "response.incomplete",
        "response.failed",
    }:
        if response_state != "started":
            raise CodexStreamError("Codex response completion has no active response")
        return (
            _decode_terminal_response(
                event_type,
                payload,
                items,
                blocks,
                usage,
                response_data,
            ),
            "stopped",
        )
    if event_type == "response.output_item.added":
        index = _output_index(payload)
        if index in items:
            raise CodexStreamError("Codex output item is duplicated")
        item = payload.get("item")
        if not isinstance(item, Mapping):
            raise CodexStreamError("Codex output item is invalid")
        kind = item.get("type")
        item_id = item.get("id")
        if kind not in {"message", "reasoning", "function_call"}:
            raise CodexStreamError("unsupported Codex output item type")
        if type(item_id) is not str or not item_id:
            raise CodexStreamError("Codex output item id is invalid")
        item_state = _ItemState(
            kind=kind,
            item_id=item_id,
            name=item.get("name") if type(item.get("name")) is str else "",
            call_id=item.get("call_id") if type(item.get("call_id")) is str else "",
            encrypted_content=(
                item.get("encrypted_content")
                if type(item.get("encrypted_content")) is str
                else None
            ),
        )
        if kind == "function_call" and (not item_state.name or not item_state.call_id):
            raise CodexStreamError("Codex function call metadata is incomplete")
        items[index] = item_state
        if kind == "function_call":
            blocks[(index, "tool_call", -1)] = _BlockState("tool_call")
            item_state.blocks.add((index, "tool_call", -1))
        return None, response_state
    if event_type == "response.content_part.added":
        index = _output_index(payload)
        item = _active_item(items, index, payload)
        content_index = _content_index(payload)
        part = payload.get("part")
        kind = part.get("type") if isinstance(part, Mapping) else None
        if item.kind == "reasoning" and kind == "reasoning_text":
            raw_key = (index, "thinking_raw", content_index)
            if raw_key in blocks:
                raise CodexStreamError("Codex content block is duplicated")
            blocks[raw_key] = _BlockState("thinking_raw")
            item.blocks.add(raw_key)
            return None, response_state
        if item.kind != "message" or kind not in {"output_text", "refusal"}:
            raise CodexStreamError("Codex content part has the wrong item type")
        message_key = (index, "message", content_index)
        if message_key in blocks:
            raise CodexStreamError("Codex content block is duplicated")
        blocks[message_key] = _BlockState(kind)
        item.blocks.add(message_key)
        return None, response_state
    if event_type == "response.reasoning_summary_part.added":
        index = _output_index(payload)
        item = _active_item(items, index, payload)
        if item.kind != "reasoning":
            raise CodexStreamError("Codex reasoning part has the wrong item type")
        part = payload.get("part")
        if part is not None and (
            not isinstance(part, Mapping) or part.get("type") != "summary_text"
        ):
            raise CodexStreamError("Codex reasoning part has the wrong item type")
        summary_index = payload.get("summary_index")
        if type(summary_index) is not int or summary_index < 0:
            raise CodexStreamError("Codex reasoning summary index is invalid")
        key = (index, "thinking", summary_index)
        if key in blocks:
            raise CodexStreamError("Codex reasoning block is duplicated")
        blocks[key] = _BlockState("thinking")
        item.blocks.add(key)
        return None, response_state
    if event_type in {
        "response.output_text.delta",
        "response.refusal.delta",
        "response.reasoning_summary_text.delta",
        "response.function_call_arguments.delta",
        "response.reasoning_text.delta",
    }:
        return _translate_delta(event_type, payload, items, blocks), response_state
    if event_type in {
        "response.output_text.done",
        "response.refusal.done",
        "response.content_part.done",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.done",
        "response.function_call_arguments.done",
    }:
        _finish_block(event_type, payload, items, blocks, reassembly)
        return None, response_state
    if event_type == "response.reasoning_summary_part.done":
        _finish_reasoning_summary_part(payload, items, blocks, reassembly)
        return None, response_state
    if event_type == "response.output_item.done":
        index = _output_index(payload)
        item = _active_item(items, index, payload)
        complete = payload.get("item")
        if not isinstance(complete, Mapping):
            raise CodexStreamError("Codex completed output item is invalid")
        _merge_completed_item(item, complete, blocks, reassembly)
        # The completed item is authoritative and has just been checked against
        # every streamed block, so it closes blocks whose own stop event the
        # server omitted (seen live for message parts and reasoning parts).
        for key in item.blocks:
            blocks[key].state = "stopped"
        item.state = "stopped"
        if item.kind == "function_call" and (
            item.completion_status is None or item.completion_status == "completed"
        ):
            return (
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    data={"tool_call_completed": True, "index": index},
                ),
                response_state,
            )
        return None, response_state
    raise CodexStreamError("unsupported Codex SSE event type")


def _require_response_started(state: str) -> None:
    if state == "not-started":
        raise CodexStreamError("Codex event precedes response.created")


def _output_index(payload: Mapping[str, Any]) -> int:
    value = payload.get("output_index")
    if type(value) is not int or value < 0:
        raise CodexStreamError("Codex output index is invalid")
    return value


def _content_index(payload: Mapping[str, Any]) -> int:
    value = payload.get("content_index")
    if type(value) is not int or value < 0:
        raise CodexStreamError("Codex content index is invalid")
    return value


def _active_item(
    items: Mapping[int, _ItemState],
    index: int,
    payload: Mapping[str, Any] | None = None,
) -> _ItemState:
    item = items.get(index)
    if item is None:
        raise CodexStreamError(f"Codex event references unknown output item: {index}")
    if item.state != "active":
        raise CodexStreamError(f"Codex event references stopped output item: {index}")
    if payload is not None:
        _validate_item_identity(payload, item)
    return item


def _validate_item_identity(payload: Mapping[str, Any], item: _ItemState) -> None:
    if "item_id" in payload and payload["item_id"] != item.item_id:
        raise CodexStreamError("Codex event item id does not match output item")


def _translate_delta(
    event_type: str,
    payload: Mapping[str, Any],
    items: Mapping[int, _ItemState],
    blocks: dict[BlockKey, _BlockState],
) -> StreamEvent:
    index = _output_index(payload)
    item = _active_item(items, index, payload)
    if event_type == "response.function_call_arguments.delta":
        key = (index, "tool_call", -1)
        block = blocks.get(key)
        if item.kind != "function_call" or block is None or block.state != "active":
            raise CodexStreamError("Codex tool delta references an inactive block")
        delta = payload.get("delta")
        if type(delta) is not str:
            raise CodexStreamError("Codex tool delta is invalid")
        item.arguments_parts.append(delta)
        return StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            tool_call=ToolCall(item.call_id, item.name, {}),
            data={"tool_call_delta": delta, "index": index},
        )
    if event_type in {
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    }:
        if event_type == "response.reasoning_text.delta":
            content_index = _content_index(payload)
            key = (index, "thinking_raw", content_index)
            block = blocks.get(key)
            if block is None:
                block = _BlockState("thinking_raw")
                blocks[key] = block
                item.blocks.add(key)
            if item.kind != "reasoning" or block.kind != "thinking_raw":
                raise CodexStreamError(
                    "Codex reasoning delta references an inactive block"
                )
            if block.state != "active" or block.text_done:
                raise CodexStreamError(
                    "Codex reasoning delta references an inactive block"
                )
            delta = payload.get("delta")
            if type(delta) is not str:
                raise CodexStreamError("Codex reasoning delta is invalid")
            block.text_parts.append(delta)
            # Keep raw reasoning in provider state for Codex replay. Do not
            # attach it to the shared stream because it is never display-safe.
            return StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                data={"index": (index, "raw", content_index)},
            )
        summary_index = payload.get("summary_index")
        if type(summary_index) is not int or summary_index < 0:
            raise CodexStreamError("Codex reasoning summary index is invalid")
        key = (index, "thinking", summary_index)
        block = blocks.get(key)
        if (
            item.kind != "reasoning"
            or block is None
            or block.state != "active"
            or block.text_done
        ):
            raise CodexStreamError("Codex reasoning delta references an inactive block")
        delta = payload.get("delta")
        if type(delta) is not str:
            raise CodexStreamError("Codex reasoning delta is invalid")
        block.text_parts.append(delta)
        return StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent(delta),
            data={"index": (index, "summary", summary_index)},
        )
    content_index = _content_index(payload)
    expected_kind = (
        "refusal" if event_type == "response.refusal.delta" else "output_text"
    )
    key = (index, "message", content_index)
    block = blocks.get(key)
    if (
        item.kind != "message"
        or block is None
        or block.kind != expected_kind
        or block.state != "active"
    ):
        raise CodexStreamError("Codex text delta references an inactive block")
    delta = payload.get("delta")
    if type(delta) is not str:
        raise CodexStreamError("Codex text delta is invalid")
    block.text_parts.append(delta)
    return StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=delta)


def _finish_block(
    event_type: str,
    payload: Mapping[str, Any],
    items: Mapping[int, _ItemState],
    blocks: dict[BlockKey, _BlockState],
    reassembly: _ReassemblyState,
) -> None:
    index = _output_index(payload)
    item = _active_item(items, index, payload)
    if event_type == "response.function_call_arguments.done":
        key = (index, "tool_call", -1)
        expected_kind = "tool_call"
    elif event_type == "response.reasoning_summary_text.done":
        summary_index = payload.get("summary_index")
        if type(summary_index) is not int or summary_index < 0:
            raise CodexStreamError("Codex reasoning summary index is invalid")
        key = (index, "thinking", summary_index)
        expected_kind = "thinking"
    elif event_type == "response.reasoning_text.done":
        key = (index, "thinking_raw", _content_index(payload))
        expected_kind = "thinking_raw"
    else:
        content_index = _content_index(payload)
        expected_kind = ""
        if event_type == "response.content_part.done":
            part = payload.get("part")
            wire_kind = part.get("type") if isinstance(part, Mapping) else None
            expected_kind = (
                "thinking_raw" if wire_kind == "reasoning_text" else wire_kind or ""
            )
            message_key = (index, "message", content_index)
            candidates = (
                (index, expected_kind, content_index),
                message_key,
                (index, "thinking_raw", content_index),
            )
            key = next(
                (candidate for candidate in candidates if candidate in blocks),
                candidates[0],
            )
        else:
            expected_kind = (
                "refusal" if event_type == "response.refusal.done" else "output_text"
            )
            key = (index, "message", content_index)
    block = blocks.get(key)
    if block is None or (
        event_type != "response.content_part.done" and block.kind != expected_kind
    ):
        raise CodexStreamError("Codex block stop references an unknown block")
    if block.state != "active":
        raise CodexStreamError("Codex block stop is duplicated")
    if event_type == "response.content_part.done":
        part = payload.get("part")
        wire_kind = "reasoning_text" if block.kind == "thinking_raw" else block.kind
        if part is not None and (
            not isinstance(part, Mapping) or part.get("type") != wire_kind
        ):
            raise CodexStreamError("Codex content part has the wrong item type")
    if event_type.endswith(".done"):
        complete_text = (
            payload.get("refusal")
            if event_type == "response.refusal.done"
            else payload.get("text")
        )
        if type(complete_text) is str and block.kind in {
            "output_text",
            "refusal",
            "thinking",
            "thinking_raw",
        }:
            _reconcile_completed_text(block, complete_text, reassembly)
            _rebuild_item_text(item, blocks)
        complete_args = payload.get("arguments")
        if type(complete_args) is str and block.kind == "tool_call":
            streamed_args = item.joined_arguments()
            if streamed_args and complete_args != streamed_args:
                raise _stream_inconsistent(
                    "Codex completed arguments do not match deltas"
                )
            item.set_arguments(complete_args)
    if event_type == "response.reasoning_summary_text.done":
        if block.text_done:
            raise CodexStreamError("Codex reasoning text stop is duplicated")
        block.text_done = True
    elif event_type == "response.reasoning_text.done":
        if block.text_done:
            raise CodexStreamError("Codex reasoning text stop is duplicated")
        block.text_done = True
    elif event_type in {
        "response.content_part.done",
        "response.function_call_arguments.done",
    }:
        block.state = "stopped"


def _reconcile_completed_text(
    block: _BlockState,
    complete_text: str,
    reassembly: _ReassemblyState,
) -> None:
    streamed = block.joined_text()
    if streamed:
        reassembly.reconcile(complete_text, streamed)
    block.set_text(complete_text)


def _rebuild_item_text(
    item: _ItemState, blocks: Mapping[BlockKey, _BlockState]
) -> None:
    def joined(kind: str) -> str:
        return "".join(
            blocks[key].joined_text() for key in sorted(item.blocks) if key[1] == kind
        )

    if item.kind == "message":
        item.text = joined("message")
    elif item.kind == "reasoning":
        item.summary_text = joined("thinking")
        item.raw_text = joined("thinking_raw")


def _require_tool_match(actual: Any, streamed: Any, error: str) -> None:
    if actual != streamed:
        raise _stream_inconsistent(error)


def _stream_inconsistent(message: str) -> CodexStreamError:
    return CodexStreamError(
        message,
        retryable=True,
        retry_reason="stream_inconsistent",
    )


def _format_provider_status(status: object) -> str:
    if type(status) is str:
        bounded = status.encode("utf-8")[:32].decode("utf-8", errors="ignore")
        return repr(bounded)
    return f"<{type(status).__name__}>"


def _decode_terminal_response(
    event_type: str,
    payload: Mapping[str, Any],
    items: Mapping[int, _ItemState],
    blocks: Mapping[BlockKey, _BlockState],
    usage: dict[str, Any],
    response_data: dict[str, Any],
) -> StreamEvent:
    response = payload.get("response")
    if event_type == "response.failed":
        detail = response.get("error") if isinstance(response, Mapping) else None
        if not isinstance(detail, Mapping):
            detail = {}
        raise _codex_stream_failure(
            detail,
            pre_output=not items,
            diagnostic_context={
                "response_id": response_data.get("id"),
                "terminal_event_type": event_type,
                "last_event_type": event_type,
                "event_count": response_data.get("event_count", 1),
                "stream_age_seconds": _stream_age(response_data),
                "max_progress_gap_s": response_data.get("max_progress_gap_s", 0.0),
            },
        )
    if response is not None and not isinstance(response, Mapping):
        raise CodexStreamError("Codex response completion is invalid")
    if any(item.state != "stopped" for item in items.values()):
        raise _stream_inconsistent("Codex response completed with open items")
    if any(block.state != "stopped" for block in blocks.values()):
        raise _stream_inconsistent("Codex response completed with open blocks")

    response_status = response.get("status") if isinstance(response, Mapping) else None
    incomplete = event_type == "response.incomplete"
    if incomplete:
        if response_status is not None and response_status != "incomplete":
            raise CodexStreamError(
                "Codex incomplete response status "
                f"{_format_provider_status(response_status)} is invalid"
            )
        details = (
            response.get("incomplete_details")
            if isinstance(response, Mapping)
            else None
        )
        reason = details.get("reason") if isinstance(details, Mapping) else None
        if reason == "max_output_tokens":
            stop_reason = "max_tokens"
        elif reason == "content_filter":
            stop_reason = "content_filter"
        else:
            raise CodexStreamError(
                f"Codex response was incomplete: {_format_provider_status(reason)}"
            )
    else:
        if response_status is not None and response_status != "completed":
            raise _stream_inconsistent(
                "Codex response completion status "
                f"{_format_provider_status(response_status)} is invalid"
            )
        invalid_item = next(
            (
                item
                for item in items.values()
                if item.completion_status is not None
                and item.completion_status != "completed"
            ),
            None,
        )
        if invalid_item is not None:
            raise _stream_inconsistent(
                f"Codex completed {invalid_item.kind} status "
                f"{_format_provider_status(invalid_item.completion_status)} is invalid"
            )
        stop_reason = (
            "refusal"
            if any(
                block.kind == "refusal"
                for item in items.values()
                for key in item.blocks
                if (block := blocks.get(key)) is not None
            )
            else "end_turn"
        )

    if isinstance(response, Mapping):
        response_data.update(
            {key: response[key] for key in ("id", "status") if key in response}
        )
        response_usage = response.get("usage")
        if response_usage is not None and not isinstance(response_usage, Mapping):
            raise CodexStreamError("Codex response usage is invalid")
        if isinstance(response_usage, Mapping):
            usage.update(response_usage)

    content: list[ContentBlock] = []
    output_items: list[dict[str, Any]] = []
    incomplete_tool_name = None
    for index in sorted(items):
        item = items[index]
        if item.completed_item is None:
            raise CodexStreamError("Codex output item has no completed item")
        if (
            incomplete
            and item.kind == "function_call"
            and item.completion_status != "completed"
        ):
            incomplete_tool_name = item.name
            continue
        content.extend(_complete_item(item))
        output_items.append(dict(item.completed_item))
    return StreamEvent(
        StreamEventType.MESSAGE_END,
        message=Message(
            MessageRole.ASSISTANT,
            content,
            metadata={"codex_output_items": output_items},
        ),
        data={
            "usage": normalize_usage(usage),
            **response_data,
            "stop_reason": stop_reason,
            **(
                {"incomplete_tool_name": incomplete_tool_name}
                if stop_reason == "max_tokens" and incomplete_tool_name is not None
                else {}
            ),
        },
    )


def _finish_reasoning_summary_part(
    payload: Mapping[str, Any],
    items: Mapping[int, _ItemState],
    blocks: dict[BlockKey, _BlockState],
    reassembly: _ReassemblyState,
) -> None:
    index = _output_index(payload)
    item = _active_item(items, index, payload)
    summary_index = payload.get("summary_index")
    if type(summary_index) is not int or summary_index < 0:
        raise CodexStreamError("Codex reasoning summary index is invalid")
    key = (index, "thinking", summary_index)
    block = blocks.get(key)
    if item.kind != "reasoning" or block is None or block.kind != "thinking":
        raise CodexStreamError(
            "Codex reasoning summary stop references an unknown block"
        )
    if block.state != "active":
        raise CodexStreamError("Codex reasoning summary stop is duplicated")
    part = payload.get("part")
    if part is not None and not isinstance(part, Mapping):
        raise CodexStreamError("Codex reasoning summary part is invalid")
    if isinstance(part, Mapping) and part.get("type") != "summary_text":
        raise CodexStreamError("Codex reasoning part has the wrong item type")
    complete_text = part.get("text") if isinstance(part, Mapping) else None
    if complete_text is not None and type(complete_text) is not str:
        raise CodexStreamError("Codex reasoning summary text is invalid")
    if isinstance(complete_text, str):
        _reconcile_completed_text(block, complete_text, reassembly)
        _rebuild_item_text(item, blocks)
    block.state = "stopped"


def _merge_completed_item(
    item: _ItemState,
    complete: Mapping[str, Any],
    blocks: Mapping[BlockKey, _BlockState],
    reassembly: _ReassemblyState,
) -> None:
    if complete.get("id") != item.item_id:
        raise CodexStreamError("Codex completed item id does not match output item")
    if complete.get("type") != item.kind:
        raise CodexStreamError("Codex completed item type does not match output item")
    item.completion_status = complete.get("status")
    if item.kind == "message":
        if complete.get("role") != "assistant":
            raise CodexStreamError("Codex completed message metadata is invalid")
        content = complete.get("content")
        if not isinstance(content, list) or not content:
            raise CodexStreamError("Codex completed message content is invalid")
        completed_parts: list[tuple[str, str]] = []
        for part in content:
            if not isinstance(part, Mapping):
                raise CodexStreamError("Codex completed message part is invalid")
            part_type = part.get("type")
            text_key = "text" if part_type == "output_text" else "refusal"
            if (
                part_type not in {"output_text", "refusal"}
                or type(part.get(text_key)) is not str
            ):
                raise CodexStreamError("Codex completed message part is invalid")
            completed_parts.append((part_type, part[text_key]))
        streamed_parts = [
            (blocks[key].kind, blocks[key].joined_text())
            for key in sorted(item.blocks)
            if key[1] == "message"
        ]
        reassembly.reconcile(completed_parts, streamed_parts)
        item.text = "".join(text for _, text in completed_parts)
    elif item.kind == "reasoning":
        summary = complete.get("summary")
        if not isinstance(summary, list):
            raise CodexStreamError("Codex completed reasoning metadata is invalid")
        completed_summary: list[str] = []
        for part in summary:
            if (
                not isinstance(part, Mapping)
                or part.get("type") != "summary_text"
                or type(part.get("text")) is not str
            ):
                raise CodexStreamError("Codex completed reasoning summary is invalid")
            completed_summary.append(part["text"])
        streamed_summary = [
            blocks[key].joined_text() for key in sorted(item.blocks) if key[1] == "thinking"
        ]
        reassembly.reconcile(completed_summary, streamed_summary)
        item.summary_text = "".join(completed_summary)

        content = complete.get("content")
        completed_raw: list[str] = []
        if content is not None:
            if not isinstance(content, list):
                raise CodexStreamError("Codex completed reasoning content is invalid")
            for part in content:
                if (
                    not isinstance(part, Mapping)
                    or part.get("type") != "reasoning_text"
                    or type(part.get("text")) is not str
                ):
                    raise CodexStreamError(
                        "Codex completed reasoning content is invalid"
                    )
                completed_raw.append(part["text"])
        streamed_raw = [
            blocks[key].joined_text() for key in sorted(item.blocks) if key[1] == "thinking_raw"
        ]
        reassembly.reconcile(completed_raw, streamed_raw)
        item.raw_text = "".join(completed_raw)
        encrypted = complete.get("encrypted_content")
        if encrypted is not None and (type(encrypted) is not str or not encrypted):
            raise CodexStreamError("Codex completed reasoning metadata is invalid")
        if type(encrypted) is str:
            item.encrypted_content = encrypted
    else:
        _require_tool_match(
            complete.get("call_id"),
            item.call_id,
            "Codex completed tool metadata is invalid",
        )
        _require_tool_match(
            complete.get("name"), item.name, "Codex completed tool metadata is invalid"
        )
        arguments = complete.get("arguments")
        if type(arguments) is not str:
            raise CodexStreamError("Codex completed tool arguments are invalid")
        _require_tool_match(
            arguments,
            item.joined_arguments(),
            "Codex completed tool does not match its deltas",
        )
        item.set_arguments(arguments)
    item.completed_item = dict(complete)


def _complete_item(item: _ItemState) -> list[ContentBlock]:
    if item.kind == "message":
        return [TextContent(item.text)] if item.text else []
    if item.kind == "reasoning":
        if not item.summary_text and not item.encrypted_content and not item.raw_text:
            return []
        return [ThinkingContent(item.summary_text, item.encrypted_content)]
    arguments = _parse_complete_object(item.joined_arguments())
    return [ToolUseContent(ToolCall(item.call_id, item.name, arguments))]

