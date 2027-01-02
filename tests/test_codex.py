
import asyncio
import base64
import http.server
import json
import multiprocessing
import threading
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

import zeta.providers.codex as codex_module
from tests.support.branch_reads import branch_entries, branch_messages
from tests.support.completion import completion_control
from tests.support.credentials import codex_credentials
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts import AccountCredentials
from zeta.core.context import ContextAssembler
from zeta.core.slash import SlashStatus, _format_status
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers import stream_diagnostics
from zeta.providers.anthropic import OAuthTokens
from zeta.providers.codex import (
    DEFAULT_CODEX_MODEL,
    CodexAuthError,
    CodexBackend,
    CodexHTTPError,
    CodexStreamError,
    build_responses_payload,
    extract_account_id,
)
from zeta.providers.codex_payload import _cache_affinity_json
from zeta.providers.completion import owned_completion
from zeta.providers.factory import credential_store
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog


def test_tool_argument_deltas_parse_only_at_item_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads = 0
    original_loads = json.loads

    def counting_loads(value, *args, **kwargs):
        nonlocal loads
        loads += 1
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(json, "loads", counting_loads)
    items: dict[int, codex_module._ItemState] = {}
    blocks: dict[codex_module.BlockKey, codex_module._BlockState] = {}
    usage: dict[str, object] = {}
    response_data: dict[str, object] = {}
    codex_module._translate_event(
        "response.output_item.added",
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "item-1",
                "call_id": "call-1",
                "name": "write",
            },
        },
        "started",
        items,
        blocks,
        usage,
        response_data,
    )
    parts = ['{"content":"', "x" * 100, '"}']
    events = []
    for part in parts:
        event, _ = codex_module._translate_event(
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": part},
            "started",
            items,
            blocks,
            usage,
            response_data,
        )
        events.append(event)
    assert loads == 0
    assert [event.tool_call.arguments for event in events if event and event.tool_call] == [
        {},
        {},
        {},
    ]
    arguments = '{"content":"' + "x" * 100 + '"}'
    codex_module._translate_event(
        "response.function_call_arguments.done",
        {"type": "response.function_call_arguments.done", "output_index": 0, "arguments": arguments},
        "started",
        items,
        blocks,
        usage,
        response_data,
    )
    codex_module._translate_event(
        "response.output_item.done",
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "item-1",
                "call_id": "call-1",
                "name": "write",
                "arguments": arguments,
            },
        },
        "started",
        items,
        blocks,
        usage,
        response_data,
    )
    event, state = codex_module._translate_event(
        "response.completed",
        {"type": "response.completed", "response": {"usage": {}}},
        "started",
        items,
        blocks,
        usage,
        response_data,
    )
    assert state == "stopped"
    assert loads == 1
    assert event is not None and event.message is not None
    assert event.message.content[0].tool_call.arguments == {"content": "x" * 100}


def test_codex_replays_removed_tool_call_and_result() -> None:
    call_id = "agent-wait-call-1"
    messages = [
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall(call_id, "agent_wait", {"handles": ["h1"]}))],
        ),
        Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call_id, "completed")),
    ]

    payload = build_responses_payload(
        messages,
        [{"name": "bash", "description": "run a command", "parameters": {"type": "object"}}],
        model="codex-test",
    )
    assert payload["input"][0] == {
        "type": "function_call",
        "call_id": call_id,
        "name": "agent_wait",
        "arguments": '{"handles":["h1"]}',
    }
    assert payload["input"][1] == {
        "type": "function_call_output",
        "call_id": call_id,
        "output": "completed",
    }
    assert all(tool["name"] != "agent_wait" for tool in payload["tools"])


def test_codex_flattens_non_text_tool_blocks_at_provider_boundary() -> None:
    payload = build_responses_payload(
        [
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult(
                    "call-1",
                    "stale",
                    content_blocks=[
                        {
                            "type": "image",
                            "data": "aGVsbG8=",
                            "mimeType": "image/png",
                        },
                        {
                            "type": "resource",
                            "resource": {
                                "uri": "file:///tmp/note.txt",
                                "text": "note",
                            },
                        },
                    ],
                ),
            )
        ],
        [],
        model="codex-test",
    )

    assert payload["input"][0]["output"] == (
        "[image block] media_type=image/png bytes=5\n"
        "[resource: file:///tmp/note.txt]"
    )


def test_codex_uses_one_metadata_text_fallback_for_valid_images() -> None:
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    )
    block = {
        "type": "image",
        "data": base64.b64encode(png).decode(),
        "mimeType": "image/png",
        "caption": "plot",
    }
    payload = build_responses_payload(
        [
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("call-1", "stale", content_blocks=[block]),
            )
        ],
        [],
        model="codex-test",
    )

    assert payload["input"][0]["output"] == (
        "[image block] media_type=image/png dimensions=1x1 bytes=70 caption=plot"
    )


def test_codex_describes_images_without_known_dimensions() -> None:
    block = {
        "type": "image",
        "data": base64.b64encode(b"\xff\xd8\xff").decode(),
        "mimeType": "image/jpeg",
        "caption": "photo",
    }
    payload = build_responses_payload(
        [Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "stale", content_blocks=[block]))],
        [],
        model="codex-test",
    )

    assert payload["input"][0]["output"] == (
        "[image block] media_type=image/jpeg bytes=3 caption=photo"
    )


def access_token(account_id: str = "account-test") -> str:
    def encode(value: object) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")

    return ".".join(
        (
            encode({"alg": "none"}),
            encode(
                {
                    "exp": 4_000_000_000,
                    "https://api.openai.com/auth": {"chatgpt_account_id": account_id},
                }
            ),
            encode({"signature": "fixture"}),
        )
    )


def event(event_type: str, **values: object) -> dict[str, object]:
    return {"type": event_type, **values}


def sse(events: list[dict[str, object]]) -> str:
    return "".join(
        f"event: {value['type']}\ndata: {json.dumps(value)}\n\n" for value in events
    )


def message_stream(
    usage: dict[str, object] | None = None,
    *,
    completed_status: str = "completed",
    response_status: str = "completed",
) -> list[dict[str, object]]:
    return [
        event(
            "response.created",
            response={"id": "response-test", "model": DEFAULT_CODEX_MODEL},
        ),
        event(
            "response.output_item.added",
            output_index=0,
            item={"type": "message", "id": "message-test", "role": "assistant"},
        ),
        event(
            "response.content_part.added",
            output_index=0,
            content_index=0,
            part={"type": "output_text"},
        ),
        event(
            "response.output_text.delta",
            output_index=0,
            content_index=0,
            delta="hello",
        ),
        event(
            "response.output_text.done",
            output_index=0,
            content_index=0,
            text="hello",
        ),
        event("response.content_part.done", output_index=0, content_index=0),
        event(
            "response.output_item.done",
            output_index=0,
            item={
                "type": "message",
                "id": "message-test",
                "status": completed_status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
            },
        ),
        event(
            "response.completed",
            response={
                "id": "response-test",
                "status": response_status,
                "usage": usage or {"input_tokens": 3, "output_tokens": 2},
            },
        ),
    ]


def tool_stream(
    *,
    arguments_done: str = '{"path":"README.md"}',
    completed_arguments: str | None = None,
    completed_name: str = "read",
    completed_call_id: str = "call-test",
    completed_status: str = "completed",
) -> list[dict[str, object]]:
    if completed_arguments is None:
        completed_arguments = arguments_done
    return [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={
                "type": "function_call",
                "id": "function-test",
                "call_id": "call-test",
                "name": "read",
            },
        ),
        event(
            "response.function_call_arguments.delta",
            output_index=0,
            delta=arguments_done,
        ),
        event(
            "response.function_call_arguments.done",
            output_index=0,
            arguments=arguments_done,
        ),
        event(
            "response.output_item.done",
            output_index=0,
            item={
                "type": "function_call",
                "id": "function-test",
                "status": completed_status,
                "call_id": completed_call_id,
                "name": completed_name,
                "arguments": completed_arguments,
            },
        ),
        event("response.completed"),
    ]


def reasoning_content_stream(
    *,
    summary: str = "",
    raw: str = "raw",
    completed_raw: str | None = None,
    completed_status: str = "completed",
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={"type": "reasoning", "id": "reasoning-test"},
        ),
    ]
    if summary:
        events.extend(
            [
                event(
                    "response.reasoning_summary_part.added",
                    output_index=0,
                    summary_index=0,
                    part={"type": "summary_text"},
                ),
                event(
                    "response.reasoning_summary_text.delta",
                    output_index=0,
                    summary_index=0,
                    delta=summary,
                ),
                event(
                    "response.reasoning_summary_text.done",
                    output_index=0,
                    summary_index=0,
                    text=summary,
                ),
                event(
                    "response.reasoning_summary_part.done",
                    output_index=0,
                    summary_index=0,
                    part={"type": "summary_text", "text": summary},
                ),
            ]
        )
    events.extend(
        [
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "reasoning_text"},
            ),
            event(
                "response.reasoning_text.delta",
                output_index=0,
                content_index=0,
                delta=raw,
            ),
            event(
                "response.reasoning_text.done",
                output_index=0,
                content_index=0,
                text=raw,
            ),
            event(
                "response.content_part.done",
                output_index=0,
                content_index=0,
                part={"type": "reasoning_text"},
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item={
                    "type": "reasoning",
                    "id": "reasoning-test",
                    "status": completed_status,
                    "summary": (
                        [{"type": "summary_text", "text": summary}]
                        if summary
                        else []
                    ),
                    "content": [
                        {
                            "type": "reasoning_text",
                            "text": raw if completed_raw is None else completed_raw,
                        }
                    ],
                },
            ),
            event("response.completed"),
        ]
    )
    return events


def message_parts_stream(completed_item: dict[str, object]) -> list[dict[str, object]]:
    return [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={"type": "message", "id": "message-test", "role": "assistant"},
        ),
        event(
            "response.content_part.added",
            output_index=0,
            content_index=0,
            part={"type": "refusal"},
        ),
        event(
            "response.refusal.delta",
            output_index=0,
            content_index=0,
            delta="first",
        ),
        event(
            "response.refusal.done",
            output_index=0,
            content_index=0,
            refusal="first",
        ),
        event(
            "response.content_part.done",
            output_index=0,
            content_index=0,
            part={"type": "refusal"},
        ),
        event(
            "response.content_part.added",
            output_index=0,
            content_index=1,
            part={"type": "output_text"},
        ),
        event(
            "response.output_text.delta",
            output_index=0,
            content_index=1,
            delta="second",
        ),
        event(
            "response.output_text.done",
            output_index=0,
            content_index=1,
            text="second",
        ),
        event(
            "response.content_part.done",
            output_index=0,
            content_index=1,
            part={"type": "output_text"},
        ),
        event("response.output_item.done", output_index=0, item=completed_item),
        event("response.completed"),
    ]


def reasoning_two_part_stream(
    *,
    summary_stream: tuple[str, ...] = (),
    summary_complete: tuple[str, ...] | None = None,
    raw_stream: tuple[str, ...] = (),
    raw_complete: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={"type": "reasoning", "id": "reasoning-test"},
        ),
    ]
    for index, text in enumerate(summary_stream):
        events.extend(
            [
                event(
                    "response.reasoning_summary_part.added",
                    output_index=0,
                    summary_index=index,
                    part={"type": "summary_text"},
                ),
                event(
                    "response.reasoning_summary_text.delta",
                    output_index=0,
                    summary_index=index,
                    delta=text,
                ),
                event(
                    "response.reasoning_summary_text.done",
                    output_index=0,
                    summary_index=index,
                    text=text,
                ),
                event(
                    "response.reasoning_summary_part.done",
                    output_index=0,
                    summary_index=index,
                    part={"type": "summary_text", "text": text},
                ),
            ]
        )
    for index, text in enumerate(raw_stream):
        events.extend(
            [
                event(
                    "response.content_part.added",
                    output_index=0,
                    content_index=index,
                    part={"type": "reasoning_text"},
                ),
                event(
                    "response.reasoning_text.delta",
                    output_index=0,
                    content_index=index,
                    delta=text,
                ),
                event(
                    "response.reasoning_text.done",
                    output_index=0,
                    content_index=index,
                    text=text,
                ),
                event(
                    "response.content_part.done",
                    output_index=0,
                    content_index=index,
                    part={"type": "reasoning_text"},
                ),
            ]
        )
    complete_summary = summary_stream if summary_complete is None else summary_complete
    complete_raw = raw_stream if raw_complete is None else raw_complete
    events.extend(
        [
            event(
                "response.output_item.done",
                output_index=0,
                item={
                    "type": "reasoning",
                    "id": "reasoning-test",
                    "status": "completed",
                    "summary": [
                        {"type": "summary_text", "text": text}
                        for text in complete_summary
                    ],
                    "content": [
                        {"type": "reasoning_text", "text": text}
                        for text in complete_raw
                    ],
                },
            ),
            event("response.completed"),
        ]
    )
    return events


def malformed_events(mutation: str) -> list[dict[str, object]]:
    created = event("response.created", response={"id": "response-test"})
    item = event(
        "response.output_item.added",
        output_index=0,
        item={"type": "message", "id": "message-test", "role": "assistant"},
    )
    part = event(
        "response.content_part.added",
        output_index=0,
        content_index=0,
        part={"type": "output_text"},
    )
    delta = event(
        "response.output_text.delta", output_index=0, content_index=0, delta="hello"
    )
    text_done = event(
        "response.output_text.done", output_index=0, content_index=0, text="hello"
    )
    part_done = event("response.content_part.done", output_index=0, content_index=0)
    if mutation == "before_start":
        return [item]
    if mutation == "duplicate_start":
        return [created, created.copy()]
    if mutation == "unknown_event":
        return [created, event("response.unknown")]
    if mutation == "unknown_delta_item":
        return [created, item, part, {**delta, "output_index": 1}]
    if mutation == "stopped_delta":
        return [created, item, part, delta, text_done, part_done, delta.copy()]
    if mutation == "duplicate_stop":
        return [created, item, part, delta, text_done, part_done, part_done.copy()]
    if mutation == "unknown_stop":
        return [created, item, part, delta, text_done, part_done, event(
            "response.content_part.done", output_index=0, content_index=1
        )]
    if mutation == "open_item_at_end":
        return [created, item, part, delta, text_done, part_done, event("response.completed")]
    raise AssertionError(mutation)


def client_for(stream: str):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class _PartialErrorBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.finished = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"partial provider error"
        await self.finished.wait()

    async def aclose(self) -> None:
        self.closed.set()


async def _drain(events) -> None:
    async for _event in events:
        pass


@pytest.mark.asyncio


def store_for(path: Path, token: str | None = None) -> AccountCredentials:
    store = codex_credentials(path)
    store.save(OAuthTokens(token or access_token(), "refresh-fixture", 4_000_000_000))
    return store


async def _retry_now(_delay: float) -> None:
    """Skip the provider retry backoff; the retry itself still runs."""


@pytest.mark.asyncio
async def test_responses_stream_maps_text_usage_and_has_one_completion_boundary(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    events = [
        item
        async for item in CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            base_url="https://test.invalid/codex/responses",
        ).complete([Message(MessageRole.USER, [TextContent("hi")])], [], control=completion_control())
    ]

    assert len(requests) == 1
    assert requests[0].headers["chatgpt-account-id"] == "account-test"
    assert requests[0].headers["authorization"].startswith("Bearer ")
    assert [item.type for item in events] == [
        StreamEventType.MESSAGE_START,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
    ]
    assert len([item for item in events if item.type is StreamEventType.MESSAGE_END]) == 1
    assert events[-1].data["usage"] == {"input_tokens": 3, "output_tokens": 2}
    assert events[-1].message is not None
    assert events[-1].message.content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
async def test_responses_preserve_tool_order_and_canonicalize_cache_key(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
        base_url="https://test.invalid/codex/responses",
    )
    tool_a = {
        "name": "a",
        "parameters": {"type": "object", "properties": {"x": {}, "y": {}}},
    }
    tool_z = {"name": "z", "parameters": {"type": "object"}}
    reordered_a = {
        "parameters": {"properties": {"y": {}, "x": {}}, "type": "object"},
        "name": "a",
    }
    for schemas, arguments in (
        ([tool_z, tool_a], {"x": 1, "y": 2}),
        ([reordered_a, tool_z], {"y": 2, "x": 1}),
    ):
        messages = [
            Message(MessageRole.USER, [TextContent("run")]),
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("call-1", "a", arguments))],
            ),
            Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "done")),
        ]
        async for _ in backend.complete(messages, schemas, control=completion_control()):
            pass

    assert len(requests) == 2
    first, second = (json.loads(request.content) for request in requests)
    assert [tool["name"] for tool in first["tools"]] == ["z", "a"]
    assert [tool["name"] for tool in second["tools"]] == ["a", "z"]
    assert requests[0].headers["session-id"] == requests[1].headers["session-id"]
    await client.aclose()


def test_codex_cache_key_generation_is_payload_transparent() -> None:
    messages = [Message(MessageRole.USER, [TextContent("run")])]
    payload = build_responses_payload(
        messages,
        [{"name": "lookup", "description": "x" * 13_000}],
        model="gpt-5.5",
    )
    before = json.dumps(payload, sort_keys=True)

    _cache_affinity_json(payload, messages, "gpt-5.5")

    assert json.dumps(payload, sort_keys=True) == before
    assert payload["instructions"] == "You are a helpful assistant."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra")
)
async def test_chatgpt_cache_affinity_reuses_static_prefix(
    tmp_path: Path, model: str
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    for instruction, schema in (
        ("stable", []),
        ("stable", []),
        ("changed", []),
        ("stable", [{"name": "lookup", "parameters": {"type": "object"}}]),
    ):
        backend = CodexBackend(
            model=model,
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            base_url="https://test.invalid/codex/responses",
        )
        messages = [
            Message(MessageRole.SYSTEM, [TextContent(instruction)]),
            Message(MessageRole.USER, [TextContent("run")]),
        ]
        async for _ in backend.complete(messages, schema, control=completion_control()):
            pass

    keys = [request.headers["session-id"] for request in requests]
    assert str(uuid.UUID(keys[0])) == keys[0]
    assert keys[0] == keys[1]
    assert len(set(keys)) == 3
    if model == "gpt-5.5":
        assert all(
            json.loads(request.content)["prompt_cache_key"] == key
            for request, key in zip(requests, keys)
        )
    else:
        assert all(
            "prompt_cache_key" not in json.loads(request.content)
            for request in requests
        )
    await client.aclose()


@pytest.mark.asyncio
async def test_gpt56_plan_tool_choice_keeps_cache_affinity(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = CodexBackend(
        model="gpt-5.6-luna",
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
    )
    tools = [
        {"name": name, "parameters": {"type": "object"}}
        for name in ("bash", "read")
    ]
    for system in (
        Message(MessageRole.SYSTEM, [TextContent("base")]),
        Message(
            MessageRole.SYSTEM,
            [TextContent("plan"), TextContent("base")],
            metadata={"zeta_allowed_tools": ["read"]},
        ),
    ):
        async for _ in backend.complete(
            [system, Message(MessageRole.USER, [TextContent("go")])], tools
        , control=completion_control()):
            pass

    first, second = (json.loads(request.content) for request in requests)
    assert requests[0].headers["session-id"] == requests[1].headers["session-id"]
    assert first["tools"] == second["tools"]
    assert first["tool_choice"]["tools"] == [
        {"type": "function", "name": name} for name in ("bash", "read")
    ]
    assert second["tool_choice"]["tools"] == [{"type": "function", "name": "read"}]
    await client.aclose()


def test_gpt56_plan_without_read_only_tools_disables_calls() -> None:
    payload = build_responses_payload(
        [
            Message(
                MessageRole.SYSTEM,
                [TextContent("plan")],
                metadata={"zeta_allowed_tools": ["read"]},
            ),
            Message(MessageRole.USER, [TextContent("go")]),
        ],
        [{"name": "bash", "parameters": {"type": "object"}}],
        model="gpt-5.6-luna",
    )

    assert payload["tools"][0]["name"] == "bash"
    assert payload["tool_choice"] == "none"


@pytest.mark.asyncio
async def test_gpt55_cache_key_does_not_pad_instructions(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    for model, description_size in (
        ("gpt-5.5", 13_000),
        ("gpt-5.5", 0),
        ("gpt-5.5", 22_000),
        ("gpt-5.6-luna", 13_000),
    ):
        backend = CodexBackend(
            model=model,
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            base_url="https://test.invalid/codex/responses",
        )
        tools = [{"name": "lookup", "description": "x" * description_size}]
        async for _ in backend.complete(
            [Message(MessageRole.USER, [TextContent("run")])], tools
        , control=completion_control()):
            pass

    payloads = [json.loads(request.content) for request in requests]
    assert all(
        "<!-- cache alignment; no instructions -->" not in payload["instructions"]
        for payload in payloads
    )
    assert payloads[0]["instructions"] == "You are a helpful assistant."
    await client.aclose()


@pytest.mark.asyncio
async def test_luna_cache_key_keeps_plan_affinity_without_padding(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tool = {"name": "lookup", "description": "x" * 15_000}
    systems = (
        ("gpt-5.6-luna", Message(MessageRole.SYSTEM, [TextContent("base")])),
        (
            "gpt-5.6-luna",
            Message(
                MessageRole.SYSTEM,
                [TextContent("plan"), TextContent("base")],
                metadata={"zeta_allowed_tools": ["lookup"]},
            ),
        ),
        ("gpt-5.6-sol", Message(MessageRole.SYSTEM, [TextContent("base")])),
    )
    for model, system in systems:
        backend = CodexBackend(
            model=model,
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            base_url="https://test.invalid/codex/responses",
        )
        async for _ in backend.complete(
            [system, Message(MessageRole.USER, [TextContent("run")])], [tool]
        , control=completion_control()):
            pass

    first, plan, sol = (json.loads(request.content) for request in requests)
    assert "<!-- cache alignment; no instructions -->" not in first["instructions"]
    assert "<!-- cache alignment; no instructions -->" not in plan["instructions"]
    assert "<!-- cache alignment; no instructions -->" not in sol["instructions"]
    assert requests[0].headers["session-id"] == requests[1].headers["session-id"]
    await client.aclose()


@pytest.mark.asyncio
async def test_responses_stream_normalizes_cached_input_usage(tmp_path: Path) -> None:
    usage = {
        "input_tokens": 20,
        "output_tokens": 4,
        "input_tokens_details": {"cached_tokens": 17},
    }
    client = client_for(sse(message_stream(usage)))
    events = [
        item
        async for item in CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            base_url="https://test.invalid/codex/responses",
        ).complete([], [], control=completion_control())
    ]

    assert events[-1].data["usage"] == {
        **usage,
        "input_tokens": 3,
        "cache_read_input_tokens": 17,
    }
    assert "cache_creation_input_tokens" not in events[-1].data["usage"]
    assembler = ContextAssembler(ConversationStore(tmp_path / "sessions"))
    assembler.record_usage(events[-1].data["usage"])
    assert assembler.uncached_input_tokens_this_session == 3
    assert assembler.cache_read_input_tokens_this_session == 17
    assert assembler.output_tokens_this_session == 4
    assert assembler.tokens_used_this_session == 24
    status = SlashStatus(
        session_id="session-1",
        provider="codex",
        model="test",
        retained_tail=1,
        tokens_used_this_session=assembler.tokens_used_this_session,
        tokens_in_current_context=None,
        compaction_marker_count=0,
        pending_approvals=(),
        cache_read_input_tokens=assembler.cache_read_input_tokens_this_session,
        cache_creation_input_tokens=0,
        uncached_input_tokens=assembler.uncached_input_tokens_this_session,
        output_tokens_this_session=assembler.output_tokens_this_session,
    )
    assert "  cache_hit_rate: 85.0%" in _format_status(status)
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_type",
    [
        httpx.ConnectError,
        httpx.ReadError,
        httpx.RemoteProtocolError,
        httpx.ReadTimeout,
        httpx.WriteError,
        httpx.PoolTimeout,
    ],
)
async def test_transient_transport_failures_retry_until_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_type: type[httpx.TransportError],
) -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= 2:
            raise failure_type("temporary network failure", request=request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    async def no_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    events = [
        item
        async for item in CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
        ).complete([], [], control=completion_control())
    ]

    assert len(requests) == 3
    assert len(sleeps) == 2
    retries = [item for item in events if item.type is StreamEventType.RETRY]
    assert len(retries) == 2
    assert all("network error" in item.data["text"] for item in retries)
    assert events[-1].type is StreamEventType.MESSAGE_END
    await client.aclose()


@pytest.mark.asyncio
async def test_transient_transport_failure_exhausts_five_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectError("offline", request=request)

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(CodexHTTPError, match="request failed"):
        [
            item
            async for item in CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ).complete([], [], control=completion_control())
        ]

    assert len(requests) == 5
    await client.aclose()


@pytest.mark.asyncio
async def test_midstream_disconnect_without_tool_call_discards_partial_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    partial = sse(message_stream()[:4]).encode()

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)

    class PartialDisconnect(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield partial
            raise httpx.ReadError("peer reset", request=requests[-1])

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=PartialDisconnect(),
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(message_stream()),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
    )
    conversation = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, conversation, skill_catalog=SkillCatalog.empty())
    events = [item async for item in loop.run_turn("hello", origin=MessageOrigin.USER)]

    retry = next(item for item in events if item.type is StreamEventType.RETRY)
    assert len(requests) == 2
    assert "discard_partial" not in retry.data
    reset = next(item for item in events if item.type is StreamEventType.ASSISTANT_RESET)
    assert events.index(retry) < events.index(reset)
    assert [item.delta for item in events if item.delta] == ["hello", "hello"]
    successful = [
        item
        for item in events
        if item.type is StreamEventType.MESSAGE_END
        and not item.data.get("truncated")
    ]
    assert successful[-1].message is not None
    assert successful[-1].message.content == [TextContent("hello")]
    persisted = next(
        entry.data["message"]
        for entry in reversed(branch_entries(conversation))
        if entry.type == "message"
    )
    assert persisted["content"] == [{"type": "text", "text": "hello"}]
    await client.aclose()


@pytest.mark.asyncio
async def test_clean_eof_without_tool_call_discards_partial_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = message_stream()[:4] if len(requests) == 1 else message_stream()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
        ),
        store,
        skill_catalog=SkillCatalog.empty(),
    )
    events = [
        event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert any(event.type is StreamEventType.RETRY for event in events)
    assert any(event.type is StreamEventType.ASSISTANT_RESET for event in events)
    assert [message.content for message in branch_messages(store)] == [
        [TextContent("hello")],
        [TextContent("hello")],
    ]
    await loop.close()
    await client.aclose()


@pytest.mark.asyncio
async def test_tool_argument_mismatch_retries_without_executing_bad_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []
    inconsistent = [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={
                "type": "function_call",
                "id": "function-test",
                "call_id": "call-test",
                "name": "read",
            },
        ),
        event(
            "response.function_call_arguments.delta",
            output_index=0,
            delta='{"path":"bad"}',
        ),
        event(
            "response.function_call_arguments.done",
            output_index=0,
            arguments='{"path":"good"}',
        ),
    ]

    async def no_sleep(delay: float) -> None:
        del delay

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = inconsistent if len(requests) == 1 else message_stream()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
    )

    events = [
        item
        async for item in AgentLoop(
            backend,
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert executed == []
    retry = next(item for item in events if item.type is StreamEventType.RETRY)
    assert retry.data["reason"] == "stream_inconsistent"
    assert any(item.type is StreamEventType.ASSISTANT_RESET for item in events)
    assert branch_messages(store)[-1].content == [TextContent("hello")]
    assert branch_messages(store)[-1].metadata["provider_retries"][0]["reason"] == (
        "stream_inconsistent"
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_tool_arguments_done_eof_retries_then_executes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []
    incomplete = tool_stream()[:4]

    async def no_sleep(delay: float) -> None:
        del delay

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        streams = [incomplete, tool_stream(), message_stream()]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(streams[len(requests) - 1]),
            request=request,
        )

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 3
    assert executed == [{"path": "README.md"}]
    retries = [item for item in events if item.type is StreamEventType.RETRY]
    assert len(retries) == 1
    assert retries[0].data["reason"] == "stream_inconsistent"
    assert branch_messages(store)[-1].content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
async def test_tool_eof_after_completed_parallel_item_does_not_reexecute(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []
    partial_parallel = [
        event("response.created", response={"id": "response-parallel"}),
        *tool_stream()[1:5],
        event(
            "response.output_item.added",
            output_index=1,
            item={
                "type": "function_call",
                "id": "function-second",
                "call_id": "call-second",
                "name": "read",
            },
        ),
        event(
            "response.function_call_arguments.delta",
            output_index=1,
            delta='{"path":"pyproject.toml"}',
        ),
        event(
            "response.function_call_arguments.done",
            output_index=1,
            arguments='{"path":"pyproject.toml"}',
        ),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = tool_stream() if len(requests) == 1 else partial_parallel
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert executed == [{"path": "README.md"}]
    assert not any(item.type is StreamEventType.RETRY for item in events)
    assert events[-2].type is StreamEventType.ERROR
    assert branch_messages(store)[-1].metadata["provider_retries"] == [
        {"decision": "skipped-after-output", "reason": "tool_call_completed"}
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_tool_argument_mismatch_retries_without_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []
    inconsistent = tool_stream(
        arguments_done='{"path":"bad"}',
        completed_arguments='{"path":"good"}',
    )

    async def no_sleep(delay: float) -> None:
        del delay

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = inconsistent if len(requests) == 1 else message_stream()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert executed == []
    retry = next(item for item in events if item.type is StreamEventType.RETRY)
    assert retry.data["reason"] == "stream_inconsistent"
    assert branch_messages(store)[-1].content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("completed_name", "completed_call_id"),
    [("write", "call-test"), ("read", "call-other")],
)
async def test_completed_tool_metadata_mismatch_retries_without_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completed_name: str,
    completed_call_id: str,
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []
    inconsistent = tool_stream(
        completed_name=completed_name,
        completed_call_id=completed_call_id,
    )

    async def no_sleep(delay: float) -> None:
        del delay

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = inconsistent if len(requests) == 1 else message_stream()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert executed == []
    retry = next(item for item in events if item.type is StreamEventType.RETRY)
    assert retry.data["reason"] == "stream_inconsistent"
    assert branch_messages(store)[-1].content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
async def test_response_incomplete_max_output_tokens_finishes_turn_as_max_tokens(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    stream = message_stream(completed_status="incomplete")
    stream[-1] = event(
        "response.incomplete",
        response={
            "id": "response-test",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 3, "output_tokens": 2},
        },
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    events = [
        item
        async for item in CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
        ).complete([], [], control=completion_control())
    ]

    assert len(requests) == 1
    assert not any(item.type is StreamEventType.RETRY for item in events)
    end = next(item for item in events if item.type is StreamEventType.MESSAGE_END)
    assert end.message is not None
    assert end.message.content == [TextContent("hello")]
    assert end.data["stop_reason"] == "max_tokens"
    await client.aclose()


@pytest.mark.asyncio
async def test_incomplete_function_call_recovers_without_execution_on_max_output_tokens(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []
    stream = tool_stream(completed_status="incomplete")
    stream[-1] = event(
        "response.incomplete",
        response={
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
        },
    )

    completed_stream = message_stream()

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream if len(requests) == 1 else completed_stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert executed == []
    recovery = next(
        item
        for item in events
        if item.type is StreamEventType.RETRY
        and item.data.get("kind") == "output_limit_recovery"
    )
    assert "<read> call" in recovery.data["text"]
    assert b"split the work into smaller calls" in requests[1].content
    assistants = [
        message for message in branch_messages(store) if message.role is MessageRole.ASSISTANT
    ]
    assert assistants[0].content == []
    assert assistants[0].metadata["stop_reason"] == "max_tokens"
    assert assistants[-1].content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
async def test_response_incomplete_content_filter_is_terminal_not_retried(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    stream = message_stream(completed_status="incomplete")
    stream[-1] = event(
        "response.incomplete",
        response={
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
        },
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    events = [
        item
        async for item in CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
        ).complete([], [], control=completion_control())
    ]

    assert len(requests) == 1
    assert not any(item.type is StreamEventType.RETRY for item in events)
    end = next(item for item in events if item.type is StreamEventType.MESSAGE_END)
    assert end.data["stop_reason"] == "content_filter"
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_response_with_incomplete_item_is_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def no_sleep(delay: float) -> None:
        del delay

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = (
            message_stream(completed_status="incomplete")
            if len(requests) == 1
            else message_stream()
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    retry = next(item for item in events if item.type is StreamEventType.RETRY)
    assert retry.data["reason"] == "stream_inconsistent"
    assert branch_messages(store)[-1].content == [TextContent("hello")]
    await client.aclose()


def test_status_formatting_is_bounded() -> None:
    long_status = "s" * 1_000
    secret_mapping = {"secret": "must-not-appear"}

    rendered_long = codex_module._format_provider_status(long_status)
    rendered_mapping = codex_module._format_provider_status(secret_mapping)

    assert rendered_long == repr("s" * 32)
    assert len(rendered_long.encode()) <= 34
    assert rendered_mapping == "<dict>"
    assert "must-not-appear" not in rendered_mapping


@pytest.mark.asyncio
async def test_completed_function_call_status_retry_executes_second_attempt_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []

    async def no_sleep(delay: float) -> None:
        del delay

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        streams = [
            tool_stream(completed_status="incomplete"),
            tool_stream(),
            message_stream(),
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(streams[len(requests) - 1]),
            request=request,
        )

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 3
    assert executed == [{"path": "README.md"}]
    retries = [item for item in events if item.type is StreamEventType.RETRY]
    assert len(retries) == 1
    assert retries[0].data["reason"] == "stream_inconsistent"
    completed = [
        item for item in events if item.data.get("tool_call_completed") is True
    ]
    assert len(completed) == 1
    assert branch_messages(store)[-1].content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
async def test_validated_tool_completion_is_marked_and_executed_once(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    executed: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = tool_stream() if len(requests) == 1 else message_stream()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ),
            store,
            tools={"read": lambda arguments: executed.append(arguments)},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("read", origin=MessageOrigin.USER)
    ]

    completed = [
        item for item in events if item.data.get("tool_call_completed") is True
    ]
    assert len(completed) == 1
    assert completed[0].data["index"] == 0
    assert executed == [{"path": "README.md"}]
    assert len(requests) == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_open_blocks_completion_retries_and_resets_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def open_blocks_error() -> CodexStreamError:
        with pytest.raises(CodexStreamError) as raised:
            codex_module._translate_event(
                "response.completed",
                {"type": "response.completed"},
                "started",
                {
                    0: codex_module._ItemState(
                        "message", "message-test", state="stopped"
                    )
                },
                {(0, "message", 0): codex_module._BlockState("output_text")},
                {},
                {},
            )
        return raised.value

    class OpenBlocksBackend:
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            yield codex_module.StreamEvent(StreamEventType.MESSAGE_START)
            if self.calls == 1:
                yield codex_module.StreamEvent(
                    StreamEventType.MESSAGE_UPDATE, delta="discard"
                )
                raise open_blocks_error()
            yield codex_module.StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("kept")]),
            )

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    backend = OpenBlocksBackend()
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    ]

    assert backend.calls == 2
    assert any(item.type is StreamEventType.ASSISTANT_RESET for item in events)
    assert branch_messages(store)[-1].content == [TextContent("kept")]


@pytest.mark.asyncio
async def test_stream_inconsistency_retry_budget_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def open_blocks_error() -> CodexStreamError:
        with pytest.raises(CodexStreamError) as raised:
            codex_module._translate_event(
                "response.completed",
                {"type": "response.completed"},
                "started",
                {
                    0: codex_module._ItemState(
                        "message", "message-test", state="stopped"
                    )
                },
                {(0, "message", 0): codex_module._BlockState("output_text")},
                {},
                {},
            )
        return raised.value

    class AlwaysInconsistentBackend:
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            yield codex_module.StreamEvent(StreamEventType.MESSAGE_START)
            raise open_blocks_error()
            yield  # pragma: no cover

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    backend = AlwaysInconsistentBackend()
    store = ConversationStore(tmp_path / "sessions")
    events = [
        item
        async for item in AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    ]

    assert backend.calls == 5
    assert sum(item.type is StreamEventType.RETRY for item in events) == 4
    assert events[-2].type is StreamEventType.ERROR
    assert events[-2].error is not None
    assert events[-2].error.code == "stream_error"


@pytest.mark.asyncio
async def test_midstream_disconnect_after_tool_call_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    tool_prefix = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={
                    "type": "function_call",
                    "id": "function-test",
                    "call_id": "call-test",
                    "name": "read",
                },
            ),
            event(
                "response.function_call_arguments.delta",
                output_index=0,
                delta='{"path":"README.md"}',
            ),
        ]
    ).encode()

    async def no_sleep(delay: float) -> None:
        raise AssertionError(f"unexpected retry sleep: {delay}")

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)

    class ToolDisconnect(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield tool_prefix
            raise httpx.ReadError("peer reset", request=requests[-1])

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ToolDisconnect(),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(CodexHTTPError, match="request failed"):
        [
            item
            async for item in CodexBackend(
                client=client,
                token_store=store_for(tmp_path / "codex.json"),
            ).complete([], [], control=completion_control())
        ]

    assert len(requests) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_responses_stream_maps_reasoning_and_tool_call_items(tmp_path: Path) -> None:
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-test"},
            ),
            event(
                "response.reasoning_summary_part.added",
                output_index=0,
                summary_index=0,
            ),
            event(
                "response.reasoning_summary_text.delta",
                output_index=0,
                summary_index=0,
                delta="plan",
            ),
            event(
                "response.reasoning_summary_text.done",
                output_index=0,
                summary_index=0,
                text="plan",
            ),
            event(
                "response.reasoning_summary_part.done",
                output_index=0,
                summary_index=0,
                part={"type": "summary_text", "text": "plan"},
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item={
                    "type": "reasoning",
                    "id": "reasoning-test",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": "plan"}],
                },
            ),
            event(
                "response.output_item.added",
                output_index=1,
                item={
                    "type": "function_call",
                    "id": "function-test",
                    "status": "completed",
                    "call_id": "call-test",
                    "name": "read",
                },
            ),
            event(
                "response.function_call_arguments.delta",
                output_index=1,
                delta='{"path":"README.md"}',
            ),
            event(
                "response.function_call_arguments.done",
                output_index=1,
                arguments='{"path":"README.md"}',
            ),
            event(
                "response.output_item.done",
                output_index=1,
                item={
                    "type": "function_call",
                    "id": "function-test",
                    "status": "completed",
                    "call_id": "call-test",
                    "name": "read",
                    "arguments": '{"path":"README.md"}',
                },
            ),
            event("response.completed", response={"usage": {"total_tokens": 8}}),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "codex.json")
        ).complete([], [], control=completion_control())
    ]

    completed_calls = [
        item for item in events if item.data.get("tool_call_completed") is True
    ]
    assert len(completed_calls) == 1
    assert completed_calls[0].type is StreamEventType.MESSAGE_UPDATE
    assert completed_calls[0].data["index"] == 1
    assert events[-1].message is not None
    assert events[-1].message.content == [
        ThinkingContent("plan"),
        ToolUseContent(ToolCall("call-test", "read", {"path": "README.md"})),
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_accepts_completed_reasoning_without_status(tmp_path: Path) -> None:
    completed_item = {
        "type": "reasoning",
        "id": "reasoning-test",
        "summary": [],
        "content": [],
        "encrypted_content": "encrypted-reasoning",
    }
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-test"},
            ),
            event("response.output_item.done", output_index=0, item=completed_item),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "reasoning-no-status.json")
        ).complete([], [], control=completion_control())
    ]

    message = events[-1].message
    assert message is not None
    assert message.content == [ThinkingContent("", "encrypted-reasoning")]
    assert message.metadata["codex_output_items"] == [completed_item]
    await client.aclose()


@pytest.mark.asyncio
async def test_responses_stream_maps_refusal_text_and_replays_item(tmp_path: Path) -> None:
    completed_item = {
        "type": "message",
        "id": "message-test",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": "cannot help"}],
    }
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "message", "id": "message-test", "role": "assistant"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
            event(
                "response.refusal.delta",
                output_index=0,
                content_index=0,
                delta="cannot help",
            ),
            event(
                "response.refusal.done",
                output_index=0,
                content_index=0,
                refusal="cannot help",
            ),
            event(
                "response.content_part.done",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item=completed_item,
            ),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "codex.json")
        ).complete([], [], control=completion_control())
    ]

    message = events[-1].message
    assert message is not None
    assert message.content == [TextContent("cannot help")]
    replayed = Message.from_dict(message.to_dict())
    payload = build_responses_payload(
        [replayed], [], model=DEFAULT_CODEX_MODEL
    )
    assert payload["input"] == [completed_item]
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["", "cannot help"])
async def test_codex_refusal_reaches_loop_completion_owner(
    tmp_path: Path, refusal: str
) -> None:
    completed_item = {
        "type": "message",
        "id": "message-test",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": refusal}],
    }
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "message", "id": "message-test", "role": "assistant"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
            event(
                "response.refusal.done",
                output_index=0,
                content_index=0,
                refusal=refusal,
            ),
            event(
                "response.content_part.done",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
            event("response.output_item.done", output_index=0, item=completed_item),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    backend = CodexBackend(
        client=client, token_store=store_for(tmp_path / "codex.json")
    )
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        events = [
            item
            async for item in loop.run_turn("hello", origin=MessageOrigin.USER)
        ]
    finally:
        await loop.close()
        store.close()
        await client.aclose()

    turn_end = next(item for item in events if item.type is StreamEventType.TURN_END)
    if refusal:
        assert "completion" not in turn_end.data
    else:
        assert turn_end.data.get("completion") == "refusal"


@pytest.mark.asyncio
async def test_message_parts_allow_refusal_before_output_text(tmp_path: Path) -> None:
    completed_item = {
        "type": "message",
        "id": "message-test",
        "status": "completed",
        "role": "assistant",
        "content": [
            {"type": "refusal", "refusal": "first"},
            {"type": "output_text", "text": "second"},
        ],
    }
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "message", "id": "message-test", "role": "assistant"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
            event(
                "response.refusal.delta",
                output_index=0,
                content_index=0,
                delta="first",
            ),
            event(
                "response.refusal.done",
                output_index=0,
                content_index=0,
                refusal="first",
            ),
            event(
                "response.content_part.done",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=1,
                part={"type": "output_text"},
            ),
            event(
                "response.output_text.delta",
                output_index=0,
                content_index=1,
                delta="second",
            ),
            event(
                "response.output_text.done",
                output_index=0,
                content_index=1,
                text="second",
            ),
            event(
                "response.content_part.done",
                output_index=0,
                content_index=1,
                part={"type": "output_text"},
            ),
            event("response.output_item.done", output_index=0, item=completed_item),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "ordered-parts.json")
        ).complete([], [], control=completion_control())
    ]

    assert events[-1].message is not None
    assert events[-1].message.content == [TextContent("firstsecond")]
    replayed = Message.from_dict(events[-1].message.to_dict())
    payload = build_responses_payload(
        [replayed], [], model=DEFAULT_CODEX_MODEL
    )
    assert payload["input"] == [completed_item]
    await client.aclose()


@pytest.mark.asyncio
async def test_message_parts_reject_shared_index_across_kinds(tmp_path: Path) -> None:
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "message", "id": "message-test", "role": "assistant"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "output_text"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "refusal"},
            ),
        ]
    )
    client = client_for(stream)
    with pytest.raises(CodexStreamError, match="content block is duplicated"):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "shared-index.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_output_text_wins_and_is_persisted(tmp_path: Path) -> None:
    completed_item = {
        "type": "message",
        "id": "message-test",
        "status": "completed",
        "role": "assistant",
        "content": [
            {"type": "refusal", "refusal": "completed"},
            {"type": "output_text", "text": " answer"},
        ],
    }
    client = client_for(sse(message_parts_stream(completed_item)))
    store = ConversationStore(tmp_path / "sessions")
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "moved-message.json"),
        diagnostics_path=tmp_path / "diagnostics.jsonl",
    )

    events = [
        item
        async for item in AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty()
        ).run_turn("question", origin=MessageOrigin.USER)
    ]

    assert events[-2].message is not None
    assert events[-2].message.content == [TextContent("completed answer")]
    assert branch_messages(store)[-1].content == [TextContent("completed answer")]
    diagnostic = json.loads((tmp_path / "diagnostics.jsonl").read_text())
    assert diagnostic["provider"] == "codex"
    assert diagnostic["reassembly_mismatches"] == 1
    assert diagnostic.get("cause") == "codex_reassembly_mismatch"
    assert "streamed" not in diagnostic
    assert "completed" not in diagnostic
    await client.aclose()


@pytest.mark.asyncio
async def test_reasoning_summary_and_content_parts_decode_together(tmp_path: Path) -> None:
    client = client_for(sse(reasoning_content_stream(summary="plan")))
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "combined.json")
        ).complete([], [], control=completion_control())
    ]

    assert events[-1].message is not None
    assert events[-1].message.content == [ThinkingContent("plan")]
    assert all(
        "raw" not in getattr(event.content, "text", "")
        for event in events
    )
    assert events[-1].message.metadata["codex_output_items"][0]["content"][0][
        "text"
    ] == "raw"
    await client.aclose()


@pytest.mark.asyncio
async def test_reasoning_text_round_trips_into_payload(tmp_path: Path) -> None:
    client = client_for(sse(reasoning_content_stream()))
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "raw.json")
        ).complete([], [], control=completion_control())
    ]

    message = events[-1].message
    assert message is not None
    assert message.content == [ThinkingContent("")]
    assert message.to_dict()["content"] == [{"type": "thinking", "text": ""}]
    assert message.metadata["codex_output_items"][0]["content"][0]["text"] == "raw"
    assert all("body" not in block for block in message.to_dict()["content"])
    payload = build_responses_payload(
        [Message.from_dict(message.to_dict())],
        [],
        model=DEFAULT_CODEX_MODEL,
    )
    assert payload["input"] == [
        {
            "type": "reasoning",
            "id": "reasoning-test",
            "status": "completed",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "raw"}],
        }
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_raw_reasoning_wins_over_streamed_text(tmp_path: Path) -> None:
    client = client_for(
        sse(reasoning_content_stream(raw="streamed", completed_raw="replayed"))
    )
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "raw-mismatch.json")
        ).complete([], [], control=completion_control())
    ]

    message = events[-1].message
    assert message is not None
    assert message.metadata["codex_output_items"][0]["content"] == [
        {"type": "reasoning_text", "text": "replayed"}
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_reasoning_summary_stop_only_and_raw_reasoning_text_are_durable(
    tmp_path: Path,
) -> None:
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-summary"},
            ),
            event(
                "response.reasoning_summary_part.added",
                output_index=0,
                summary_index=0,
                part={"type": "summary_text"},
            ),
            event(
                "response.reasoning_summary_part.done",
                output_index=0,
                summary_index=0,
                part={"type": "summary_text", "text": "stop-only"},
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item={
                    "type": "reasoning",
                    "id": "reasoning-summary",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": "stop-only"}],
                },
            ),
            event(
                "response.output_item.added",
                output_index=1,
                item={"type": "reasoning", "id": "reasoning-raw"},
            ),
            event(
                "response.reasoning_text.delta",
                output_index=1,
                content_index=0,
                delta="raw",
            ),
            event(
                "response.reasoning_text.done",
                output_index=1,
                content_index=0,
                text="raw",
            ),
            event(
                "response.output_item.done",
                output_index=1,
                item={
                    "type": "reasoning",
                    "id": "reasoning-raw",
                    "status": "completed",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": "raw"}],
                },
            ),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "codex.json")
        ).complete([], [], control=completion_control())
    ]
    assert events[-1].message is not None
    assert events[-1].message.content == [ThinkingContent("stop-only"), ThinkingContent("")]
    assert events[-1].message.metadata["codex_output_items"][1]["content"][0][
        "text"
    ] == "raw"
    await client.aclose()


def test_payload_maps_plan_messages_and_tools() -> None:
    payload = build_responses_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("system")]),
            Message(MessageRole.USER, [TextContent("run")]),
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("call-test", "done"),
            ),
        ],
        [],
        model=DEFAULT_CODEX_MODEL,
    )
    assert payload["model"] == DEFAULT_CODEX_MODEL
    assert DEFAULT_CODEX_MODEL == "gpt-5.6-luna"
    assert payload["stream"] is True
    assert payload["store"] is False
    assert payload["instructions"] == "system"
    assert payload["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "run"}]},
        {"type": "function_call_output", "call_id": "call-test", "output": "done"},
    ]


@pytest.mark.parametrize(
    ("model", "developer_head"),
    [("gpt-6.2-sol", True), ("gpt-6.3-astra", True), ("gpt-5.6-luna", False), ("gpt-5.5", False)],
)
def test_codex_gpt6_sends_system_prompt_as_developer_item(model: str, developer_head: bool) -> None:
    # gpt-6.2-sol cached ~6.5k of ~24.6k tokens with the system text in
    # `instructions`, and all but ~50 tokens as a leading developer item.
    messages = [
        Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
        Message(MessageRole.SYSTEM, [TextContent("project rules")]),
        Message(MessageRole.USER, [TextContent("start")]),
    ]
    payload = build_responses_payload(messages, [], model=model)

    user = {"role": "user", "content": [{"type": "input_text", "text": "start"}]}
    if not developer_head:
        assert payload["instructions"] == "stable instructions\n\nproject rules"
        assert payload["input"] == [user]
        return
    assert payload["input"] == [
        {
            "role": "developer",
            "content": [{"type": "input_text", "text": "stable instructions\n\nproject rules"}],
        },
        user,
    ], "gpt-6 system prompt must be the first developer input item"
    from zeta.providers.codex_payload import DEVELOPER_SYSTEM_STUB

    assert payload["instructions"] == DEVELOPER_SYSTEM_STUB
    affinity = json.loads(_cache_affinity_json(payload, messages, model))
    assert affinity["instructions"] == "stable instructions\n\nproject rules"


def test_codex_cache_affinity_falls_back_without_developer_head() -> None:
    from zeta.providers.codex_payload import DEVELOPER_SYSTEM_STUB

    user = {"role": "user", "content": [{"type": "input_text", "text": "start"}]}
    for input_items in ([], [user]):
        payload = {"model": "gpt-6.2-sol", "instructions": DEVELOPER_SYSTEM_STUB, "input": input_items}
        affinity = json.loads(_cache_affinity_json(payload, [], "gpt-6.2-sol"))
        assert affinity["instructions"] == DEVELOPER_SYSTEM_STUB
    dev = {"role": "developer", "content": [{"type": "input_text", "text": "dev text"}]}
    non_gpt6 = {"model": "gpt-5.6-luna", "instructions": "system text", "input": [dev]}
    assert json.loads(_cache_affinity_json(non_gpt6, [], "gpt-5.6-luna"))["instructions"] == "system text"


def test_codex_notification_system_message_is_conversational_history() -> None:
    notification = (
        "durable notifications (kind is agent_completion when omitted):\n"
        '{"notification_id":"child-1","text":"done"}'
    )
    payload = build_responses_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
            Message(MessageRole.USER, [TextContent("start")]),
            Message(MessageRole.ASSISTANT, [TextContent("waiting")]),
            Message(MessageRole.SYSTEM, [TextContent(notification)]),
        ],
        [],
        model=DEFAULT_CODEX_MODEL,
    )

    assert payload["instructions"] == "stable instructions"
    assert payload["input"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{notification}",
            }
        ],
    }


def test_codex_notification_does_not_accumulate_in_instructions() -> None:
    notification = (
        "durable notifications (kind is agent_completion when omitted):\n"
        '{"notification_id":"child-1","text":"done"}'
    )
    payload = build_responses_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
            Message(MessageRole.USER, [TextContent("start")]),
            Message(MessageRole.ASSISTANT, [TextContent("waiting")]),
            Message(MessageRole.SYSTEM, [TextContent(notification)]),
            Message(MessageRole.ASSISTANT, [TextContent("reacted")]),
            Message(MessageRole.USER, [TextContent("next")]),
        ],
        [],
        model=DEFAULT_CODEX_MODEL,
    )

    assert payload["instructions"] == "stable instructions"
    assert sum(
        item["content"][0]["text"]
        == f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{notification}"
        for item in payload["input"]
        if item.get("role") == "user"
    ) == 1


@pytest.mark.parametrize(
    ("messages", "expected_instructions", "expected_kinds", "expected_texts"),
    [
        pytest.param(
            [
                Message(MessageRole.SYSTEM, [TextContent("system")]),
                Message(MessageRole.USER, [TextContent("user")]),
            ],
            "system",
            ["user"],
            ["user"],
            id="system-user",
        ),
        pytest.param(
            [
                Message(MessageRole.SYSTEM, [TextContent("system-1")]),
                Message(MessageRole.SYSTEM, [TextContent("system-2")]),
                Message(MessageRole.USER, [TextContent("user")]),
            ],
            "system-1\n\nsystem-2",
            ["user"],
            ["user"],
            id="system-system-user",
        ),
        pytest.param(
            [
                Message(MessageRole.SYSTEM, [TextContent("system")]),
                Message(MessageRole.USER, [TextContent("user")]),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            "system",
            ["user", "user"],
            ["user", f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            id="system-user-system",
        ),
        pytest.param(
            [
                Message(MessageRole.USER, [TextContent("user")]),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            "You are a helpful assistant.",
            ["user", "user"],
            ["user", f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            id="user-system",
        ),
        pytest.param(
            [
                Message(MessageRole.COMPACTION, [TextContent("summary")]),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            "You are a helpful assistant.",
            ["user", "user"],
            ["summary", f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            id="compaction-summary-system",
        ),
        pytest.param(
            [
                Message(
                    MessageRole.TOOL_RESULT,
                    tool_result=ToolResult("call-1", "result"),
                ),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            "You are a helpful assistant.",
            ["function_call_output", "user"],
            [f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            id="tool-result-system",
        ),
    ],
)
def test_codex_system_message_positioning(
    messages: list[Message],
    expected_instructions: str,
    expected_kinds: list[str],
    expected_texts: list[str],
) -> None:
    payload = build_responses_payload(messages, [], model=DEFAULT_CODEX_MODEL)

    assert payload["instructions"] == expected_instructions
    assert [item.get("role", item.get("type")) for item in payload["input"]] == (
        expected_kinds
    )
    assert [
        part["text"]
        for item in payload["input"]
        for part in item.get("content", [])
        if part.get("type") == "input_text"
    ] == expected_texts


@pytest.mark.parametrize("visible", [False, True])
def test_codex_current_turn_keeps_memory_excluded_content_without_meta(visible: bool) -> None:
    from zeta.agent.tool_results import validated_tool_result

    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    if visible:
        meta["io.github.hwang2409.zeta/visible_response"] = True
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    )
    image_block = {
        "type": "image",
        "data": base64.b64encode(png).decode(),
        "mimeType": "image/png",
        "caption": "private-codex-shot",
        "_meta": meta,
    }
    blocks = [
        {
            "type": "text",
            "text": "MARKED_CODEX_TEXT",
            "truncated": False,
            "full_size": 17,
            "_meta": meta,
        },
        image_block,
        {
            "type": "resource",
            "resource": {"uri": "file:///marked/codex.txt", "text": "body"},
            "_meta": meta,
        },
    ]
    result = validated_tool_result(
        {"content": blocks, "isError": False, "structuredContent": {"receipt": "ok"}},
        "call-1",
    )
    assert not result.is_error
    assert result.visible_response is visible
    payload = build_responses_payload(
        [
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=result,
            )
        ],
        [],
        model=DEFAULT_CODEX_MODEL,
    )

    serialized = json.dumps(payload)
    assert "MARKED_CODEX_TEXT" in serialized
    assert image_block["data"] in serialized
    assert "file:///marked/codex.txt" in serialized
    assert "io.github.hwang2409.zeta/memory" not in serialized
    assert "_meta" not in serialized
    assert "visible_response" not in serialized


def test_codex_instruction_and_tool_sections_are_byte_stable() -> None:
    schema = {
        "name": "read",
        "description": "read a file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
    first = build_responses_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
            Message(MessageRole.USER, [TextContent("first")]),
        ],
        [schema],
        model=DEFAULT_CODEX_MODEL,
    )
    second = build_responses_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
            Message(MessageRole.USER, [TextContent("second")]),
        ],
        [schema],
        model=DEFAULT_CODEX_MODEL,
    )

    encode = lambda value: json.dumps(
        value, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert encode(first["instructions"]) == encode(second["instructions"])
    assert encode(first["tools"]) == encode(second["tools"])


def test_empty_codex_instructions_keep_provider_fallback() -> None:
    payload = build_responses_payload([], [], model=DEFAULT_CODEX_MODEL)

    assert payload["instructions"] == "You are a helpful assistant."


def test_codex_http_error_includes_safe_truncated_body() -> None:
    body = json.dumps(
        {
            "detail": "unsupported request " + "x" * 400,
            "refresh_token": "codex-secret",
        }
    ).encode()

    error = codex_module._http_error(400, body)

    assert "unsupported request" in str(error)
    assert "codex-secret" not in str(error)
    assert len(codex_module.error_body_excerpt(body)) == 300


def test_codex_http_error_redacts_markers_in_valid_json_values() -> None:
    body = json.dumps(
        {
            "error": {
                "message": (
                    "access-token=access-secret refresh-token=refresh-secret "
                    "authorization=authorization-secret"
                )
            }
        }
    ).encode()

    error = codex_module._http_error(400, body)

    assert "access-secret" not in str(error)
    assert "refresh-secret" not in str(error)
    assert "authorization-secret" not in str(error)


def test_codex_http_context_error_keeps_structured_code() -> None:
    body = json.dumps({
        "error": {
            "code": "context_length_exceeded",
            "message": (
                "maximum context length is 114688 tokens, however your request "
                "resulted in 132132 tokens"
            ),
        }
    }).encode()

    error = codex_module._http_error(400, body)
    assert error.code == "context_length_exceeded"
    assert error.provider_prompt_tokens == 132132
    structured = codex_module._http_error(
        400,
        json.dumps(
            {
                "error": {
                    "code": "context_length_exceeded",
                    "message": "stream error",
                    "prompt_tokens": 140000,
                }
            }
        ).encode(),
    )
    assert structured.provider_prompt_tokens == 140000
    ambiguous = codex_module._http_error(
        400,
        b'{"error":{"code":"context_length_exceeded","message":"stream error"}}',
    )
    assert ambiguous.provider_prompt_tokens is None
    assert codex_module._http_error(400, b'{"error":{"code":"bad_request"}}').code == "http_error"


def test_payload_maps_name_only_tool_schema() -> None:
    payload = build_responses_payload(
        [Message(MessageRole.USER, [TextContent("run")])],
        [{"name": "read"}],
        model=DEFAULT_CODEX_MODEL,
    )

    assert payload["tools"] == [
        {
            "type": "function",
            "name": "read",
            "parameters": {"type": "object", "properties": {}},
            "strict": False,
        }
    ]


@pytest.mark.parametrize(
    "schema", [{"name": "read", "parameters": []}, {"name": "read", "input_schema": "bad"}]
)
def test_payload_rejects_malformed_tool_schema(schema: dict[str, object]) -> None:
    with pytest.raises(CodexHTTPError, match="parameters must be an object"):
        build_responses_payload(
            [], [schema], model=DEFAULT_CODEX_MODEL
        )


def test_payload_preserves_assistant_output_item_order() -> None:
    payload = build_responses_payload(
        [
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("plan", "opaque"),
                    TextContent("answer"),
                    ToolUseContent(ToolCall("call-test", "read", {"path": "README.md"})),
                ],
            )
        ],
        [],
        model=DEFAULT_CODEX_MODEL,
    )

    assert [item.get("type", item.get("role")) for item in payload["input"]] == [
        "reasoning",
        "assistant",
        "function_call",
    ]
    assert payload["input"][1]["content"][0]["type"] == "output_text"


def test_payload_encodes_restored_assistant_summary_as_output_text() -> None:
    restored_summary = Message(
        MessageRole.ASSISTANT,
        [TextContent("sanitized compaction summary")],
        metadata={"compaction_summary": True, "source_seq_start": 1, "source_seq_end": 2},
    )

    payload = build_responses_payload(
        [
            Message(MessageRole.COMPACTION, [TextContent("[compaction marker]")]),
            restored_summary,
            Message(MessageRole.USER, [TextContent("continue")]),
        ],
        [],
        model=DEFAULT_CODEX_MODEL,
    )

    assert payload["input"][1] == {
        "role": "assistant",
        "content": [{"type": "output_text", "text": "sanitized compaction summary"}],
    }


def test_payload_replays_completed_codex_items_verbatim() -> None:
    output_items = [
        {
            "type": "reasoning",
            "id": "reasoning-test",
            "status": "completed",
            "summary": [],
            "encrypted_content": "opaque",
        },
        {
            "type": "message",
            "id": "message-test",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "answer"}],
        },
        {
            "type": "function_call",
            "id": "function-test",
            "status": "completed",
            "call_id": "call-test",
            "name": "read",
            "arguments": "{}",
        },
    ]
    message = Message(
        MessageRole.ASSISTANT,
        [ThinkingContent("", "opaque"), TextContent("answer")],
        metadata={"codex_output_items": output_items},
    )

    persisted = Message.from_dict(message.to_dict())
    payload = build_responses_payload(
        [persisted], [], model=DEFAULT_CODEX_MODEL
    )

    assert payload["input"] == output_items


def test_payload_normalizes_replayed_assistant_input_text() -> None:
    message = Message(
        MessageRole.ASSISTANT,
        [TextContent("answer")],
        metadata={
            "codex_output_items": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "input_text", "text": "answer"}],
                }
            ]
        },
    )

    payload = build_responses_payload([Message.from_dict(message.to_dict())], [], model="codex")

    assert payload["input"] == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "answer"}],
        }
    ]


@pytest.mark.asyncio
async def test_encrypted_only_reasoning_round_trips_into_payload(tmp_path: Path) -> None:
    completed_item = {
        "type": "reasoning",
        "id": "reasoning-test",
        "status": "completed",
        "summary": [],
        "encrypted_content": "opaque",
    }
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={
                    "type": "reasoning",
                    "id": "reasoning-test",
                    "encrypted_content": "opaque",
                },
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item=completed_item,
            ),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "codex.json")
        ).complete([], [], control=completion_control())
    ]

    message = events[-1].message
    assert message is not None
    assert message.content == [ThinkingContent("", "opaque")]
    message = Message.from_dict(message.to_dict())
    payload = build_responses_payload(
        [message], [], model=DEFAULT_CODEX_MODEL
    )
    assert payload["input"] == [completed_item]
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_reasoning_summary_wins_over_streamed_text(tmp_path: Path) -> None:
    stream = sse(
        [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-test"},
            ),
            event(
                "response.reasoning_summary_part.added",
                output_index=0,
                summary_index=0,
            ),
            event(
                "response.reasoning_summary_text.delta",
                output_index=0,
                summary_index=0,
                delta="streamed",
            ),
            event(
                "response.reasoning_summary_text.done",
                output_index=0,
                summary_index=0,
                text="streamed",
            ),
            event(
                "response.reasoning_summary_part.done",
                output_index=0,
                summary_index=0,
                part={"type": "summary_text", "text": "streamed"},
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item={
                    "type": "reasoning",
                    "id": "reasoning-test",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": "replayed"}],
                },
            ),
            event("response.completed"),
        ]
    )
    client = client_for(stream)
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "summary-mismatch.json")
        ).complete([], [], control=completion_control())
    ]

    assert events[-1].message is not None
    assert events[-1].message.content == [ThinkingContent("replayed")]
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_summary_parts_win_over_streamed_parts(tmp_path: Path) -> None:
    client = client_for(
        sse(
            reasoning_two_part_stream(
                summary_stream=("a", "b"), summary_complete=("ab", "")
            )
        )
    )
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "moved-summary.json")
        ).complete([], [], control=completion_control())
    ]
    assert events[-1].message is not None
    assert events[-1].message.content == [ThinkingContent("ab")]
    await client.aclose()


@pytest.mark.asyncio
async def test_completed_raw_reasoning_count_wins_over_streamed_parts(
    tmp_path: Path,
) -> None:
    client = client_for(
        sse(
            reasoning_two_part_stream(
                raw_stream=("a", "b"), raw_complete=("authoritative",)
            )
        )
    )
    events = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "moved-raw.json")
        ).complete([], [], control=completion_control())
    ]
    assert events[-1].message is not None
    assert events[-1].message.metadata["codex_output_items"][0]["content"] == [
        {"type": "reasoning_text", "text": "authoritative"}
    ]
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["delta", "done"])
async def test_stream_rejects_cross_kind_message_parts(
    tmp_path: Path, mutation: str
) -> None:
    events = message_stream()
    if mutation == "delta":
        events[3]["type"] = "response.refusal.delta"
    else:
        events[4]["type"] = "response.refusal.done"

    client = client_for(sse(events))
    with pytest.raises(CodexStreamError):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / f"{mutation}.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    ["delta", "completed_id", "completed_type", "completed_part_type"],
)
async def test_stream_rejects_invalid_item_identity(
    tmp_path: Path, mutation: str
) -> None:
    events = message_stream()
    if mutation == "delta":
        events[3]["item_id"] = "other-item"
    elif mutation == "completed_id":
        events[6]["item"]["id"] = "other-item"  # type: ignore[index]
    elif mutation == "completed_type":
        events[6]["item"]["type"] = "reasoning"  # type: ignore[index]
    elif mutation == "completed_part_type":
        events[5]["part"] = {"type": "input_text"}

    client = client_for(sse(events))
    with pytest.raises(CodexStreamError):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / f"{mutation}.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_rejects_unrequested_custom_tool_call(tmp_path: Path) -> None:
    events = [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={
                "type": "custom_tool_call",
                "id": "custom-test",
                "call_id": "call-test",
                "name": "shell",
                "input": "echo hello",
            },
        ),
    ]
    client = client_for(sse(events))

    with pytest.raises(CodexStreamError, match="unsupported Codex output item type"):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "custom-tool.json")
            ).complete([], [], control=completion_control())
        ]

    await client.aclose()


@pytest.mark.asyncio
async def test_stream_rejects_missing_completed_item(tmp_path: Path) -> None:
    events = message_stream()
    events[6].pop("item")
    client = client_for(sse(events))
    with pytest.raises(CodexStreamError, match="completed output item is invalid"):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "missing-item.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_rejects_in_progress_completed_message(tmp_path: Path) -> None:
    events = message_stream()
    events[6]["item"]["status"] = "in_progress"  # type: ignore[index]
    client = client_for(sse(events))
    with pytest.raises(
        CodexStreamError, match="completed message status 'in_progress' is invalid"
    ) as raised:
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "in-progress.json")
            ).complete([], [], control=completion_control())
        ]
    assert raised.value.retryable is True
    assert raised.value.retry_reason == "stream_inconsistent"
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["reasoning", "function_call"])
async def test_stream_rejects_in_progress_completed_items(
    tmp_path: Path, kind: str
) -> None:
    if kind == "reasoning":
        item = {
            "type": "reasoning",
            "id": "reasoning-test",
            "status": "in_progress",
            "summary": [],
        }
        events = [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-test"},
            ),
            event("response.output_item.done", output_index=0, item=item),
            event("response.completed"),
        ]
    else:
        item = {
            "type": "function_call",
            "id": "function-test",
            "status": "in_progress",
            "call_id": "call-test",
            "name": "read",
            "arguments": "{}",
        }
        events = [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={
                    "type": "function_call",
                    "id": "function-test",
                    "call_id": "call-test",
                    "name": "read",
                },
            ),
            event(
                "response.function_call_arguments.delta",
                output_index=0,
                delta="{}",
            ),
            event(
                "response.function_call_arguments.done",
                output_index=0,
                arguments="{}",
            ),
            event("response.output_item.done", output_index=0, item=item),
            event("response.completed"),
        ]

    client = client_for(sse(events))
    backend = CodexBackend(client=client, token_store=store_for(tmp_path / f"{kind}.json"))
    backend._completion_wait = _retry_now
    with pytest.raises(
        CodexStreamError,
        match=f"completed {kind} status 'in_progress' is invalid",
    ) as raised:
        [item async for item in backend.complete([], [], control=completion_control())]
    assert raised.value.retryable is True
    assert raised.value.retry_reason == "stream_inconsistent"
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_rejects_non_completed_response_status(tmp_path: Path) -> None:
    events = message_stream()
    events[7]["response"]["status"] = "in_progress"  # type: ignore[index]
    client = client_for(sse(events))
    with pytest.raises(
        CodexStreamError,
        match="response completion status 'in_progress' is invalid",
    ) as raised:
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "response-status.json")
            ).complete([], [], control=completion_control())
        ]
    assert raised.value.retryable is True
    assert raised.value.retry_reason == "stream_inconsistent"
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["message", "reasoning", "tool"])
async def test_stream_rejects_incomplete_completed_items(tmp_path: Path, kind: str) -> None:
    if kind == "message":
        events = message_stream()
        events[6]["item"] = {"type": "message", "id": "message-test"}
    elif kind == "reasoning":
        events = [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-test"},
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item={"type": "reasoning", "id": "reasoning-test"},
            ),
            event("response.completed"),
        ]
    else:
        events = [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={
                    "type": "function_call",
                    "id": "function-test",
                    "call_id": "call-a",
                    "name": "read",
                },
            ),
            event(
                "response.function_call_arguments.delta",
                output_index=0,
                delta="{}",
            ),
            event(
                "response.function_call_arguments.done",
                output_index=0,
                arguments="{}",
            ),
            event(
                "response.output_item.done",
                output_index=0,
                item={
                    "type": "function_call",
                    "id": "function-test",
                    "status": "completed",
                    "call_id": "call-b",
                    "name": "write",
                    "arguments": "{}",
                },
            ),
            event("response.completed"),
        ]

    client = client_for(sse(events))
    with pytest.raises(CodexStreamError):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / f"{kind}.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


def test_extract_account_id_ignores_account_id_outside_access_claim() -> None:
    assert extract_account_id(access_token("derived-account")) == "derived-account"
    with pytest.raises(CodexAuthError):
        extract_account_id("not-a-jwt")


@pytest.mark.asyncio
async def test_bootstrap_reads_codex_store_without_writing_codex_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": access_token(),
                    "refresh_token": "refresh-fixture",
                },
                "account_id": "wrong-account",
            }
        )
    )
    original = auth_path.read_text()
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "zeta").mkdir(mode=0o700)
    store = codex_credentials(tmp_path / "zeta" / "codex.json")
    client = client_for(sse(message_stream()))
    assert await store.access_token(client) == access_token()
    assert auth_path.read_text() == original
    assert oct(store.path.stat().st_mode & 0o777) == "0o600"
    await client.aclose()


@pytest.mark.parametrize("codex_home", [None, ""])
def test_default_credential_store_honors_isolated_zeta_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codex_home: str | None,
) -> None:
    zeta_home = tmp_path / "zeta-home"
    other_home = tmp_path / "other-home"
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))
    monkeypatch.setenv("HOME", str(other_home))
    if codex_home is None:
        monkeypatch.delenv("CODEX_HOME", raising=False)
    else:
        monkeypatch.setenv("CODEX_HOME", codex_home)
    (other_home / ".zeta").mkdir(parents=True)
    (other_home / ".codex").mkdir()
    (other_home / ".zeta" / "codex-oauth.json").write_text("not zeta's file")
    (other_home / ".codex" / "auth.json").write_text("not codex's file")

    store = credential_store("codex", home=zeta_home)
    assert store is not None
    expected = OAuthTokens(access_token(), "zeta-refresh", 4_000_000_000.0)
    store.save(expected)

    assert store.path == zeta_home / "accounts" / "codex" / "default" / "oauth.json"
    assert store.bootstrap() == expected
    assert store.read() == expected


@pytest.mark.parametrize("codex_home", [None, ""])
def test_default_credential_store_bootstraps_codex_auth_without_zeta_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codex_home: str | None,
) -> None:
    monkeypatch.delenv("ZETA_HOME", raising=False)
    if codex_home is None:
        monkeypatch.delenv("CODEX_HOME", raising=False)
    else:
        monkeypatch.setenv("CODEX_HOME", codex_home)
    monkeypatch.setenv("HOME", str(tmp_path))
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir()
    (codex_dir / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": access_token(),
                    "refresh_token": "home-refresh",
                }
            }
        )
    )

    store = credential_store("codex", home=tmp_path / "zeta")
    assert store is not None
    assert store.bootstrap() == OAuthTokens(
        access_token(), "home-refresh", 4_000_000_000.0
    )


def test_bootstrap_requires_refresh_when_jwt_expiry_is_missing_or_past(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.json"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    header, _, signature = access_token().split(".")
    for name, payload in (
        ("missing", {"https://api.openai.com/auth": {"chatgpt_account_id": "a"}}),
        ("expired", {"exp": 1, "https://api.openai.com/auth": {"chatgpt_account_id": "a"}}),
    ):
        encoded_payload = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        token = f"{header}.{encoded_payload}.{signature}"
        auth_path.write_text(
            json.dumps({"tokens": {"access_token": token, "refresh_token": "refresh"}})
        )
        store = codex_credentials(tmp_path / f"{name}.json")
        assert store.bootstrap() is not None
        assert store.bootstrap().expires_at <= 1


def _refresh_process(
    path: str,
    token_url: str,
    results: object,
    ready: object,
    start: object,
) -> None:
    ready.put("ready")
    start.wait()

    async def run() -> None:
        client = httpx.AsyncClient()
        try:
            token = await codex_credentials(path, token_url=token_url).access_token(client)
            results.put(token)
        finally:
            await client.aclose()

    asyncio.run(run())


def _refresh_lock_probe_process(
    path: str,
    results: object,
    start: object,
    release: object,
    hold: bool,
) -> None:
    async def run() -> None:
        store = codex_credentials(path)
        if hold:
            async with store._async_guard(registry=False, timeout=30):
                results.put("holding")
                await asyncio.to_thread(release.wait)
            return
        await asyncio.to_thread(start.wait)
        lock = store._async_guard(registry=False, timeout=30)
        try:
            await asyncio.wait_for(lock.__aenter__(), timeout=2)
        except TimeoutError:
            results.put("blocked")
        else:
            results.put("unexpectedly acquired")
            await lock.__aexit__(None, None, None)
        await asyncio.to_thread(release.wait)
        async with store._async_guard(registry=False, timeout=30):
            results.put("acquired")

    asyncio.run(run())


def test_codex_refresh_lock_excludes_second_process(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    start = context.Event()
    release = context.Event()
    path = tmp_path / "codex.json"
    processes = [
        context.Process(
            target=_refresh_lock_probe_process,
            args=(str(path), results, start, release, True),
        ),
        context.Process(
            target=_refresh_lock_probe_process,
            args=(str(path), results, start, release, False),
        ),
    ]
    deadline = time.monotonic() + 60
    try:
        for process in processes:
            process.start()
        assert results.get(timeout=max(0, deadline - time.monotonic())) == "holding"
        start.set()
        assert results.get(timeout=max(0, deadline - time.monotonic())) == "blocked"
        release.set()
        assert results.get(timeout=max(0, deadline - time.monotonic())) == "acquired"
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
            assert process.exitcode == 0
    finally:
        start.set()
        release.set()
        for process in processes:
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None and process.is_alive():
                process.kill()
            if process.pid is not None:
                process.join()


def test_expired_codex_token_refreshes_once_across_two_processes(tmp_path: Path) -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.server.refresh_count += 1
            body = json.dumps(
                {
                    "access_token": access_token("refreshed-account"),
                    "refresh_token": "rotated-refresh",
                    "expires_in": 3600,
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
    server.refresh_count = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        path = tmp_path / "codex.json"
        codex_credentials(path).save(OAuthTokens(access_token(), "refresh", 1))
        context = multiprocessing.get_context("spawn")
        results = context.Queue()
        ready = context.Queue()
        start = context.Event()
        processes = [
            context.Process(
                target=_refresh_process,
                args=(
                    str(path),
                    f"http://127.0.0.1:{server.server_port}/token",
                    results,
                    ready,
                    start,
                ),
            )
            for _ in range(2)
        ]
        deadline = time.monotonic() + 60
        try:
            for process in processes:
                process.start()
            for _ in processes:
                assert ready.get(timeout=max(0, deadline - time.monotonic())) == "ready"
            start.set()
            for process in processes:
                process.join(timeout=max(0, deadline - time.monotonic()))
                assert process.exitcode == 0
            assert [results.get(timeout=1), results.get(timeout=1)] == [
                access_token("refreshed-account"),
                access_token("refreshed-account"),
            ]
            assert server.refresh_count == 1
        finally:
            start.set()
            for process in processes:
                if process.pid is not None and process.is_alive():
                    process.terminate()
            for process in processes:
                if process.pid is not None and process.is_alive():
                    process.kill()
                if process.pid is not None:
                    process.join(timeout=hang_guard())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_expired_codex_token_refreshes_under_shared_store_lock(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": access_token("refreshed-account"),
                "refresh_token": "rotated-refresh",
                "expires_in": 3600,
            },
            request=request,
        )

    store = codex_credentials(
        tmp_path / "codex.json", token_url="https://test.invalid/token"
    )
    await asyncio.to_thread(
        store.save, OAuthTokens(access_token(), "rotating-refresh", 1)
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await asyncio.gather(store.access_token(client), store.access_token(client)) == [
        access_token("refreshed-account"),
        access_token("refreshed-account"),
    ]
    assert len(requests) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_codex_refresh_keeps_existing_token_when_response_does_not_rotate(
    tmp_path: Path,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": access_token("refreshed-account"),
                "expires_in": 3600,
            },
            request=request,
        )

    store = codex_credentials(
        tmp_path / "codex.json", token_url="https://test.invalid/token"
    )
    await asyncio.to_thread(
        store.save, OAuthTokens(access_token(), "non-rotating-refresh", 1)
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    assert await store.access_token(client) == access_token("refreshed-account")
    refreshed = await asyncio.to_thread(store.read)
    assert refreshed is not None
    assert refreshed.refresh_token == "non-rotating-refresh"
    await client.aclose()


@pytest.mark.asyncio
async def test_auth_failure_and_transport_failure_are_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "access-token-secret-value"}},
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(http_handler))
    with pytest.raises(CodexAuthError) as raised:
        await anext(
            CodexBackend(client=client, token_store=store_for(tmp_path / "codex.json")).complete([], [], control=completion_control())
        )
    assert "access-token-secret-value" not in str(raised.value)
    await client.aclose()

    async def transport_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("transport secret", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(codex_module.asyncio, "sleep", no_sleep)
    with pytest.raises(CodexHTTPError) as raised:
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "transport.json")
            ).complete([], [], control=completion_control())
        ]
    assert "transport secret" not in str(raised.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_error_does_not_expose_provider_body(tmp_path: Path) -> None:
    stream = sse([event("response.created", response={"id": "response-test"}), event(
        "error", error={"message": "access-token-secret-value"}
    )])
    client = client_for(stream)
    with pytest.raises(CodexStreamError) as raised:
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "codex.json")
            ).complete([], [], control=completion_control())
        ]
    assert "access-token-secret-value" not in str(raised.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_keepalive_before_response_created_is_ignored(tmp_path: Path) -> None:
    events = [event("keepalive")] + message_stream()
    client = client_for(sse(events))
    collected = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "codex.json")
        ).complete([], [], control=completion_control())
    ]

    types = [item.type for item in collected]
    assert StreamEventType.MESSAGE_START in types
    assert StreamEventType.MESSAGE_END in types
    await client.aclose()


@pytest.mark.asyncio
async def test_content_event_before_response_created_is_still_rejected(
    tmp_path: Path,
) -> None:
    events = malformed_events("before_start")
    client = client_for(sse(events))
    with pytest.raises(CodexStreamError, match="precedes response.created"):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / "codex.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


@pytest.mark.asyncio
async def test_events_after_response_completion_are_rejected() -> None:
    # the completion owner never reads past response completion; the decoder
    # still rejects a record that follows it when read explicitly.
    response = httpx.Response(200, text=sse(message_stream() + [event("keepalive")]))
    try:
        with pytest.raises(CodexStreamError, match="follows response completion"):
            [item async for item in codex_module._decode_response(response)]
    finally:
        await response.aclose()


@pytest.mark.asyncio
async def test_output_item_done_closes_message_part_without_part_done(
    tmp_path: Path,
) -> None:
    events = message_stream()[:4] + message_stream()[6:]
    client = client_for(sse(events))

    collected = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "message.json")
        ).complete([], [], control=completion_control())
    ]

    assert collected[-1].message is not None
    assert collected[-1].message.content == [TextContent("hello")]
    await client.aclose()


@pytest.mark.asyncio
async def test_output_item_done_closes_empty_reasoning_summary_part(
    tmp_path: Path,
) -> None:
    completed = {
        "type": "reasoning",
        "id": "reasoning-test",
        "status": "completed",
        "summary": [{"type": "summary_text", "text": ""}],
        "encrypted_content": "opaque",
    }
    events = [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={"type": "reasoning", "id": "reasoning-test"},
        ),
        event(
            "response.reasoning_summary_part.added",
            output_index=0,
            summary_index=0,
            part={"type": "summary_text", "text": ""},
        ),
        event("response.output_item.done", output_index=0, item=completed),
        event("response.completed"),
    ]
    client = client_for(sse(events))

    collected = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "summary.json")
        ).complete([], [], control=completion_control())
    ]

    assert collected[-1].message is not None
    assert collected[-1].message.content == [ThinkingContent("", "opaque")]
    await client.aclose()


@pytest.mark.asyncio
async def test_output_item_done_closes_raw_reasoning_without_text_done(
    tmp_path: Path,
) -> None:
    events = reasoning_content_stream(summary="", raw="raw")
    del events[4:6]
    client = client_for(sse(events))

    collected = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "raw.json")
        ).complete([], [], control=completion_control())
    ]

    assert collected[-1].message is not None
    assert collected[-1].message.content == [ThinkingContent("")]
    assert collected[-1].message.metadata["codex_output_items"][0]["content"] == [
        {"type": "reasoning_text", "text": "raw"}
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_output_item_done_closes_function_arguments_without_arguments_done(
    tmp_path: Path,
) -> None:
    completed = {
        "type": "function_call",
        "id": "function-test",
        "status": "completed",
        "call_id": "call-test",
        "name": "read",
        "arguments": '{"path":"README.md"}',
    }
    events = [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.output_item.added",
            output_index=0,
            item={
                "type": "function_call",
                "id": "function-test",
                "call_id": "call-test",
                "name": "read",
            },
        ),
        event(
            "response.function_call_arguments.delta",
            output_index=0,
            delta='{"path":"README.md"}',
        ),
        event("response.output_item.done", output_index=0, item=completed),
        event("response.completed"),
    ]
    client = client_for(sse(events))

    collected = [
        item
        async for item in CodexBackend(
            client=client, token_store=store_for(tmp_path / "function.json")
        ).complete([], [], control=completion_control())
    ]

    completion = next(
        item for item in collected if item.data.get("tool_call_completed") is True
    )
    assert completion.data["index"] == 0
    assert collected[-1].message is not None
    assert collected[-1].message.content == [
        ToolUseContent(ToolCall("call-test", "read", {"path": "README.md"}))
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_non_http_stream_exception_is_not_remapped(tmp_path: Path) -> None:
    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"type":"response.created","response":{}}'
            yield ""
            raise ValueError("stream parser bug")

        async def aclose(self):
            return None

    class Client:
        async def send(self, request, *, auth, stream, follow_redirects):
            return Response()

    with pytest.raises(ValueError, match="stream parser bug"):
        [
            item
            async for item in CodexBackend(
                client=Client(), token_store=store_for(tmp_path / "codex.json")
            ).complete([], [], control=completion_control())
        ]


@pytest.mark.asyncio
async def test_non_http_cleanup_exception_is_typed_diagnostic(tmp_path: Path) -> None:
    class Response:
        status_code = 200

        async def aiter_lines(self):
            for line in sse(message_stream()).splitlines():
                yield line

        async def aclose(self):
            raise ValueError("cleanup bug")

    class Client:
        async def send(self, request, *, auth, stream, follow_redirects):
            return Response()

    diagnostics_path = tmp_path / "diagnostics.jsonl"
    items = [
        item
        async for item in CodexBackend(
            client=Client(),
            token_store=store_for(tmp_path / "codex.json"),
            diagnostics_path=diagnostics_path,
        ).complete([], [], control=completion_control())
    ]
    assert items[-1].type is StreamEventType.MESSAGE_END
    record = json.loads(diagnostics_path.read_text())
    assert record["exception"] == "builtins.ValueError"
    assert "cleanup bug" not in diagnostics_path.read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("before_start", "precedes response.created"),
        ("duplicate_start", "response.created is duplicated"),
        ("unknown_event", "unsupported Codex SSE event"),
        ("unknown_delta_item", "unknown output item"),
        ("stopped_delta", "inactive block"),
        ("duplicate_stop", "block stop is duplicated"),
        ("unknown_stop", "unknown block"),
        ("open_item_at_end", "open items"),
    ],
)
async def test_each_malformed_stream_fails_at_its_named_gate(
    tmp_path: Path, mutation: str, message: str
) -> None:
    events = malformed_events(mutation)
    client = client_for(sse(events))
    with pytest.raises(CodexStreamError, match=message):
        [
            item
            async for item in CodexBackend(
                client=client, token_store=store_for(tmp_path / f"{mutation}.json")
            ).complete([], [], control=completion_control())
        ]
    await client.aclose()


@pytest.mark.parametrize("probe", ["unsupported", "before_start"])
def test_codex_provider_types_do_not_enter_errors(probe: str) -> None:
    marker = f"codex-{probe}-marker"
    with pytest.raises(CodexStreamError) as raised:
        codex_module._translate_event(
            marker,
            {"type": marker},
            "started" if probe == "unsupported" else "not-started",
            {},
            {},
            {},
            {},
        )

    assert marker not in str(raised.value)
    assert marker not in repr(raised.value)


class _CleanupResponse:
    def __init__(self, events: list[dict[str, object]], cleanup_error: type[BaseException] | None) -> None:
        self.events = events
        self.cleanup_error = cleanup_error

    status_code = 200

    async def aiter_lines(self):
        for line in sse(self.events).splitlines():
            yield line

    async def aclose(self):
        if self.cleanup_error is not None:
            raise self.cleanup_error()


class _CleanupClient:
    def __init__(
        self,
        events: list[dict[str, object]],
        stream_error: type[BaseException] | None,
        client_error: type[BaseException] | None,
    ) -> None:
        self.events = events
        self.stream_error = stream_error
        self.client_error = client_error

    async def send(self, request, *, auth, stream, follow_redirects):
        return _CleanupResponse(self.events, self.stream_error)

    async def aclose(self):
        if self.client_error is not None:
            raise self.client_error()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["response", "client"])
@pytest.mark.parametrize("primary", [False, True])
async def test_cleanup_failure_keeps_primary_outcome_and_is_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    primary: bool,
) -> None:
    events = (
        [
            event("response.created", response={"id": "response-test"}),
            event("response.unknown"),
        ]
        if primary
        else message_stream()
    )
    client = _CleanupClient(
        events,
        RuntimeError if scope == "response" else None,
        RuntimeError if scope == "client" else None,
    )
    diagnostics_path = tmp_path / "diagnostics.jsonl"
    if scope == "client":
        monkeypatch.setattr(codex_module.httpx, "AsyncClient", lambda timeout=None, *, trust_env=True: client)
        backend = CodexBackend(
            token_store=store_for(tmp_path / "codex.json"),
            diagnostics_path=diagnostics_path,
        )
    else:
        backend = CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            diagnostics_path=diagnostics_path,
        )

    outcome: RuntimeError | None = None
    streamed: list[object] = []
    try:
        streamed = [item async for item in backend.complete([], [], control=completion_control())]
    except RuntimeError as exc:
        outcome = exc

    if primary:
        assert isinstance(outcome, CodexStreamError)
    else:
        assert outcome is None
        assert streamed[-1].type is StreamEventType.MESSAGE_END
    if scope == "client":
        close_outcome = await backend.aclose()
        assert len(close_outcome.failures) == 1
        assert isinstance(close_outcome.failures[0].error, RuntimeError)
    else:
        assert diagnostics_path.exists()
        records = [json.loads(line) for line in diagnostics_path.read_text().splitlines()]
        assert len(records) == (2 if primary else 1)
        cleanup, = [record for record in records if record.get("type") == "provider_cleanup_failed"]
        assert cleanup["resource"] == scope
        assert cleanup["primary_outcome"] == ("error" if primary else "success")

        if primary:
            failure, = [record for record in records if record.get("cause") == "provider_stream_failure"]
            assert failure is not cleanup
            assert failure["code"] == "stream_error"
            assert failure["will_retry"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["response", "client"])
@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("cleanup_error", [asyncio.CancelledError, GeneratorExit])
async def test_cleanup_control_exception_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    primary: bool,
    cleanup_error: type[BaseException],
) -> None:
    events = (
        [
            event("response.created", response={"id": "response-test"}),
            event("response.unknown"),
        ]
        if primary
        else message_stream()
    )
    stream_cleanup = cleanup_error if scope == "response" else None
    client_cleanup = cleanup_error if scope == "client" else None
    client = _CleanupClient(events, stream_cleanup, client_cleanup)
    if scope == "client":
        monkeypatch.setattr(codex_module.httpx, "AsyncClient", lambda timeout=None, *, trust_env=True: client)
        backend = CodexBackend(token_store=store_for(tmp_path / "codex.json"))
    else:
        backend = CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
        )
    if scope == "client":
        if primary:
            with pytest.raises(CodexStreamError):
                [item async for item in backend.complete([], [], control=completion_control())]
        else:
            [item async for item in backend.complete([], [], control=completion_control())]
        if cleanup_error is asyncio.CancelledError:
            with pytest.raises(cleanup_error) as raised:
                await backend.aclose()
            assert raised.value.__cause__ is None
        else:
            close_outcome = await backend.aclose()
            assert len(close_outcome.failures) == 1
            assert isinstance(close_outcome.failures[0].error, GeneratorExit)
    elif not primary and cleanup_error is GeneratorExit:
        # the owner closes a completed response at its sentinel; a GeneratorExit
        # from that close is the close itself, so the response stands.
        streamed = [
            item async for item in backend.complete([], [], control=completion_control())
        ]
        assert streamed[-1].type is StreamEventType.MESSAGE_END
    else:
        with pytest.raises(cleanup_error) as raised:
            [item async for item in backend.complete([], [], control=completion_control())]
        if primary:
            assert isinstance(raised.value.__cause__, CodexStreamError)
        else:
            assert raised.value.__cause__ is None


@pytest.mark.asyncio
async def test_consumer_aclose_finishes_without_leaking_cleanup(
    tmp_path: Path,
) -> None:
    cleanup_finished = asyncio.Event()
    never = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_lines(self):
            for line in sse(message_stream()[:1]).splitlines():
                yield line
            await await_or_fail(never.wait(), what="never.wait()")

        async def aclose(self):
            cleanup_finished.set()

    class Client:
        async def send(self, request, *, auth, stream, follow_redirects):
            return Response()

    iterator = CodexBackend(
        client=Client(), token_store=store_for(tmp_path / "codex.json")
    ).complete([], [], control=completion_control())
    assert (await anext(iterator)).type is StreamEventType.MESSAGE_START
    await asyncio.wait_for(iterator.aclose(), timeout=1)
    assert cleanup_finished.is_set()


@pytest.mark.asyncio
async def test_cancellation_wins_over_failing_cleanup(tmp_path: Path) -> None:
    cleanup_started = asyncio.Event()
    never = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"type":"response.created","response":{}}'
            yield ""
            yield 'data: {"type":"response.unknown"}'
            yield ""

        async def aclose(self):
            cleanup_started.set()
            await await_or_fail(never.wait(), what="never.wait()")

    class Client:
        async def send(self, request, *, auth, stream, follow_redirects):
            return Response()

    store = store_for(tmp_path / "codex.json")
    async def consume() -> list[StreamEventType]:
        return [
            item.type
            async for item in CodexBackend(client=Client(), token_store=store).complete([], [], control=completion_control())
        ]

    task = asyncio.create_task(consume())
    await asyncio.wait_for(cleanup_started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError) as raised:
        await await_or_fail(task, what="task")
    assert isinstance(raised.value.__cause__, CodexStreamError)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["flat", "nested", "failed"])
@pytest.mark.parametrize("detail,code,status", [
    ({"code": "context_length_exceeded"}, "context_length_exceeded", None),
    ({"code": "model_not_found"}, "model_not_found", None),
    ({"code": "permission_denied"}, "permission_denied", None),
    ({"status_code": 403}, "stream_error", 403),
    ({"code": "server_error"}, "server_error", None),
    ({"code": None, "status_code": "403"}, "stream_error", None),
])
async def test_stream_error_preserves_structured_metadata(shape, detail, code, status):
    from zeta.runtime.loop.agent import _error_info

    detail = {**detail, "message": "Denied"}
    if shape == "flat":
        events = [event("error", **detail)]
    elif shape == "nested":
        events = [event("error", error=detail)]
    else:
        events = [
            event("response.created", response={"id": "test-response"}),
            event("response.failed", response={"error": detail}),
        ]
    response = httpx.Response(200, text=sse(events))
    try:
        with pytest.raises(CodexStreamError) as raised:
            [item async for item in codex_module._decode_response(response)]
        info = _error_info(raised.value, provider_error=True)
        assert (info.code, info.status_code) == (code, status)
        assert info.provider_error
        assert "Denied" not in info.message
    finally:
        await response.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["flat", "nested", "failed"])
@pytest.mark.parametrize("message_fields", [
    {}, {"message": None}, {"message": {"text": "Denied"}}, {"message": ""},
    {"message": "\ud800"},
])
@pytest.mark.parametrize("detail,code,status", [
    ({"code": "model_not_found"}, "model_not_found", None),
    ({"code": "permission_denied"}, "permission_denied", None),
    ({"status_code": 403}, "stream_error", 403),
])
async def test_stream_error_message_cannot_discard_metadata(shape, message_fields, detail, code, status):
    detail = {**detail, **message_fields}
    if shape == "flat":
        events = [event("error", **detail)]
    elif shape == "nested":
        events = [event("error", error=detail)]
    else:
        events = [
            event("response.created", response={"id": "test-response"}),
            event("response.failed", response={"error": detail}),
        ]
    response = httpx.Response(200, text=sse(events))
    try:
        with pytest.raises(CodexStreamError) as raised:
            [item async for item in codex_module._decode_response(response)]
        assert (raised.value.code, raised.value.status_code) == (code, status)
        assert str(raised.value) == (f"{code}: stream error" if "code" in detail else "stream error")
    finally:
        await response.aclose()


@pytest.mark.asyncio
async def test_codex_stop_reason_persisted_on_assistant_message(
    tmp_path: Path,
) -> None:
    client = client_for(sse(message_stream()))
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
        base_url="https://test.invalid/codex/responses",
    )
    store = ConversationStore(tmp_path / "sessions")

    async for _ in AgentLoop(
        backend, store, skill_catalog=SkillCatalog.empty()
    ).run_turn("hi", origin=MessageOrigin.USER):
        pass

    assistant = branch_messages(store)[-1]
    assert assistant.role is MessageRole.ASSISTANT
    assert assistant.metadata["stop_reason"] == "end_turn"
    assert assistant.metadata["output_tokens"] == 2
    await client.aclose()


def test_codex_serializes_thinking_only_message_then_nudge() -> None:
    from zeta.runtime.loop.empty_turn import build_nudge_message

    payload = build_responses_payload(
        [
            Message(MessageRole.USER, [TextContent("run")]),
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent("private plan", "enc-sig")],
            ),
            build_nudge_message(),
        ],
        [],
        model="codex-test",
    )

    items = payload["input"]
    reasoning = [
        item
        for item in items
        if isinstance(item, dict) and item.get("type") == "reasoning"
    ]
    assert len(reasoning) == 1
    assert reasoning[0]["encrypted_content"] == "enc-sig"
    user_items = [item for item in items if item.get("role") == "user"]
    assert any(
        "ended your turn" in block.get("text", "")
        for item in user_items
        for block in item["content"]
    )


@pytest.mark.asyncio
async def test_response_failed_server_error_is_retryable() -> None:
    response = httpx.Response(
        200,
        text=sse(
            [
                event("response.created", response={"id": "resp-1"}),
                event(
                    "response.failed",
                    response={"error": {"code": "server_error", "message": "secret provider text"}},
                ),
            ]
        ),
    )
    try:
        with pytest.raises(CodexStreamError) as raised:
            [item async for item in codex_module._decode_response(response)]
        assert raised.value.retryable is True
        assert raised.value.code == "server_error"
    finally:
        await response.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "safe_code"), [
    ("server_error", "server_error"), ("cyber_policy", "cyber_policy"),
    pytest.param("sk-provider-supplied-secret" * 400, "unknown", id="unsafe-code"),
])
async def test_response_failed_diagnostic_records_structured_context(
    tmp_path: Path, code: str, safe_code: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = threading.get_ident()
    write_threads: list[int] = []
    write = stream_diagnostics.write_stream_diagnostic

    def record_write_thread(path, record):
        write_threads.append(threading.get_ident())
        return write(path, record)

    # test-contract: seam observe the actual diagnostic write thread without replacing the write.
    monkeypatch.setattr(stream_diagnostics, "write_stream_diagnostic", record_write_thread)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(
                [
                    event("response.created", response={"id": "resp-diag"}),
                    event(
                        "response.failed",
                        response={
                            "error": {
                                "code": code,
                                "status_code": 400,
                                "message": "raw provider message must not be logged",
                            }
                        },
                    ),
                ]
            ),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
        diagnostics_path=tmp_path / "diagnostics.jsonl",
    )
    with pytest.raises(CodexStreamError):
        [item async for item in backend.complete([], [], control=completion_control())]
    records = [json.loads(line) for line in (tmp_path / "diagnostics.jsonl").read_text().splitlines()]
    assert len(records) == 1
    record = records[0]
    assert record["model"] == DEFAULT_CODEX_MODEL
    assert record["provider"] == "codex"
    assert record["code"] == safe_code
    assert record["status"] == 400
    assert record["response_id"] == "resp-diag"
    assert record["terminal_event_type"] == "response.failed"
    assert record["last_event_type"] == "response.failed"
    assert record["stream_age_seconds"] >= 0
    assert record["event_count"] == 2
    assert record["attempt"] == 1
    assert record["will_retry"] is False
    serialized = (tmp_path / "diagnostics.jsonl").read_text()
    assert "raw provider message" not in serialized
    assert "sk-provider-supplied-secret" not in serialized
    await client.aclose()
    assert len(write_threads) == 1 and write_threads[0] != loop_thread


@pytest.mark.asyncio
async def test_diagnostic_records_actual_retry_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = iter([10.0, 11.5])
    monkeypatch.setattr(codex_module, "monotonic", lambda: next(clock), raising=False)

    async def after_tool_handler(request: httpx.Request) -> httpx.Response:
        events = tool_stream()[:-1] + [
            event(
                "response.failed",
                response={"error": {"code": "server_error", "message": "failed"}},
            )
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(events),
            request=request,
        )

    path = tmp_path / "after-tool.jsonl"
    client = httpx.AsyncClient(transport=httpx.MockTransport(after_tool_handler))
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex.json"),
        diagnostics_path=path,
    )
    with pytest.raises(CodexStreamError):
        [item async for item in backend.complete([], [], control=completion_control())]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["retryable"] is True
    assert records[0]["will_retry"] is False
    assert records[0]["stream_age_seconds"] == 1.5
    await client.aclose()

    async def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(
                [
                    event("response.created", response={"id": "failed"}),
                    event(
                        "response.failed",
                        response={"error": {"code": "server_error", "message": "failed"}},
                    ),
                ]
            ),
            request=request,
        )

    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("zeta.providers.transport.asyncio.sleep", no_sleep)
    monkeypatch.setattr(codex_module, "monotonic", lambda: 20.0, raising=False)
    exhausted_path = tmp_path / "exhausted.jsonl"
    client = httpx.AsyncClient(transport=httpx.MockTransport(fail_handler))
    backend = CodexBackend(
        client=client,
        token_store=store_for(tmp_path / "codex-exhausted.json"),
        diagnostics_path=exhausted_path,
    )
    with pytest.raises(CodexStreamError):
        [item async for item in backend.complete([], [], control=completion_control())]
    exhausted = [json.loads(line) for line in exhausted_path.read_text().splitlines()]
    assert len(exhausted) == 5
    assert [record["will_retry"] for record in exhausted] == [True] * 4 + [False]
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["flat", "nested", "failed"])
@pytest.mark.parametrize("detail,retryable", [
    ({"code": "server_is_overloaded"}, True),
    ({"code": "slow_down"}, True),
    ({"code": "model_not_found"}, False),
    ({"code": "context_length_exceeded"}, False),
])
async def test_codex_overload_stream_errors_are_retryable(shape, detail, retryable):
    detail = {**detail, "message": "busy"}
    if shape == "flat":
        events = [event("error", **detail)]
    elif shape == "nested":
        events = [event("error", error=detail)]
    else:
        events = [
            event("response.created", response={"id": "test-response"}),
            event("response.failed", response={"error": detail}),
        ]
    response = httpx.Response(200, text=sse(events))
    try:
        with pytest.raises(CodexStreamError) as raised:
            [item async for item in codex_module._decode_response(response)]
        assert raised.value.retryable is retryable
        assert (raised.value.retry_reason == "overloaded_error") is retryable
    finally:
        await response.aclose()


def _invalid_request_failed(detail: str) -> list[dict[str, object]]:
    return [
        event("response.created", response={"id": "response-test"}),
        event(
            "response.failed",
            response={"error": {"code": "invalid_request_error", "message": detail}},
        ),
    ]


@pytest.mark.asyncio
async def test_pre_output_invalid_request_retries_once_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = (
            _invalid_request_failed("codex upstream incident marker")
            if len(requests) == 1
            else message_stream()
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    conversation = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        CodexBackend(client=client, token_store=store_for(tmp_path / "codex.json")),
        conversation,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = [item async for item in loop.run_turn("hi", origin=MessageOrigin.USER)]

        assert len(requests) == 2
        assert [item.type for item in events].count(StreamEventType.RETRY) == 1
        assert not any(item.type is StreamEventType.ERROR for item in events)
        messages = branch_messages(conversation)
        assert messages[-1].content == [TextContent("hello")]
        assert all("turn_error" not in (message.metadata or {}) for message in messages)
    finally:
        await loop.close()
        conversation.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_two_pre_output_invalid_request_failures_end_turn_with_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(_invalid_request_failed("codex upstream incident marker")),
            request=request,
        )

    diagnostics = tmp_path / "stream-diagnostics.jsonl"
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    conversation = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        CodexBackend(
            client=client,
            token_store=store_for(tmp_path / "codex.json"),
            diagnostics_path=diagnostics,
        ),
        conversation,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = [item async for item in loop.run_turn("hi", origin=MessageOrigin.USER)]

        assert len(requests) == 2
        assert any(item.type is StreamEventType.ERROR for item in events)
        turn_error = branch_messages(conversation)[-1].metadata["turn_error"]
        assert turn_error["code"] == "invalid_request_error"
        records = [json.loads(line) for line in diagnostics.read_text().splitlines()]
        assert [record["code"] for record in records] == [
            "invalid_request_error",
            "invalid_request_error",
        ]
        assert [record["will_retry"] for record in records] == [True, False]
        # the provider's free-text detail is never logged, only the structured code
        assert "codex upstream incident marker" not in diagnostics.read_text()
    finally:
        await loop.close()
        conversation.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_invalid_request_failure_after_output_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = [
            event("response.created", response={"id": "response-test"}),
            event(
                "response.output_item.added",
                output_index=0,
                item={"type": "message", "id": "message-test", "role": "assistant"},
            ),
            event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "output_text"},
            ),
            event(
                "response.output_text.delta",
                output_index=0,
                content_index=0,
                delta="partial",
            ),
            event(
                "response.failed",
                response={
                    "error": {
                        "code": "invalid_request_error",
                        "message": "codex upstream incident marker",
                    }
                },
            ),
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(stream),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    conversation = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        CodexBackend(client=client, token_store=store_for(tmp_path / "codex.json")),
        conversation,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = [item async for item in loop.run_turn("hi", origin=MessageOrigin.USER)]

        assert len(requests) == 1
        assert all(item.type is not StreamEventType.RETRY for item in events)
        assert any(item.type is StreamEventType.ERROR for item in events)
    finally:
        await loop.close()
        conversation.close()
        await client.aclose()
