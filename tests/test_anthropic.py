
from tests.support.branch_reads import branch_entries, branch_messages

from tests.support.owned import await_or_fail
from zeta.skills import SkillCatalog

import asyncio
import base64
import errno
import os
from collections.abc import AsyncIterator
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from tests.support.completion import completion_control

import zeta.providers.anthropic as anthropic_module
import zeta.providers.stream_diagnostics as diagnostics_module
from zeta.core.context import ContextAssembler
from tests.support.credentials import anthropic_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.runtime.loop import AgentLoop
from zeta.core.store import ConversationStore
from zeta.oauth import error_body_excerpt
from zeta.prompts import load_identity
from zeta.providers.anthropic_payload import ANTHROPIC_MAX_BASE64_CHARACTERS
from zeta.providers.factory import credential_store
from zeta.providers.anthropic import (
    AnthropicApiKeyCredential,
    AnthropicAuthError,
    AnthropicBackend,
    AnthropicHTTPError,
    AnthropicStreamError,
    OAuthTokens,
    build_authorization_url,
    build_messages_payload,
    model_output_limits,
)
from zeta.protocol.types import HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER
from zeta.providers.completion import (
    MAX_PROVIDER_ATTEMPTS,
    MAX_PROVIDER_RETRY_SECONDS,
)
from zeta.media.images import image_dimensions
from zeta.protocol.types import (
    MessageOrigin,
    with_message_origin,
    Message,
    MessageRole,
    ImageContent,
    RedactedThinkingContent,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

SSE = """event: message_start
data: {"type":"message_start","message":{"id":"msg-1","model":"claude-test","role":"assistant","usage":{"input_tokens":12}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hello"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}

event: message_stop
data: {"type":"message_stop"}
"""


def test_tool_argument_deltas_parse_only_at_message_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads = 0
    original_loads = anthropic_module.json.loads

    def counting_loads(value, *args, **kwargs):
        nonlocal loads
        loads += 1
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(anthropic_module.json, "loads", counting_loads)
    blocks: dict[int, anthropic_module._BlockState] = {}
    active: set[int] = set()
    stopped: set[int] = set()
    usage: dict[str, object] = {}
    anthropic_module._translate_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "call-1", "name": "write"},
        },
        blocks,
        active,
        stopped,
        usage,
    )
    parts = ['{"content":"', "x" * 100, '"}']
    events = [
        anthropic_module._translate_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": part},
            },
            blocks,
            active,
            stopped,
            usage,
        )
        for part in parts
    ]
    assert loads == 0
    assert [event.tool_call.arguments for event in events if event and event.tool_call] == [
        {},
        {},
        {},
    ]
    anthropic_module._translate_event(
        "content_block_stop",
        {"type": "content_block_stop", "index": 0},
        blocks,
        active,
        stopped,
        usage,
    )
    finished = anthropic_module._translate_event(
        "message_stop", {"type": "message_stop"}, blocks, active, stopped, usage
    )
    assert loads == 1
    assert finished is not None and finished.message is not None
    assert finished.message.content[0].tool_call.arguments == {"content": "x" * 100}


def request_payload(
    messages: list[Message], tool_schemas: list[dict[str, object]]
) -> dict[str, object]:
    return anthropic_module.build_request_payload(
        messages,
        tool_schemas,
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )


def request_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def client_for(handler):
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


def png_block(*, caption: str | None = None, data: bytes | None = None) -> dict[str, object]:
    png = data or bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    )
    block: dict[str, object] = {
        "type": "image",
        "data": base64.b64encode(png).decode(),
        "mimeType": "image/png",
    }
    if caption is not None:
        block["caption"] = caption
    return block


def webp_data(chunk_type: bytes, chunk_data: bytes) -> bytes:
    chunk = (
        chunk_type
        + len(chunk_data).to_bytes(4, "little")
        + chunk_data
        + (b"\x00" if len(chunk_data) % 2 else b"")
    )
    body = b"WEBP" + chunk
    return b"RIFF" + len(body).to_bytes(4, "little") + body


@pytest.mark.parametrize(
    ("chunk_type", "chunk_data", "dimensions"),
    [
        (b"VP8X", b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", (1, 1)),
        (b"VP8L", b"/\x00\x00\x00\x00", (1, 1)),
        (b"VP8 ", b"\x00\x00\x00\x9d\x01\x2a\x01\x00\x01\x00", (1, 1)),
    ],
)
def test_image_dimensions_supports_webp_headers(
    chunk_type: bytes, chunk_data: bytes, dimensions: tuple[int, int]
) -> None:
    data = webp_data(chunk_type, chunk_data)
    block = {
        "type": "image",
        "data": base64.b64encode(data).decode(),
        "mimeType": "image/webp",
    }
    assert image_dimensions(block) == dimensions


def test_anthropic_replays_removed_tool_call_and_result() -> None:
    call_id = "agent-wait-call-1"
    messages = [
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall(call_id, "agent_wait", {"handles": ["h1"]}))],
        ),
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(call_id, "completed"),
        ),
    ]

    payload = request_payload(
        messages,
        [{"name": "bash", "description": "run a command", "input_schema": {"type": "object"}}],
    )
    blocks = payload["messages"]
    assert blocks[0]["content"][0] == {
        "type": "tool_use", "id": call_id, "name": "agent_wait", "input": {"handles": ["h1"]}
    }
    assert blocks[1]["content"][0]["type"] == "tool_result"
    assert blocks[1]["content"][0]["tool_use_id"] == call_id
    assert blocks[1]["content"][0]["content"] == "completed"
    assert all(tool["name"] != "agent_wait" for tool in payload["tools"])


def test_anthropic_sends_valid_image_without_dimensions_natively() -> None:
    block = {
        "type": "image",
        "data": base64.b64encode(b"\xff\xd8\xff").decode(),
        "mimeType": "image/jpeg",
    }
    payload = build_messages_payload(
        [Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "stale", content_blocks=[block]))],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    content = payload["messages"][0]["content"][0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "image"


def test_anthropic_falls_back_for_oversized_image_dimensions() -> None:
    data = bytearray(bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    ))
    data[16:20] = (8001).to_bytes(4, "big")
    block = png_block(data=bytes(data))
    payload = build_messages_payload(
        [Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "stale", content_blocks=[block]))],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    content = payload["messages"][0]["content"][0]["content"]
    assert isinstance(content, str)
    assert "dimensions are 8001x1" in content
    assert "limit is 3000x3000" in content


def test_anthropic_sends_supported_tool_images_as_native_blocks() -> None:
    payload = build_messages_payload(
        [
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult(
                    "call-1",
                    "stale",
                    content_blocks=[
                        {"type": "text", "text": "answer", "truncated": False, "full_size": 6},
                        png_block(caption="plot"),
                    ],
                ),
            )
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    content = payload["messages"][0]["content"][0]["content"]
    assert content[0] == {"type": "text", "text": "answer"}
    assert content[1] == {"type": "text", "text": "caption: plot"}
    assert content[2]["type"] == "image"
    assert content[2]["source"]["media_type"] == "image/png"


@pytest.mark.parametrize(
    ("block", "note"),
    [
        (png_block(data=b"x" * (ANTHROPIC_MAX_BASE64_CHARACTERS + 1)), "limit is"),
        ({**png_block(), "mimeType": "image/tiff"}, "unsupported media type"),
    ],
)
def test_anthropic_falls_back_for_images_outside_native_limits(
    block: dict[str, object], note: str
) -> None:
    payload = build_messages_payload(
        [Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "stale", content_blocks=[block]))],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    content = payload["messages"][0]["content"][0]["content"]
    assert isinstance(content, str)
    assert note in content
    assert block["data"] not in content


@pytest.mark.asyncio
async def test_stream_maps_thinking_text_usage_and_stops_at_one_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_ANTHROPIC_OAUTH_COMPAT", raising=False)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(
        client=client,
        token_store=store,
        base_url="https://test.invalid/v1/messages",
    )

    events = [
        event
        async for event in backend.complete(
            [
                Message(MessageRole.SYSTEM, [TextContent("keep this system prompt")]),
                Message(MessageRole.USER, [TextContent("hi")]),
            ],
            [],
        control=completion_control())
    ]

    assert len(requests) == 1
    assert requests[0].headers["authorization"] == "Bearer access-test"
    assert "x-api-key" not in requests[0].headers
    assert "x-app" not in requests[0].headers
    assert requests[0].headers["user-agent"] == "zeta/0.1"
    request_payload = json.loads(requests[0].content)
    assert not any(
        block["text"].startswith("x-anthropic-billing-header:")
        for block in request_payload["system"]
    )
    assert request_payload["model"] == "claude-sonnet-4-6"
    assert request_payload["max_tokens"] == 128000
    assert request_payload["thinking"] == {
        "type": "enabled",
        "budget_tokens": 64000,
    }
    assert "interleaved-thinking-2025-05-14" in requests[0].headers["anthropic-beta"]
    assert request_payload["system"][0]["text"] == "You are Claude Code, Anthropic's official CLI for Claude."
    assert request_payload["system"][1]["text"] == "keep this system prompt"
    assert [event.type for event in events] == [
        StreamEventType.MESSAGE_START,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
    ]
    assert events[-1].data["usage"] == {
        "input_tokens": 12,
        "output_tokens": 4,
    }
    assert events[-1].message is not None
    assert events[-1].message.content == [
        ThinkingContent("plan", "sig-1"),
        TextContent("hello"),
    ]
    assert not (tmp_path / "logs" / "stream-diagnostics.jsonl").exists()
    await client.aclose()


def test_explicit_max_tokens_derives_thinking_budget(tmp_path: Path) -> None:
    store = anthropic_credentials(tmp_path / "zeta.json")
    backend = AnthropicBackend(
        model="claude-opus-4-8",
        max_tokens=32_768,
        token_store=store,
    )

    assert backend.max_tokens == 32_768
    assert backend.thinking_budget == 16_384


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-sonnet-5-5", (16_384, 8_192)),
        ("claude-sonnet-5-preview", (16_384, 8_192)),
        ("claude-opus-4-5-preview", (16_384, 8_192)),
        ("claude-sonnet-4-5-20250929", (64_000, 32_000)),
        ("claude-haiku-4-5-20251001", (64_000, 32_000)),
    ],
)
def test_model_output_limits_match_only_known_model_ids(
    model: str, expected: tuple[int, int]
) -> None:
    assert model_output_limits(model) == expected


@pytest.mark.asyncio
async def test_request_body_uses_model_output_limit(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=SSE
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(
        model="claude-opus-4-8", client=client, token_store=store
    )
    _ = [
        event
        async for event in backend.complete(
            [Message(MessageRole.USER, [TextContent("hi")])],
            [],
            control=completion_control(),
        )
    ]
    payload = json.loads(requests[0].content)
    assert payload["max_tokens"] == 128_000
    assert payload["thinking"]["budget_tokens"] == 64_000
    await client.aclose()


@pytest.mark.asyncio
async def test_request_body_keeps_default_limit_for_unknown_model(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=SSE
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(
        model="claude-unknown-9", client=client, token_store=store
    )
    _ = [
        event
        async for event in backend.complete(
            [Message(MessageRole.USER, [TextContent("hi")])],
            [],
            control=completion_control(),
        )
    ]
    payload = json.loads(requests[0].content)
    assert payload["max_tokens"] == 16_384
    assert payload["thinking"]["budget_tokens"] == 8_192
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_oauth_compat_is_opt_in_and_adds_only_oauth_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "1")
    client = client_for(handler)
    await anext(
        AnthropicBackend(client=client, token_store=store).complete(
            [Message(MessageRole.USER, [TextContent("abcdefghijklmnopqrstuv")])], []
        , control=completion_control())
    )
    payload = json.loads(requests[0].content)
    assert payload["system"][0]["text"].startswith("x-anthropic-billing-header:")
    assert payload["system"][1]["text"] == "You are Claude Code, Anthropic's official CLI for Claude."
    assert "cache_control" not in payload["system"][0]
    assert payload["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "abcdefghijklmnopqrstuv",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        }
    ]
    assert requests[0].headers["x-app"] == "cli"
    assert requests[0].headers["user-agent"] == "claude-cli/2.1.280"
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_oauth_compat_keeps_billing_block_after_typed_turns_are_evicted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Eviction can leave only assistant notes, tool results, and harness
    # notifications. A notification wake turn must still carry the billing
    # block; without it Anthropic answered HTTP 400 "Third-party apps now draw
    # from your extra usage" on every wake turn in a long Phoebe session.
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "1")
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=SSE
        )

    notification = "Background updates only. A child agent finished its work."
    client = client_for(handler)
    backend = AnthropicBackend(client=client, token_store=store)
    _ = [
        event
        async for event in backend.complete(
            [
                Message(MessageRole.SYSTEM, [TextContent("system prompt")]),
                Message(MessageRole.ASSISTANT, [TextContent("[evicted range] seq 1-90")]),
                Message(
                    MessageRole.SYSTEM,
                    [TextContent(notification)],
                    metadata={"zeta_event": "agent_notifications"},
                ),
            ],
            [],
        control=completion_control())
    ]
    system = json.loads(requests[0].content)["system"]
    wire_text = json.loads(requests[0].content)["messages"][-1]["content"][0]["text"]
    assert wire_text.endswith(notification)
    assert system[0]["text"] == anthropic_module.build_billing_header_value(wire_text)
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_oauth_compat_without_user_text_omits_billing_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "1")
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=SSE
        )

    client = client_for(handler)
    backend = AnthropicBackend(client=client, token_store=store)
    _ = [event async for event in backend.complete([], [], control=completion_control())]
    system = json.loads(requests[0].content)["system"]
    assert len(system) == 1
    assert system[0]["text"] == "You are Claude Code, Anthropic's official CLI for Claude."
    await client.aclose()


async def _oauth_compat_system_block(
    tmp_path: Path, **backend_kwargs: object
) -> list[dict]:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    try:
        await anext(
            AnthropicBackend(client=client, token_store=store, **backend_kwargs).complete(
                [Message(MessageRole.USER, [TextContent("abcdefghijklmnopqrstuv")])],
                [],
                control=completion_control(),
            )
        )
    finally:
        await client.aclose()
    return json.loads(requests[0].content)["system"], requests[0]


@pytest.mark.asyncio
async def test_oauth_compat_setting_enables_billing_block_without_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_ANTHROPIC_OAUTH_COMPAT", raising=False)
    system, request = await _oauth_compat_system_block(
        tmp_path, oauth_compat_setting=True
    )
    assert system[0]["text"].startswith("x-anthropic-billing-header:")
    assert request.headers["x-app"] == "cli"
    assert request.headers["user-agent"] == "claude-cli/2.1.280"


@pytest.mark.asyncio
async def test_oauth_compat_setting_off_adds_no_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_ANTHROPIC_OAUTH_COMPAT", raising=False)
    system, request = await _oauth_compat_system_block(
        tmp_path, oauth_compat_setting=False
    )
    assert not any(
        block["text"].startswith("x-anthropic-billing-header:") for block in system
    )
    assert "x-app" not in request.headers
    assert request.headers["user-agent"] == "zeta/0.1"


@pytest.mark.asyncio
async def test_oauth_compat_env_one_overrides_setting_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "1")
    system, _ = await _oauth_compat_system_block(tmp_path, oauth_compat_setting=False)
    assert system[0]["text"].startswith("x-anthropic-billing-header:")


@pytest.mark.asyncio
async def test_oauth_compat_env_zero_overrides_setting_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "0")
    system, request = await _oauth_compat_system_block(
        tmp_path, oauth_compat_setting=True
    )
    assert not any(
        block["text"].startswith("x-anthropic-billing-header:") for block in system
    )
    assert request.headers["user-agent"] == "zeta/0.1"


@pytest.mark.asyncio
async def test_oauth_compat_setting_never_applies_to_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_ANTHROPIC_OAUTH_COMPAT", raising=False)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    client = client_for(handler)
    try:
        _ = [
            event
            async for event in AnthropicBackend(
                client=client,
                token_store=AnthropicApiKeyCredential("sk-ant-test-key"),
                oauth_compat_setting=True,
            ).complete([], [], control=completion_control())
        ]
    finally:
        await client.aclose()
    system = json.loads(requests[0].content)["system"]
    assert not any(
        block["text"].startswith("x-anthropic-billing-header:") for block in system
    )
    assert requests[0].headers["user-agent"] == "zeta/0.1"


def test_api_key_credential_repr_hides_key() -> None:
    credential = AnthropicApiKeyCredential("sk-ant-secret-key")

    assert "sk-ant-secret-key" not in repr(credential)


@pytest.mark.asyncio
async def test_agent_loop_sends_one_zeta_identity_after_oauth_spoof(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(
        client=client,
        token_store=store,
        base_url="https://test.invalid/v1/messages",
    )
    loop = AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty())

    async for _ in loop.run_turn("hi", origin=MessageOrigin.USER):
        pass

    payload = json.loads(requests[0].content)
    assert payload["system"][0]["text"] == "You are Claude Code, Anthropic's official CLI for Claude."
    assert payload["system"][1]["text"] == load_identity(catalog=SkillCatalog.empty())
    assert sum(block["text"].startswith("You are zeta") for block in payload["system"]) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_preserves_anthropic_cache_usage_fields(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE.replace(
                '"input_tokens":12',
                '"input_tokens":12,"cache_read_input_tokens":8,'
                '"cache_creation_input_tokens":2',
            ),
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            base_url="https://test.invalid/v1/messages",
        ).complete([], [], control=completion_control())
    ]

    assert events[-1].data["usage"] == {
        "input_tokens": 12,
        "cache_read_input_tokens": 8,
        "cache_creation_input_tokens": 2,
        "output_tokens": 4,
    }
    await client.aclose()


@pytest.mark.asyncio
async def test_api_key_credential_sends_x_api_key_without_oauth_beta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_ANTHROPIC_OAUTH_COMPAT", "1")
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=AnthropicApiKeyCredential("sk-ant-test-key"),
            diagnostics_path=tmp_path / "stream-diagnostics.jsonl",
            base_url="https://test.invalid/v1/messages",
        ).complete([], [], control=completion_control())
    ]

    assert len(requests) == 1
    assert requests[0].headers["x-api-key"] == "sk-ant-test-key"
    assert "authorization" not in requests[0].headers
    assert "x-app" not in requests[0].headers
    assert requests[0].headers["user-agent"] == "zeta/0.1"
    payload = json.loads(requests[0].content)
    assert payload["system"][0]["text"] == "You are Claude Code, Anthropic's official CLI for Claude."
    assert not any(
        block["text"].startswith("x-anthropic-billing-header:")
        for block in payload["system"]
    )
    beta = requests[0].headers["anthropic-beta"]
    assert "oauth-2025-04-20" not in beta
    assert "claude-code-20250219" in beta
    assert "interleaved-thinking-2025-05-14" in beta
    assert events[-1].type is StreamEventType.MESSAGE_END
    await client.aclose()


@pytest.mark.asyncio
async def test_api_key_401_fails_loudly_without_refresh_attempt(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            401, json={"error": {"message": "invalid x-api-key"}}, request=request
        )

    client = client_for(handler)
    with pytest.raises(AnthropicAuthError, match="check ANTHROPIC_API_KEY"):
        [
            event
            async for event in AnthropicBackend(
                client=client,
                token_store=AnthropicApiKeyCredential("sk-ant-bad-key"),
                diagnostics_path=tmp_path / "stream-diagnostics.jsonl",
            ).complete([], [], control=completion_control())
        ]

    assert len(requests) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_persistent_503_bounded_total_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            503,
            headers={"retry-after": "0"},
            json={"error": {"message": "unavailable"}},
            request=request,
        )

    async def no_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    monkeypatch.setattr("zeta.runtime.loop._completion.asyncio.sleep", no_sleep)
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    loop = AgentLoop(
        AnthropicBackend(client=client, token_store=store),
        ConversationStore(tmp_path / "session"),
        skill_catalog=SkillCatalog.empty(),
    )

    events = [event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)]

    assert 1 < len(requests) <= MAX_PROVIDER_ATTEMPTS
    assert sum(sleeps) <= MAX_PROVIDER_RETRY_SECONDS
    assert events[-2].type is StreamEventType.ERROR
    await client.aclose()


@pytest.mark.asyncio
async def test_long_rate_limit_enters_hold_and_reprobes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    waits: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "524749"},
                json={"error": {"message": "busy"}},
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    async def fake_wait(delay: float) -> None:
        waits.append(delay)

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(client=client, token_store=store)
    backend._completion_wait = fake_wait
    events: list[StreamEvent] = []
    outcome = "completed"
    try:
        async for event in backend.complete([], [], control=completion_control()):
            events.append(event)
    except AnthropicHTTPError as exc:
        outcome = f"failed: {exc}"
    finally:
        await client.aclose()
    text = "".join(
        event.delta or ""
        for event in events
        if event.type is StreamEventType.MESSAGE_UPDATE
    )

    assert (outcome, text) == ("completed", "hello"), "the turn must survive a long Retry-After"
    assert len(requests) == 2
    hold = next(event for event in events if event.type is StreamEventType.RETRY)
    assert hold.data["kind"] == "provider_rate_limit_hold"
    assert hold.data["delay"] == 300
    assert hold.data["retry_after"] == 524749
    # the credential file is checked every 5 s; nothing changed, so the full 300 s passed
    assert sum(waits) == 300 and max(waits) == 5


@pytest.mark.asyncio
async def test_rate_limit_hold_wakes_on_relogin(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    waits: list[float] = []
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "524749"},
                json={"error": {"message": "busy"}},
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    async def relogin_during_wait(delay: float) -> None:
        waits.append(delay)
        if len(waits) == 1:
            store.save(OAuthTokens("access-after-relogin", "refresh-new", 4_000_000_000))

    client = client_for(handler)
    backend = AnthropicBackend(client=client, token_store=store)
    backend._completion_wait = relogin_during_wait
    events: list[StreamEvent] = []
    outcome = "completed"
    try:
        async for event in backend.complete([], [], control=completion_control()):
            events.append(event)
    except AnthropicHTTPError as exc:
        outcome = f"failed: {exc}"
    finally:
        await client.aclose()

    assert outcome == "completed"
    assert waits == [5], "a re-login must end the hold at the next 5 s check"
    assert requests[-1].headers["authorization"] == "Bearer access-after-relogin"
    assert any(event.delta == "hello" for event in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504, 529])
async def test_each_retryable_status_retries_before_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(status_code, json={"error": {"message": "busy"}}, request=request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=SSE, request=request)

    async def no_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            diagnostics_path=tmp_path / "logs" / "stream-diagnostics.jsonl",
        ).complete([], [], control=completion_control())
    ]

    assert len(requests) == 2
    assert len(sleeps) == 1
    assert [event.type for event in events].count(StreamEventType.RETRY) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_retry_exhaustion_records_class_only_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503, json={"error": {"message": "secret"}}, request=request)

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(diagnostics_module, "fd_diagnostics", dict)
    diagnostics_path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(AnthropicHTTPError, match="503"):
        [
            event
            async for event in AnthropicBackend(
                client=client,
                token_store=store,
                diagnostics_path=diagnostics_path,
            ).complete([], [], control=completion_control())
        ]

    assert len(requests) == 5
    records = [json.loads(line) for line in diagnostics_path.read_text().splitlines()]
    assert records == [
        {
            "timestamp": records[0]["timestamp"],
            "provider": "claude",
            "cause": "zeta.providers.anthropic_errors.AnthropicHTTPError",
            "retries": 4,
            "decision": "budget-exhausted",
        }
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_401_refresh_then_retryable_failure_uses_retry_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    statuses = iter((401, 503, 200))
    refreshes = 0
    token_url = "https://test.invalid/token"

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes
        if str(request.url) == token_url:
            refreshes += 1
            return httpx.Response(200, json={"access_token": "fresh-access", "expires_in": 3600})
        status_code = next(statuses)
        if status_code == 200:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=SSE, request=request)
        return httpx.Response(status_code, json={"error": {"message": "busy"}}, request=request)

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    store = anthropic_credentials(tmp_path / "zeta.json", token_url=token_url)
    store.save(OAuthTokens("stale-access", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())
    ]

    assert refreshes == 1
    assert len([event for event in events if event.type is StreamEventType.RETRY]) == 1
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 403, 404, 422])
async def test_non_retryable_status_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code, json={"error": {"message": "invalid"}}, request=request)

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises((AnthropicHTTPError, AnthropicAuthError)):
        [
            event
            async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())
        ]

    assert len(requests) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_ctrl_c_aborts_retry_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503, json={"error": {"message": "busy"}}, request=request)

    async def abort_wait(delay: float) -> None:
        del delay
        raise asyncio.CancelledError()

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", abort_wait)
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(asyncio.CancelledError):
        [
            event
            async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())
        ]

    assert len(requests) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_tool_call_delta_and_single_completion_boundary(tmp_path: Path) -> None:
    stream = """event: message_start
data: {"type":"message_start","message":{"id":"msg-2","usage":{"input_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tool-1","name":"read","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}

event: message_stop
data: {"type":"message_stop"}
"""

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            base_url="https://test.invalid/v1/messages",
        ).complete([], [], control=completion_control())
    ]

    assert len([event for event in events if event.type is StreamEventType.MESSAGE_END]) == 1
    assert events[-1].message is not None
    assert events[-1].message.content == [
        ToolUseContent(ToolCall("tool-1", "read", {"path": "README.md"}))
    ]
    await client.aclose()


@pytest.mark.asyncio
async def test_expired_claude_login_refreshes_into_zeta_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude_path = tmp_path / "claude" / ".credentials.json"
    claude_path.parent.mkdir()
    claude_path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "expired-access",
                    "refreshToken": "refresh-test",
                    "expiresAt": 1,
                }
            }
        )
    )
    original_claude_credentials = claude_path.read_text()
    token_requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        token_requests.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": "refreshed-access",
                "refresh_token": "refreshed-refresh",
                "expires_in": 3600,
            },
            request=request,
        )

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_path.parent))
    (tmp_path / "zeta").mkdir(mode=0o700)
    store = anthropic_credentials(
        tmp_path / "zeta" / "anthropic.json",
        token_url="https://test.invalid/oauth/token",
    )
    client = client_for(handler)

    assert await store.access_token(client) == "refreshed-access"
    assert len(token_requests) == 1
    assert store.read() is not None
    assert oct(store.path.stat().st_mode & 0o777) == "0o600"
    assert claude_path.read_text() == original_claude_credentials
    await client.aclose()


def test_payload_caches_latest_conversation_block_and_stable_prefix() -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable")]),
            Message(
                MessageRole.ASSISTANT,
                [
                    TextContent("previous answer"),
                    ThinkingContent("private plan", "signature"),
                ],
            ),
            Message(MessageRole.USER, [TextContent("run")]),
        ],
        [{"name": "read", "description": "read a file", "parameters": {"type": "object"}}],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["tools"][0]["input_schema"] == {"type": "object"}
    assert payload["messages"][-1]["role"] == "user"
    assert payload["messages"][-1]["content"][0]["text"] == "run"
    assert payload["messages"][-1]["content"][0]["cache_control"] == {
        "type": "ephemeral", "ttl": "1h"
    }
    assert "cache_control" not in payload["messages"][-2]["content"][0]
    assert "cache_control" not in payload["messages"][-2]["content"][1]


def test_anthropic_oauth_compat_billing_header_is_versioned_snapshot() -> None:
    assert anthropic_module.build_billing_header_value("abcdefghijklmnopqrstuv") == (
        "x-anthropic-billing-header: cc_version=2.1.280.c6d; "
        "cc_entrypoint=sdk-cli; cch=00000;"
    )
    assert anthropic_module.build_billing_header_value("") is None


def test_anthropic_oauth_compat_fingerprint_uses_first_original_user_message() -> None:
    messages = [
        Message(
            MessageRole.USER,
            [TextContent("harness metadata")],
            metadata={"zeta_event": "agent_notifications"},
        ),
        Message(MessageRole.USER, [ImageContent("iVBORw0KGgo=", "image/png")]),
        Message(
            MessageRole.USER,
            [TextContent("first ✅ user"), TextContent("second block must be ignored")],
        ),
        Message(MessageRole.USER, [TextContent("later user")]),
    ]
    assert anthropic_module._first_user_text(messages) == ""
    messages[1] = Message(MessageRole.USER, [TextContent("first ✅ user")])
    assert anthropic_module._first_user_text(messages) == "first ✅ user"


def test_anthropic_oauth_compat_fingerprint_uses_javascript_utf16_indices() -> None:
    assert anthropic_module.build_billing_header_value("abcd😀efghijklmnop") == (
        "x-anthropic-billing-header: cc_version=2.1.280.bfa; "
        "cc_entrypoint=sdk-cli; cch=00000;"
    )


def test_anthropic_oauth_compat_fingerprint_replaces_high_surrogate_like_node() -> None:
    assert anthropic_module.build_billing_header_value("abcd\ud800efghijklmnop") == (
        "x-anthropic-billing-header: cc_version=2.1.280.ffb; "
        "cc_entrypoint=sdk-cli; cch=00000;"
    )


def test_anthropic_oauth_compat_fingerprint_replaces_low_surrogate_like_node() -> None:
    assert anthropic_module.build_billing_header_value("abcd\udc00efghijklmnop") == (
        "x-anthropic-billing-header: cc_version=2.1.280.ffb; "
        "cc_entrypoint=sdk-cli; cch=00000;"
    )


def test_anthropic_notification_system_message_is_conversational_history() -> None:
    notification = (
        "durable notifications (kind is agent_completion when omitted):\n"
        '{"notification_id":"child-1","text":"done"}'
    )
    payload = build_messages_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
            Message(MessageRole.USER, [TextContent("start")]),
            Message(MessageRole.ASSISTANT, [TextContent("waiting")]),
            Message(MessageRole.SYSTEM, [TextContent(notification)]),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert [block["text"] for block in payload["system"]] == [
        "stable instructions"
    ]
    assert payload["messages"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{notification}",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
    }


def test_anthropic_notification_does_not_accumulate_in_system() -> None:
    notification = (
        "durable notifications (kind is agent_completion when omitted):\n"
        '{"notification_id":"child-1","text":"done"}'
    )
    payload = build_messages_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable instructions")]),
            Message(MessageRole.USER, [TextContent("start")]),
            Message(MessageRole.ASSISTANT, [TextContent("waiting")]),
            Message(MessageRole.SYSTEM, [TextContent(notification)]),
            Message(MessageRole.ASSISTANT, [TextContent("reacted")]),
            Message(MessageRole.USER, [TextContent("next")]),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert [block["text"] for block in payload["system"]] == [
        "stable instructions"
    ]
    assert sum(
        block.get("text")
        == f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{notification}"
        for message in payload["messages"]
        for block in message["content"]
    ) == 1


@pytest.mark.parametrize(
    ("messages", "expected_system", "expected_roles", "expected_texts", "first_type"),
    [
        pytest.param(
            [
                Message(MessageRole.SYSTEM, [TextContent("system")]),
                Message(MessageRole.USER, [TextContent("user")]),
            ],
            ["system"],
            ["user"],
            ["user"],
            "text",
            id="system-user",
        ),
        pytest.param(
            [
                Message(MessageRole.SYSTEM, [TextContent("system-1")]),
                Message(MessageRole.SYSTEM, [TextContent("system-2")]),
                Message(MessageRole.USER, [TextContent("user")]),
            ],
            ["system-1", "system-2"],
            ["user"],
            ["user"],
            "text",
            id="system-system-user",
        ),
        pytest.param(
            [
                Message(MessageRole.SYSTEM, [TextContent("system")]),
                Message(MessageRole.USER, [TextContent("user")]),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            ["system"],
            ["user", "user"],
            ["user", f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            "text",
            id="system-user-system",
        ),
        pytest.param(
            [
                Message(MessageRole.USER, [TextContent("user")]),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            [],
            ["user", "user"],
            ["user", f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            "text",
            id="user-system",
        ),
        pytest.param(
            [
                Message(MessageRole.COMPACTION, [TextContent("summary")]),
                Message(MessageRole.SYSTEM, [TextContent("late")]),
            ],
            [],
            ["user", "user"],
            ["summary", f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            "text",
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
            [],
            ["user", "user"],
            [f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\nlate"],
            "tool_result",
            id="tool-result-system",
        ),
    ],
)
def test_anthropic_system_message_positioning(
    messages: list[Message],
    expected_system: list[str],
    expected_roles: list[str],
    expected_texts: list[str],
    first_type: str,
) -> None:
    payload = build_messages_payload(
        messages,
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert [block["text"] for block in payload.get("system", [])] == expected_system
    assert [message["role"] for message in payload["messages"]] == expected_roles
    assert [
        block["text"]
        for message in payload["messages"]
        for block in message["content"]
        if block.get("type") == "text"
    ] == expected_texts
    assert payload["messages"][0]["content"][0]["type"] == first_type


@pytest.mark.asyncio
async def test_compaction_keeps_stable_cache_prefix_bytes(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("old")]), MessageOrigin.USER))
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("tail")]), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        token_counter=lambda _: 10,
        system_prompt="stable system",
        backend=backend,
    )

    before = await assembler.assemble()
    before_payload = build_messages_payload(
        before,
        [{"name": "read", "parameters": {"type": "object"}}],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )
    after = await assembler.assemble(force=True)
    after_payload = build_messages_payload(
        after,
        [{"name": "read", "parameters": {"type": "object"}}],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    encode = lambda value: json.dumps(
        value, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert encode(
        {"system": before_payload["system"], "tools": before_payload["tools"]}
    ) == encode(
        {"system": after_payload["system"], "tools": after_payload["tools"]}
    )
    assert after_payload["messages"][-1]["content"][0]["cache_control"] == {
        "type": "ephemeral", "ttl": "1h"
    }


def test_anthropic_flattens_non_text_tool_blocks_at_provider_boundary() -> None:
    payload = build_messages_payload(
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
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert payload["messages"][0]["content"][0]["content"] == (
        "[image block] media_type=image/png bytes=5 fallback=invalid image data\n"
        "[resource: file:///tmp/note.txt]"
    )


@pytest.mark.asyncio
async def test_backend_caches_latest_conversation_block(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(
        client=client,
        token_store=store,
        base_url="https://test.invalid/v1/messages",
    )
    events = [
        event
        async for event in backend.complete(
            [
                Message(MessageRole.SYSTEM, [TextContent("stable")]),
                Message(MessageRole.ASSISTANT, [TextContent("previous answer")]),
                Message(MessageRole.USER, [TextContent("run")]),
            ],
            [{"name": "read", "parameters": {"type": "object"}}],
        control=completion_control())
    ]

    del events
    payload = json.loads(requests[0].content)
    assert "cache_control" not in payload["system"][0]
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral", "ttl": "1h"
    }
    assert "cache_control" not in payload["messages"][-2]["content"][-1]
    assert [
        (section_name, index)
        for section_name in ("system", "tools")
        for index, value in enumerate(payload[section_name])
        if "cache_control" in value
    ] == [("system", 1), ("tools", 0)]
    assert [
        (message_index, block_index)
        for message_index, message in enumerate(payload["messages"])
        for block_index, block in enumerate(message["content"])
        if "cache_control" in block
    ] == [(1, 0)]
    await client.aclose()


def _conversation_cache_locations(payload: dict[str, object]) -> list[tuple[int, int]]:
    messages = payload["messages"]
    assert isinstance(messages, list)
    return [
        (message_index, block_index)
        for message_index, message in enumerate(messages)
        for block_index, block in enumerate(message["content"])
        if "cache_control" in block
    ]


def _content_prefix_without_cache_metadata(payload: dict[str, object]) -> bytes:
    marker = b',"cache_control":{"type":"ephemeral","ttl":"1h"}'
    return request_bytes(payload).replace(marker, b"")


def test_tool_loop_advances_cache_breakpoint_without_changing_prior_prefix() -> None:
    messages = [
        Message(MessageRole.SYSTEM, [TextContent("stable")]),
        Message(MessageRole.USER, [TextContent("run")]),
    ]
    first = request_payload(messages, [])
    messages.extend(
        [
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("plan", "signature"),
                    ToolUseContent(ToolCall("call-1", "read", {})),
                ],
            ),
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("call-1", "result one"),
            ),
        ]
    )
    second = request_payload(messages, [])
    messages.extend(
        [
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("call-2", "read", {}))],
            ),
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("call-2", "result two"),
            ),
        ]
    )
    third = request_payload(messages, [])

    assert _conversation_cache_locations(first) == [(0, 0)]
    assert _conversation_cache_locations(second) == [(0, 0), (2, 0)]
    assert _conversation_cache_locations(third) == [(2, 0), (4, 0)]
    for before, after in ((first, second), (second, third)):
        prefix = deepcopy(before["messages"])
        followup = deepcopy(after["messages"][: len(prefix)])
        for message in (*prefix, *followup):
            for block in message["content"]:
                block.pop("cache_control", None)
        assert followup == prefix


def test_large_tool_batch_keeps_previous_cache_write_in_reach() -> None:
    messages = [
        Message(MessageRole.SYSTEM, [TextContent("stable")]),
        Message(MessageRole.USER, [TextContent("run")]),
        Message(
            MessageRole.ASSISTANT,
            [
                ToolUseContent(ToolCall(f"call-{index}", "read", {}))
                for index in range(21)
            ],
        ),
        *[
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult(f"call-{index}", f"result {index}"),
            )
            for index in range(21)
        ],
    ]
    payload = request_payload(
        messages, [{"name": "read", "parameters": {"type": "object"}}]
    )

    assert len(payload["messages"][1]["content"]) > 20
    assert _conversation_cache_locations(payload) == [(0, 0), (22, 0)]
    assert (
        sum(
            "cache_control" in block
            for message in payload["messages"]
            for block in message["content"]
        )
        + sum("cache_control" in block for block in payload["system"])
        + sum("cache_control" in tool for tool in payload["tools"])
        == 4
    )


def test_request_preserves_tool_order_and_schema_content() -> None:
    tool_a = {
        "name": "a",
        "parameters": {"type": "object", "properties": {"x": {}, "y": {}}},
    }
    tool_z = {"name": "z", "parameters": {"type": "object"}}
    reordered_a = {
        "parameters": {"properties": {"y": {}, "x": {}}, "type": "object"},
        "name": "a",
    }

    def messages(arguments: dict[str, int]) -> list[Message]:
        return [
            Message(MessageRole.USER, [TextContent("run")]),
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("call-1", "a", arguments))],
            ),
            Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "done")),
        ]

    first = request_payload(messages({"x": 1, "y": 2}), [tool_z, tool_a])
    second = request_payload(messages({"y": 2, "x": 1}), [reordered_a, tool_z])

    assert [tool["name"] for tool in first["tools"]] == ["z", "a"]
    assert [tool["name"] for tool in second["tools"]] == ["a", "z"]
    assert first["tools"][1]["input_schema"] == {
        "type": "object",
        "properties": {"x": {}, "y": {}},
    }
    assert second["tools"][0]["input_schema"] == {
        "properties": {"y": {}, "x": {}},
        "type": "object",
    }


def test_anthropic_cache_metadata_preserves_model_visible_payload() -> None:
    payload = request_payload(
        [Message(MessageRole.USER, [TextContent("run")])],
        [
            {"name": "z", "parameters": {"type": "object"}},
            {"name": "a", "parameters": {"type": "object"}},
        ],
    )
    visible = deepcopy(payload)
    for block in [*visible.get("system", []), *visible["tools"]]:
        block.pop("cache_control", None)
    for message in visible["messages"]:
        for block in message["content"]:
            block.pop("cache_control", None)

    assert visible == {
        "model": "claude-test",
        "max_tokens": 4096,
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "run"}]}],
        "stream": True,
        "system": [
            {
                "type": "text",
                "text": "You are Claude Code, Anthropic's official CLI for Claude.",
            }
        ],
        "tools": [
            {"name": "z", "input_schema": {"type": "object"}},
            {"name": "a", "input_schema": {"type": "object"}},
        ],
    }


def test_compaction_changes_the_conversation_prefix_once() -> None:
    system = Message(MessageRole.SYSTEM, [TextContent("stable")])
    tools = [{"name": "read", "parameters": {"type": "object"}}]
    before_compaction = [
        system,
        Message(MessageRole.USER, [TextContent("first")]),
        Message(MessageRole.ASSISTANT, [TextContent("answer one")]),
        Message(MessageRole.USER, [TextContent("second")]),
    ]
    next_turn = [
        *before_compaction,
        Message(MessageRole.ASSISTANT, [TextContent("answer two")]),
        Message(MessageRole.USER, [TextContent("third")]),
    ]
    compacted = [
        system,
        Message(MessageRole.COMPACTION, [TextContent("[compaction]")]),
        Message(MessageRole.ASSISTANT, [TextContent("stable summary")]),
        Message(MessageRole.USER, [TextContent("second")]),
    ]
    after_compaction = [
        *compacted,
        Message(MessageRole.ASSISTANT, [TextContent("answer two")]),
        Message(MessageRole.USER, [TextContent("third")]),
    ]

    payload_before = request_payload(before_compaction, tools)
    payload_next = request_payload(next_turn, tools)
    payload_compacted = request_payload(compacted, tools)
    payload_after = request_payload(after_compaction, tools)

    assert _conversation_cache_locations(payload_before) == [(0, 0), (2, 0)]
    assert _conversation_cache_locations(payload_next) == [(2, 0), (4, 0)]
    before_bytes = _content_prefix_without_cache_metadata(payload_before)
    next_bytes = _content_prefix_without_cache_metadata(payload_next)
    answer_end = before_bytes.find(b'"answer one"') + len('"answer one"')
    assert next_bytes.startswith(before_bytes[:answer_end])
    assert _conversation_cache_locations(payload_compacted) == [(0, 0), (2, 0)]
    assert _content_prefix_without_cache_metadata(payload_compacted) != (
        _content_prefix_without_cache_metadata(payload_next)
    )
    assert _conversation_cache_locations(payload_after) == [(2, 0), (4, 0)]
    compacted_prefix = _content_prefix_without_cache_metadata(payload_compacted)
    summary_end = compacted_prefix.find(b"stable summary") + len("stable summary")
    assert _content_prefix_without_cache_metadata(payload_after).startswith(
        compacted_prefix[:summary_end]
    )
    assert json.dumps(
        {"system": payload_compacted["system"], "tools": payload_compacted["tools"]},
        ensure_ascii=False,
        separators=(",", ":"),
    ) == json.dumps(
        {"system": payload_after["system"], "tools": payload_after["tools"]},
        ensure_ascii=False,
        separators=(",", ":"),
    )


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([ThinkingContent("plan", "signature")], [(1, 0)]),
        ([RedactedThinkingContent("redacted")], [(1, 0)]),
        ([TextContent(""), ThinkingContent("plan", "signature")], [(1, 0)]),
    ],
)
def test_conversation_breakpoint_skips_non_cacheable_final_blocks(
    content: list[object], expected: list[tuple[int, int]]
) -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.ASSISTANT, content),
            Message(MessageRole.USER, [TextContent("current")]),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert _conversation_cache_locations(payload) == expected


def test_conversation_breakpoint_scans_back_across_messages() -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.ASSISTANT, [TextContent("stable")]),
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent("plan", "signature")],
            ),
            Message(MessageRole.USER, [TextContent("")]),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert _conversation_cache_locations(payload) == [(0, 0)]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("call-1", "read", {}))],
            ),
            [(0, 0)],
        ),
        (
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("call-1", "result"),
            ),
            [(0, 0)],
        ),
        (
            Message(
                MessageRole.ASSISTANT,
                [
                    ImageContent(
                        png_block()["data"],
                        "image/png",
                    )
                ],
            ),
            [(0, 0)],
        ),
    ],
)
def test_conversation_breakpoint_targets_each_cacheable_block_type(
    message: Message, expected: list[tuple[int, int]]
) -> None:
    payload = build_messages_payload(
        [message],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert _conversation_cache_locations(payload) == expected


def test_degenerate_empty_conversation_has_no_breakpoint() -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.ASSISTANT, [TextContent("")]),
            Message(MessageRole.USER, [TextContent("")]),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert _conversation_cache_locations(payload) == []


def test_empty_system_prompt_is_omitted_from_payload() -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("  ")]),
            Message(MessageRole.USER, [TextContent("run")]),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert "system" not in payload


def test_authorization_url_contains_validated_redirect_uri() -> None:
    url = build_authorization_url("state", "challenge", "http://localhost/callback")
    assert "redirect_uri=http%3A%2F%2Flocalhost%2Fcallback" in url


def test_explicit_claude_store_does_not_discover_ambient_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zeta_home = tmp_path / "zeta-home"
    other_home = tmp_path / "other-home"
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))
    monkeypatch.setenv("HOME", str(other_home))
    claude_dir = other_home / ".claude"
    claude_dir.mkdir(parents=True)
    (claude_dir / ".credentials.json").write_text("not zeta's file")
    monkeypatch.setattr(
        anthropic_module,
        "_keychain_claude_tokens",
        lambda: pytest.fail("keychain should not be queried"),
    )

    store = credential_store("claude", home=zeta_home)

    assert store is not None
    assert store.bootstrap() is None


@pytest.mark.parametrize("claude_config_dir", [None, ""])
def test_default_claude_store_honors_isolated_zeta_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claude_config_dir: str | None,
) -> None:
    zeta_home = tmp_path / "zeta-home"
    other_home = tmp_path / "other-home"
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))
    monkeypatch.setenv("HOME", str(other_home))
    if claude_config_dir is None:
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", claude_config_dir)
    claude_dir = other_home / ".claude"
    claude_dir.mkdir(parents=True)
    (claude_dir / ".credentials.json").write_text("not zeta's file")

    store = credential_store("claude")
    assert store is not None

    assert store.path == zeta_home / "accounts" / "anthropic" / "default" / "oauth.json"
    assert store.bootstrap() is None


@pytest.mark.parametrize("claude_config_dir", [None, ""])
def test_default_claude_store_discovers_credentials_without_zeta_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claude_config_dir: str | None,
) -> None:
    monkeypatch.delenv("ZETA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    if claude_config_dir is None:
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", claude_config_dir)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {
            "accessToken": "file-access",
            "refreshToken": "file-refresh",
            "expiresAt": 4_000_000_000,
        }
    }))

    store = credential_store("claude", home=tmp_path / "zeta")
    assert store is not None
    assert store.bootstrap() == OAuthTokens(
        "file-access", "file-refresh", 4_000_000_000
    )


def test_claude_config_dir_is_authoritative_without_zeta_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config_dir = tmp_path / "claude-config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    config_dir.mkdir()
    (config_dir / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {
            "accessToken": "config-access",
            "refreshToken": "config-refresh",
            "expiresAt": 4_000_000_000,
        }
    }))

    store = credential_store("claude", home=tmp_path / "zeta")
    assert store is not None
    assert store.bootstrap() == OAuthTokens(
        "config-access", "config-refresh", 4_000_000_000
    )


def test_nonempty_claude_config_dir_does_not_fall_back_to_ambient_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_HOME", raising=False)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    config_dir = tmp_path / "claude-config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    config_dir.mkdir()
    (config_dir / "settings.json").write_text("{}")
    claude_dir = home / ".claude"
    claude_dir.mkdir(parents=True)
    (claude_dir / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {
            "accessToken": "ambient-access",
            "refreshToken": "ambient-refresh",
            "expiresAt": 4_000_000_000,
        }
    }))
    monkeypatch.setattr(
        anthropic_module,
        "_keychain_claude_tokens",
        lambda: pytest.fail("keychain should not be queried"),
    )

    store = credential_store("claude", home=tmp_path / "zeta")
    assert store is not None
    assert store.bootstrap() is None


def test_claude_keychain_bootstrap_reads_oauth_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return type("Result", (), {"returncode": 0, "stdout": json.dumps({
            "claudeAiOauth": {
                "accessToken": "keychain-access",
                "refreshToken": "keychain-refresh",
                "expiresAt": 4_000_000_000,
            }
        })})()

    monkeypatch.delenv("ZETA_HOME", raising=False)
    monkeypatch.setattr(anthropic_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(anthropic_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(anthropic_module.subprocess, "run", run)
    store = credential_store("claude", home=tmp_path / "zeta")
    assert store is not None
    tokens = store.bootstrap()

    assert tokens == OAuthTokens("keychain-access", "keychain-refresh", 4_000_000_000)
    assert calls == [
        (
            (["security", "find-generic-password", "-s", "Claude Code-credentials", "-w"],),
            {
                "stdin": subprocess.DEVNULL,
                "capture_output": True,
                "check": False,
                "env": {"PATH": anthropic_module.os.defpath},
                "text": True,
                "timeout": 2,
            },
        )
    ]


@pytest.mark.parametrize(
    "result",
    [
        type("Result", (), {"returncode": 1, "stdout": ""})(),
        type("Result", (), {"returncode": 0, "stdout": "not json"})(),
    ],
)
def test_claude_keychain_bootstrap_treats_invalid_output_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: object
) -> None:
    monkeypatch.setattr(anthropic_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(anthropic_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(anthropic_module.subprocess, "run", lambda *args, **kwargs: result)

    assert anthropic_credentials(tmp_path / "zeta.json").bootstrap() is None


def test_claude_keychain_bootstrap_treats_timeout_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(*args: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(anthropic_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(anthropic_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(anthropic_module.subprocess, "run", run)

    assert anthropic_credentials(tmp_path / "zeta.json").bootstrap() is None


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (errno.EMFILE, "too many open files (soft limit"),
        (errno.EIO, "macOS keychain could not be read (EIO"),
    ],
)
def test_claude_keychain_bootstrap_surfaces_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, message: str
) -> None:
    def run(*args: object, **kwargs: object) -> object:
        raise OSError(code, os.strerror(code))

    monkeypatch.delenv("ZETA_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(anthropic_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(anthropic_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(anthropic_module.subprocess, "run", run)

    with pytest.raises(OSError) as caught:
        anthropic_module.AnthropicCredentialDriver().bootstrap()
    assert message in str(caught.value)
    assert "login" not in str(caught.value)


def test_claude_file_bootstrap_wins_over_keychain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {
            "accessToken": "file-access",
            "refreshToken": "file-refresh",
            "expiresAt": 4_000_000_000,
        }
    }))
    monkeypatch.delenv("ZETA_HOME", raising=False)
    monkeypatch.setattr(anthropic_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(anthropic_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(
        anthropic_module.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("keychain should not be queried"),
    )

    assert anthropic_credentials(tmp_path / "zeta.json").bootstrap() == OAuthTokens(
        "file-access", "file-refresh", 4_000_000_000
    )


def test_anthropic_http_error_includes_safe_truncated_body() -> None:
    body = json.dumps(
        {
            "error": {
                "message": "unsupported request " + "x" * 400,
                "access_token": "anthropic-secret",
            }
        }
    ).encode()

    error = anthropic_module._http_error(400, body)

    assert "unsupported request" in str(error)
    assert "anthropic-secret" not in str(error)
    assert len(error_body_excerpt(body)) == 300


def test_anthropic_http_error_redacts_markers_in_valid_json_values() -> None:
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

    error = anthropic_module._http_error(400, body)

    assert "access-secret" not in str(error)
    assert "refresh-secret" not in str(error)
    assert "authorization-secret" not in str(error)


def test_anthropic_prompt_too_long_is_context_error() -> None:
    body = json.dumps({
        "error": {
            "type": "invalid_request_error",
            "message": "prompt is too long: 120 tokens > 100 maximum",
        }
    }).encode()

    error = anthropic_module._http_error(400, body)
    assert error.code == "context_length_exceeded"
    assert error.provider_prompt_tokens == 120
    ambiguous = anthropic_module._http_error(
        400,
        b'{"error":{"type":"invalid_request_error","message":"prompt is too long"}}',
    )
    assert ambiguous.code == "context_length_exceeded"
    assert ambiguous.provider_prompt_tokens is None
    assert anthropic_module._http_error(400, b'{"error":{"type":"invalid_request_error","message":"bad tool"}}').code == "http_error"


@pytest.mark.asyncio
async def test_anthropic_stream_prompt_too_long_is_context_error() -> None:
    payload = {"type": "error", "error": {
        "type": "invalid_request_error", "message": "prompt is too long"
    }}
    response = httpx.Response(200, text=f"data: {json.dumps(payload)}\n\n")
    try:
        with pytest.raises(AnthropicStreamError) as raised:
            [event async for event in anthropic_module._decode_response(response)]
        assert raised.value.code == "context_length_exceeded"
    finally:
        await response.aclose()


@pytest.mark.asyncio
async def test_anthropic_sse_error_redacts_authorization_marker(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"type":"error","error":{"type":"api_error",'
                '"message":"authorization=authorization-secret"}}\n\n'
            ),
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(AnthropicStreamError) as raised:
        [event async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())]

    assert "authorization-secret" not in str(raised.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_post_start_provider_error_salvages_once(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    stream = "\n".join(
        [
            'data: {"type":"message_start","message":{}}',
            "",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            "",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}',
            "",
            'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}',
            "",
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    diagnostics_path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events: list[StreamEvent] = []
    with pytest.raises(AnthropicStreamError, match="overloaded_error: busy"):
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            diagnostics_path=diagnostics_path,
        ).complete([], [], control=completion_control()):
            events.append(event)

    assert len(requests) == 1
    assert not any(event.type is StreamEventType.RETRY for event in events)
    assert events[-1].type is StreamEventType.MESSAGE_END
    assert events[-1].data["truncated"] is True
    assert events[-1].message == Message(
        MessageRole.ASSISTANT, [TextContent("partial")]
    )
    records = diagnostics_path.read_text().splitlines()
    assert len(records) == 1
    assert json.loads(records[0])["cause"] == (
        "zeta.providers.anthropic_errors.AnthropicStreamError"
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_error_after_message_stop_is_ignored(tmp_path: Path) -> None:
    stream = "\n".join(
        [
            'data: {"type":"message_start","message":{}}',
            "",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            "",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"complete"}}',
            "",
            'data: {"type":"content_block_stop","index":0}',
            "",
            'data: {"type":"message_stop"}',
            "",
            'data: {"type":"error","error":{"type":"overloaded_error","message":"duplicate"}}',
            "",
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    diagnostics_path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            diagnostics_path=diagnostics_path,
        ).complete([], [], control=completion_control())
    ]

    assert [event.type for event in events].count(StreamEventType.MESSAGE_END) == 1
    assert events[-1].data.get("truncated") is None
    assert not diagnostics_path.exists()
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_sse_error_redacts_bearer_authorization(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"type":"error","error":{"type":"api_error",'
                '"message":"authorization: Bearer sse-authorization-secret"}}\n\n'
            ),
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(AnthropicStreamError) as raised:
        [event async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())]

    assert "sse-authorization-secret" not in str(raised.value)
    assert "Bearer" not in str(raised.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_sse_error_redacts_multiline_authorization(
    tmp_path: Path,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"type":"error","error":\n'
                'data: {"type":"api_error","message":"authorization: Bearer\\n'
                'newline-sse-marker"}}\n\n'
            ),
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(AnthropicStreamError) as raised:
        [event async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())]

    assert "newline-sse-marker" not in str(raised.value)
    assert "Bearer" not in str(raised.value)
    await client.aclose()


@pytest.mark.parametrize("probe", ["block", "delta", "follows"])
def test_anthropic_provider_types_do_not_enter_errors(probe: str) -> None:
    marker = f"anthropic-{probe}-marker"
    with pytest.raises(AnthropicStreamError) as raised:
        if probe == "block":
            anthropic_module._translate_event(
                "message",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": marker},
                },
                {},
                set(),
                set(),
                {},
            )
        elif probe == "delta":
            anthropic_module._translate_event(
                "message",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": marker},
                },
                {0: anthropic_module._BlockState("text")},
                {0},
                set(),
                {},
            )
        else:
            anthropic_module._advance_message_state("stopped", marker)

    assert marker not in str(raised.value)
    assert marker not in repr(raised.value)


async def _decode_sse(text: str) -> list[StreamEvent]:
    response = httpx.Response(200, text=text)
    try:
        return [event async for event in anthropic_module._decode_response(response)]
    finally:
        await response.aclose()


@pytest.mark.asyncio
async def test_ping_before_message_start_is_ignored() -> None:
    stream = 'event: ping\ndata: {"type":"ping"}\n\n' + SSE
    events = await _decode_sse(stream)

    types = [event.type for event in events]
    assert StreamEventType.MESSAGE_START in types
    assert StreamEventType.MESSAGE_END in types


@pytest.mark.asyncio
async def test_unknown_event_before_message_start_is_ignored() -> None:
    stream = (
        'event: some_future_event\ndata: {"type":"some_future_event"}\n\n' + SSE
    )
    events = await _decode_sse(stream)

    types = [event.type for event in events]
    assert StreamEventType.MESSAGE_START in types
    assert StreamEventType.MESSAGE_END in types


@pytest.mark.asyncio
async def test_content_event_before_message_start_is_still_rejected() -> None:
    stream = (
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n' + SSE
    )
    with pytest.raises(AnthropicStreamError, match="precedes message_start"):
        await _decode_sse(stream)


@pytest.mark.asyncio
async def test_prestart_error_reports_event_type() -> None:
    stream = (
        'event: message_delta\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n' + SSE
    )
    with pytest.raises(AnthropicStreamError) as raised:
        await _decode_sse(stream)

    assert "message_delta" in str(raised.value)


@pytest.mark.asyncio
async def test_prestart_protocol_error_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)

    prestart = (
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n'
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        text = prestart if len(requests) == 1 else SSE
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=text,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            diagnostics_path=tmp_path / "logs" / "stream-diagnostics.jsonl",
        ).complete([], [], control=completion_control())
    ]

    assert len(requests) == 2
    types = [event.type for event in events]
    assert types.count(StreamEventType.RETRY) == 1
    assert StreamEventType.MESSAGE_END in types
    await client.aclose()


@pytest.mark.asyncio
async def test_poststart_protocol_error_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)

    poststart = "\n".join(
        [
            'data: {"type":"message_start","message":{"id":"msg-1"}}',
            "",
            'data: {"type":"message_start","message":{"id":"msg-2"}}',
            "",
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=poststart,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events: list[StreamEvent] = []
    with pytest.raises(AnthropicStreamError, match="message_start is duplicated"):
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            diagnostics_path=tmp_path / "logs" / "stream-diagnostics.jsonl",
        ).complete([], [], control=completion_control()):
            events.append(event)

    assert len(requests) == 1
    assert [event.type for event in events].count(StreamEventType.RETRY) == 0
    await client.aclose()


def test_signed_thinking_blocks_use_anthropic_wire_types() -> None:
    payload = build_messages_payload(
        [
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("plan", "sig-1"),
                    RedactedThinkingContent("opaque"),
                ],
            )
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert payload["messages"][0]["content"] == [
        {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
        {"type": "redacted_thinking", "data": "opaque"},
    ]


def test_thinking_tool_turn_replays_assistant_blocks_before_tool_result() -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.USER, [TextContent("inspect this")]),
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("plan", "sig-1"),
                    RedactedThinkingContent("opaque"),
                    ToolUseContent(ToolCall("call-1", "read", {"path": "note.txt"})),
                ],
            ),
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("call-1", "contents"),
            ),
        ],
        [{"name": "read", "parameters": {"type": "object"}}],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert payload["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "inspect this",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
                {"type": "redacted_thinking", "data": "opaque"},
                {
                    "type": "tool_use",
                    "id": "call-1",
                    "name": "read",
                    "input": {"path": "note.txt"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call-1",
                    "content": "contents",
                    "is_error": False,
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        },
    ]


@pytest.mark.asyncio
async def test_refresh_auth_failure_is_typed(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "expired"}}, request=request)

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(AnthropicAuthError):
        await anext(AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control()))
    await client.aclose()


@pytest.mark.asyncio
async def test_request_entry_transport_failure_is_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret connection details", request=request)

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    with pytest.raises(AnthropicHTTPError) as raised:
        [
            event
            async for event in AnthropicBackend(
                client=client, token_store=store
            ).complete([], [], control=completion_control())
        ]
    assert "secret connection details" not in str(raised.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_early_stream_end_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="before message completion"):
        await _collect_anthropic_events(
            tmp_path,
            'data: {"type":"message_start","message":{}}\n',
        )
    record = json.loads(
        (tmp_path / "logs" / "stream-diagnostics.jsonl").read_text().strip()
    )
    assert record["provider"] == "claude"
    assert record["cause"] == "clean-eof"
    assert record["stream_age_seconds"] >= 0
    assert record["bytes_received"] > 0
    assert record["sse_events_received"] == 1
    assert record["idle_gap_seconds"] >= 0
    assert record["max_progress_gap_s"] >= 0
    assert record["open_blocks"] == 0
    assert record["closed_blocks"] == 0
    assert record["stop_reason"] is None
    assert record["model"] == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_message_stop_salvages_open_text_block(tmp_path: Path) -> None:
    events = await _collect_anthropic_events(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )

    assert events[-1].message == Message(
        MessageRole.ASSISTANT, [TextContent("partial")]
    )
    assert events[-1].data["truncated"] is True
    record = json.loads(
        (tmp_path / "logs" / "stream-diagnostics.jsonl").read_text().strip()
    )
    assert record["cause"] == "message_stop"
    assert record["open_blocks"] == 1
    assert record["closed_blocks"] == 0


@pytest.mark.asyncio
async def test_network_eof_salvage_records_exception_and_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = httpx.Request("POST", "https://test.invalid/v1/messages")

    class Response:
        status_code = 200
        headers = {"request-id": "req-123", "model": "header-model"}

        async def aiter_lines(self):
            for line in (
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}',
                "",
            ):
                yield line
            raise httpx.ReadError(
                "peer closed; Bearer bearer-secret api-key=api-secret token=token-secret",
                request=request,
            )

    class Stream:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class Client:
        def stream(self, method, url, *, headers, content):
            return Stream()

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    with pytest.raises(AnthropicStreamError) as raised:
        [
            event
            async for event in AnthropicBackend(
                client=Client(),
                token_store=store,
                diagnostics_path=tmp_path / "logs" / "stream-diagnostics.jsonl",
            ).complete([], [], control=completion_control())
        ]
    assert "peer closed" not in str(raised.value)
    record = json.loads(
        (tmp_path / "logs" / "stream-diagnostics.jsonl").read_text().splitlines()[0]
    )
    assert record["cause"] == "httpx.ReadError"
    assert "peer closed" not in record["cause"]
    assert "bearer-secret" not in record["cause"]
    assert "api-secret" not in record["cause"]
    assert "token-secret" not in record["cause"]
    assert record["request_id"] == "req-123"
    assert record["model"] == "header-model"
    assert record["sse_events_received"] == 3
    assert record["open_blocks"] == 1
    assert record["closed_blocks"] == 0


@pytest.mark.asyncio
async def test_anthropic_failure_persists_signed_empty_thinking_through_loop(
    tmp_path: Path,
) -> None:
    request = httpx.Request("POST", "https://test.invalid/v1/messages")

    class Response:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def aiter_lines(self):
            for line in (
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
            ):
                yield line
            raise httpx.ReadError("peer closed", request=request)

    class Stream:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class Client:
        def stream(self, method, url, *, headers, content):
            return Stream()

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = Client()
    backend = AnthropicBackend(client=client, token_store=store)
    waits: list[float] = []

    async def record_wait(delay: float) -> None:
        waits.append(delay)

    backend._completion_wait = record_wait
    conversation = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, conversation, skill_catalog=SkillCatalog.empty())

    events = [event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)]

    assert len(waits) == MAX_PROVIDER_ATTEMPTS - 1

    assert [event.type for event in events][-3:] == [
        StreamEventType.MESSAGE_END,
        StreamEventType.ERROR,
        StreamEventType.AGENT_END,
    ]
    persisted = next(
        entry.data["message"]
        for entry in reversed(branch_entries(conversation))
        if entry.type == "message"
    )
    assert persisted["metadata"]["turn_failed"] is True
    assert persisted["metadata"]["turn_error"]["provider_error"] is True
    assert persisted["content"] == [
        {"type": "thinking", "text": "", "signature": "sig-1"}
    ]


def test_fd_diagnostics_reports_count_and_soft_limit_portably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_resource = SimpleNamespace(
        RLIMIT_NOFILE=7,
        RLIM_INFINITY=2**63 - 1,
        getrlimit=lambda _limit: (128, 256),
    )
    monkeypatch.setattr(diagnostics_module.os, "listdir", lambda path: ["a", "b", "c"])
    monkeypatch.setitem(sys.modules, "resource", fake_resource)

    assert diagnostics_module.fd_diagnostics() == {
        "open_fd_count": 3,
        "fd_soft_limit": 128,
    }


def test_fd_diagnostics_ignores_probe_runtime_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diagnostics_module.os,
        "listdir",
        lambda _path: (_ for _ in ()).throw(RuntimeError("probe failed")),
    )
    fake_resource = SimpleNamespace(
        RLIMIT_NOFILE=7,
        RLIM_INFINITY=2**63 - 1,
        getrlimit=lambda _limit: (_ for _ in ()).throw(RuntimeError("limit failed")),
    )
    monkeypatch.setitem(sys.modules, "resource", fake_resource)

    assert diagnostics_module.fd_diagnostics() == {}


def test_fd_diagnostics_omits_unsupported_platform_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diagnostics_module.os,
        "listdir",
        lambda _path: (_ for _ in ()).throw(OSError("unsupported")),
    )
    monkeypatch.setitem(sys.modules, "resource", None)

    assert diagnostics_module.fd_diagnostics() == {}


def test_stream_diagnostic_log_rotates_at_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    monkeypatch.setattr(diagnostics_module, "STREAM_DIAGNOSTICS_MAX_BYTES", 160)

    diagnostics_module.write_stream_diagnostic(
        path, {"cause": "clean-eof", "model": "x" * 1000}
    )
    diagnostics_module.write_stream_diagnostic(
        path, {"cause": "message_stop", "model": "y" * 1000}
    )

    assert path.exists()
    assert path.with_name("stream-diagnostics.jsonl.1").exists()
    assert path.stat().st_size <= 160
    assert path.with_name("stream-diagnostics.jsonl.1").stat().st_size <= 160


def test_stream_diagnostic_omits_exception_message_and_bounds_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    monkeypatch.setattr(diagnostics_module, "STREAM_DIAGNOSTICS_MAX_BYTES", 256)

    diagnostics_module.write_stream_diagnostic(
        path,
        {
            "cause": "ReadError: Bearer very-secret-token api-key=another-secret "
            + "x" * 1000
        },
    )

    assert path.stat().st_size <= 256
    record = json.loads(path.read_text())
    assert "cause" not in record
    assert "very-secret-token" not in path.read_text()
    assert "another-secret" not in path.read_text()


def test_stream_diagnostic_omits_free_form_cause(
    tmp_path: Path,
) -> None:
    path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    message = "stream failed with sk-ant-api03-anthropic-secret"

    diagnostics_module.write_stream_diagnostic(
        path,
        {
            "cause": message,
        },
    )

    record = json.loads(path.read_text())
    assert "cause" not in record
    assert message not in path.read_text()


def test_stream_diagnostic_omits_quoted_exception_message(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "stream-diagnostics.jsonl"
    message = 'Bearer "prefix_SECRET_SUFFIX"TAIL'

    diagnostics_module.write_stream_diagnostic(
        path, {"cause": f"ReadError: {message}"}
    )

    record = json.loads(path.read_text())
    assert "cause" not in record
    assert message not in path.read_text()


def test_stream_diagnostic_keeps_closed_cause_sentinel(
    tmp_path: Path,
) -> None:
    path = tmp_path / "logs" / "stream-diagnostics.jsonl"

    diagnostics_module.write_stream_diagnostic(path, {"cause": "clean-eof"})

    record = json.loads(path.read_text())
    assert record["cause"] == "clean-eof"


@pytest.mark.asyncio
async def test_message_stop_salvages_parseable_open_tool_block(tmp_path: Path) -> None:
    events = await _collect_anthropic_events(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call-1","name":"read"}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\"}"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )

    assert events[-1].message == Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("call-1", "read", {"path": "README.md"}))],
    )
    assert events[-1].data["truncated"] is True


@pytest.mark.asyncio
async def test_message_stop_drops_unparseable_open_tool_block(tmp_path: Path) -> None:
    events = await _collect_anthropic_events(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call-1","name":"read"}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\""}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )

    assert events[-1].message == Message(MessageRole.ASSISTANT)
    assert events[-1].data == {
        "truncated": True,
        "dropped_tool_calls": 1,
        "usage": {},
        "stop_reason": None,
    }


@pytest.mark.asyncio
async def test_message_stop_salvages_mixed_open_blocks(tmp_path: Path) -> None:
    events = await _collect_anthropic_events(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}',
                "",
                'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call-1","name":"read"}}',
                "",
                'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\""}}',
                "",
                'data: {"type":"content_block_start","index":2,"content_block":{"type":"redacted_thinking","data":"opaque"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )

    assert events[-1].message == Message(
        MessageRole.ASSISTANT,
        [TextContent("partial"), RedactedThinkingContent("opaque")],
    )
    assert events[-1].data["dropped_tool_calls"] == 1


@pytest.mark.asyncio
async def test_eof_after_empty_text_start_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="before message completion"):
        await _collect_anthropic_events(
            tmp_path,
            'data: {"type":"message_start","message":{}}\n\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n',
        )


@pytest.mark.asyncio
async def test_eof_after_tool_start_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="before message completion"):
        await _collect_anthropic_events(
            tmp_path,
            'data: {"type":"message_start","message":{}}\n\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call-1","name":"read"}}\n',
        )


@pytest.mark.asyncio
async def test_eof_with_open_redacted_thinking_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="before message completion"):
        await _collect_anthropic_events(
            tmp_path,
            'data: {"type":"message_start","message":{}}\n\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"opaque"}}\n',
        )


@pytest.mark.asyncio
async def test_message_stop_keeps_unsigned_thinking_for_display(tmp_path: Path) -> None:
    events = await _collect_anthropic_events(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"partial-sig"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )

    assert events[-1].message == Message(
        MessageRole.ASSISTANT, [ThinkingContent("plan")]
    )
    assert events[-1].data["truncated"] is True


@pytest.mark.asyncio
async def test_early_stream_end_with_partial_text_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="before message completion"):
        await _collect_anthropic_events(
            tmp_path,
            "\n".join(
                [
                    'data: {"type":"message_start","message":{}}',
                    "",
                    'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                    "",
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"cut off"}}',
                ]
            ),
        )


def test_salvaged_context_omits_unsigned_thinking_on_replay() -> None:
    payload = build_messages_payload(
        [
            Message(MessageRole.USER, [TextContent("continue")]),
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent("partial plan"), TextContent("partial answer")],
            ),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert payload["messages"][-1] == {
        "role": "assistant",
        "content": [
            {
                "type": "text",
                "text": "partial answer",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
    }


@pytest.mark.asyncio
async def test_closed_unsigned_thinking_remains_strict(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_closed_unsigned_thinking_with_open_sibling_remains_strict(
    tmp_path: Path,
) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_closed_malformed_tool_with_open_sibling_remains_strict(
    tmp_path: Path,
) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call-1","name":"read"}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\""}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_eof_message_delta_is_typed(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="before message completion"):
        await _collect_anthropic_decoder_events(
            'data: {"type":"message_start","message":{}}\n\n'
            'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":7}}',
        )


@pytest.mark.asyncio
async def test_early_eof_retry_omits_empty_salvaged_text_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    truncated = (
        'data: {"type":"message_start","message":{}}\n\n'
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n'
    )
    requests: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        stream = truncated if len(requests) == 1 else SSE
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    store = ConversationStore(tmp_path / "sessions")
    token_store = anthropic_credentials(tmp_path / "zeta.json")
    token_store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    loop = AgentLoop(
        AnthropicBackend(client=client, token_store=token_store),
        store,
        tool_schemas=[],
skill_catalog=SkillCatalog.empty(),
    )

    events = [
        event async for event in loop.run_turn("first", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert any(event.type is StreamEventType.RETRY for event in events)
    assert any(event.type is StreamEventType.ASSISTANT_RESET for event in events)
    assert all(
        message != {"role": "assistant", "content": []}
        for message in requests[1]["messages"]
    )
    assert requests[1]["messages"][-1]["content"][-1]["text"] == "first"
    await client.aclose()


@pytest.mark.asyncio
async def test_malformed_nested_sse_is_typed(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"type":"message_start","message":{}}\n\ndata: {"type":"message_delta","delta":"bad"}\n\ndata: {"type":"message_stop"}\n\n',
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    with pytest.raises(AnthropicStreamError):
        [event async for event in AnthropicBackend(client=client, token_store=store).complete([], [], control=completion_control())]
    await client.aclose()


@pytest.mark.asyncio
async def test_concurrent_refreshes_share_rotating_token_lock(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": "rotated-access",
                "refresh_token": "rotated-refresh",
                "expires_in": 3600,
            },
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json", token_url="https://test.invalid/token")
    store.save(OAuthTokens("expired-access", "rotating-refresh", 1))
    client = client_for(handler)

    assert await asyncio.gather(store.access_token(client), store.access_token(client)) == [
        "rotated-access",
        "rotated-access",
    ]
    assert len(requests) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_cancellation_survives_failing_owned_client_cleanup(
    tmp_path: Path,
) -> None:
    stopped = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_lines(self):
            await await_or_fail(stopped.wait(), what="stopped.wait()")
            yield ""

    class Stream:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            raise RuntimeError("stream cleanup failed")

    class Client:
        def stream(self, method, url, *, headers, content):
            return Stream()

        async def aclose(self):
            raise RuntimeError("cleanup failed")

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    with patch("zeta.providers.anthropic.httpx.AsyncClient", return_value=Client()):
        task = asyncio.create_task(
            anext(AnthropicBackend(token_store=store).complete([], [], control=completion_control()))
        )
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="task")


@pytest.mark.asyncio
async def test_cancellation_during_owned_client_close_is_not_swallowed(
    tmp_path: Path,
) -> None:
    close_started = asyncio.Event()
    release = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_lines(self):
            for line in SSE.splitlines():
                yield line

    class StreamContext:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class Client:
        def stream(self, method, url, *, headers, content):
            return StreamContext()

        async def aclose(self):
            close_started.set()
            await asyncio.wait_for(release.wait(), 10)

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    with patch("zeta.providers.anthropic.httpx.AsyncClient", return_value=Client()):
        backend = AnthropicBackend(token_store=store)
        closing = None
        outcome = None
        close_error = None
        try:
            [event async for event in backend.complete([], [], control=completion_control())]
            closing = asyncio.create_task(backend.aclose())
            await asyncio.wait_for(close_started.wait(), 10)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 10)
        finally:
            release.set()
            if closing is not None:
                await asyncio.wait_for(
                    asyncio.gather(closing, return_exceptions=True), 10
                )
            try:
                outcome = await asyncio.wait_for(backend.aclose(), 10)
            except asyncio.CancelledError as error:
                close_error = error
        assert close_error is None and outcome is not None and outcome.failures == ()


@pytest.mark.asyncio
async def test_consumer_aclose_suppresses_failing_stream_cleanup(
    tmp_path: Path,
) -> None:
    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"type":"message_start","message":{}}'
            yield ""
            await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")
            yield ""

    class Stream:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            raise RuntimeError("stream cleanup failed")

    class Client:
        def stream(self, method, url, *, headers, content):
            return Stream()

        async def aclose(self):
            raise RuntimeError("client cleanup failed")

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    with patch("zeta.providers.anthropic.httpx.AsyncClient", return_value=Client()):
        stream = AnthropicBackend(token_store=store).complete([], [], control=completion_control())
        await anext(stream)
        await stream.aclose()


@pytest.mark.asyncio
async def test_response_cleanup_cancellation_wins_over_stream_error(
    tmp_path: Path,
) -> None:
    cleanup_started = asyncio.Event()
    never = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"type":"message_delta","delta":"bad"}'
            yield ""

    class Stream:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            cleanup_started.set()
            await await_or_fail(never.wait(), what="never.wait()")

    class Client:
        def stream(self, method, url, *, headers, content):
            return Stream()

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    task = asyncio.create_task(
        anext(AnthropicBackend(client=Client(), token_store=store).complete([], [], control=completion_control()))
    )
    await await_or_fail(cleanup_started.wait(), what="cleanup_started.wait()")
    task.cancel()
    with pytest.raises(asyncio.CancelledError) as raised:
        await asyncio.wait_for(task, 10)
    assert isinstance(raised.value.__cause__, AnthropicStreamError)


@pytest.mark.asyncio
async def test_owned_client_close_cancellation_is_separate_from_stream_error(
    tmp_path: Path,
) -> None:
    cleanup_started = asyncio.Event()
    release = asyncio.Event()

    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"type":"message_delta","delta":"bad"}'
            yield ""

    class StreamContext:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class Client:
        def stream(self, method, url, *, headers, content):
            return StreamContext()

        async def aclose(self):
            cleanup_started.set()
            await asyncio.wait_for(release.wait(), 10)

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    with patch("zeta.providers.anthropic.httpx.AsyncClient", return_value=Client()):
        backend = AnthropicBackend(token_store=store)
        waits: list[float] = []

        async def record_wait(delay: float) -> None:
            waits.append(delay)

        backend._completion_wait = record_wait
        closing = None
        outcome = None
        close_error = None
        try:
            with pytest.raises(AnthropicStreamError):
                [event async for event in backend.complete([], [], control=completion_control())]
            assert len(waits) == MAX_PROVIDER_ATTEMPTS - 1
            closing = asyncio.create_task(backend.aclose())
            await asyncio.wait_for(cleanup_started.wait(), 10)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 10)
        finally:
            release.set()
            if closing is not None:
                await asyncio.wait_for(
                    asyncio.gather(closing, return_exceptions=True), 10
                )
            try:
                outcome = await asyncio.wait_for(backend.aclose(), 10)
            except asyncio.CancelledError as error:
                close_error = error
        assert close_error is None and outcome is not None and outcome.failures == ()


@pytest.mark.asyncio
async def test_response_cleanup_http_error_is_typed_diagnostic(tmp_path: Path) -> None:
    class Response:
        status_code = 200

        async def aiter_lines(self):
            for line in SSE.splitlines():
                yield line

    class Stream:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            raise httpx.ConnectError("response cleanup secret")

    class Client:
        def stream(self, method, url, *, headers, content):
            return Stream()

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    diagnostics_path = tmp_path / "diagnostics.jsonl"
    events = [
        event
        async for event in AnthropicBackend(
            client=Client(),
            token_store=store,
            diagnostics_path=diagnostics_path,
        ).complete([], [], control=completion_control())
    ]
    assert events[-1].type is StreamEventType.MESSAGE_END
    contents = diagnostics_path.read_text()
    assert "response cleanup secret" not in contents
    assert json.loads(contents)["exception"].endswith("AnthropicHTTPError")


@pytest.mark.asyncio
async def test_owned_client_close_failure_is_returned(tmp_path: Path) -> None:
    class Response:
        status_code = 200

        async def aiter_lines(self):
            for line in SSE.splitlines():
                yield line

    class StreamContext:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class Client:
        def stream(self, method, url, *, headers, content):
            return StreamContext()

        async def aclose(self):
            raise httpx.TimeoutException("client cleanup secret")

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    with patch("zeta.providers.anthropic.httpx.AsyncClient", return_value=Client()):
        backend = AnthropicBackend(token_store=store)
        events = [event async for event in backend.complete([], [], control=completion_control())]
        outcome = await backend.aclose()
    assert events[-1].type is StreamEventType.MESSAGE_END
    assert len(outcome.failures) == 1
    assert isinstance(outcome.failures[0].error, httpx.TimeoutException)


@pytest.mark.asyncio
async def test_cancel_mid_thinking_drops_partial_block_before_resume(
    tmp_path: Path,
) -> None:
    thinking_started = asyncio.Event()
    never = asyncio.Event()
    calls = 0

    class Response:
        status_code = 200

        def __init__(self, lines, *, wait_after=True):
            self.lines = lines
            self.wait_after = wait_after

        async def aiter_lines(self):
            for line in self.lines:
                yield line
            if self.wait_after:
                await asyncio.wait_for(never.wait(), 10)

    class Stream:
        def __init__(self, response):
            self.response = response

        async def __aenter__(self):
            return self.response

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class Client:
        def stream(self, method, url, *, headers, content):
            nonlocal calls
            calls += 1
            if calls == 1:
                return Stream(
                    Response(
                        [
                            'data: {"type":"message_start","message":{}}',
                            "",
                            'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                            "",
                            'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"partial"}}',
                            "",
                        ]
                    )
                )
            return Stream(
                Response(
                    [
                        'data: {"type":"message_start","message":{}}',
                        "",
                        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                        "",
                        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"resumed"}}',
                        "",
                        'data: {"type":"content_block_stop","index":0}',
                        "",
                        'data: {"type":"message_stop"}',
                        "",
                    ],
                    wait_after=False,
                )
            )

    store = ConversationStore(tmp_path / "sessions")
    token_store = anthropic_credentials(tmp_path / "zeta.json")
    token_store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    backend = AnthropicBackend(client=Client(), token_store=token_store)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())

    task = asyncio.create_task(
        consume_loop_turn(loop, thinking_started)
    )
    await asyncio.wait_for(thinking_started.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)

    messages = branch_messages(store)
    assert len(messages) == 1
    assert calls == 1
    events = [event async for event in loop.run_turn("resume", origin=MessageOrigin.USER)]
    assert events[-1].type.name == "AGENT_END"
    assert calls == 2


async def _assert_malformed_stream_raises(tmp_path: Path, stream: str) -> int:
    """Return the request count; each retry must pass through the owner's wait once."""
    requests = 0
    waits: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    async def record_wait(delay: float) -> None:
        waits.append(delay)

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(client=client, token_store=store)
    backend._completion_wait = record_wait
    try:
        with pytest.raises(AnthropicStreamError):
            [event async for event in backend.complete([], [], control=completion_control())]
    finally:
        await client.aclose()
    assert requests == len(waits) + 1
    assert all(delay > 0 for delay in waits)
    return requests


async def _collect_anthropic_decoder_events(stream: str) -> list[StreamEvent]:
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=stream,
        request=httpx.Request("GET", "https://example.test/stream"),
    )
    return [event async for event in anthropic_module._decode_response(response)]


async def _collect_anthropic_events(tmp_path: Path, stream: str) -> list[StreamEvent]:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    store = anthropic_credentials(tmp_path / "zeta.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    events = [
        event
        async for event in AnthropicBackend(
            client=client,
            token_store=store,
            diagnostics_path=tmp_path / "logs" / "stream-diagnostics.jsonl",
        ).complete([], [], control=completion_control())
    ]
    await client.aclose()
    return events


async def consume_loop_turn(loop: AgentLoop, thinking_started: asyncio.Event) -> None:
    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        if event.type.name == "MESSAGE_UPDATE" and event.content is not None:
            thinking_started.set()


@pytest.mark.asyncio
async def test_delta_without_block_start_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"bad"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_message_stop_without_message_start_is_rejected(tmp_path: Path) -> None:
    requests = await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )
    assert requests == MAX_PROVIDER_ATTEMPTS


@pytest.mark.asyncio
async def test_duplicate_message_start_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"message_start","message":{}}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_block_before_message_start_is_rejected(tmp_path: Path) -> None:
    requests = await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
            ]
        ),
    )
    assert requests == MAX_PROVIDER_ATTEMPTS


@pytest.mark.asyncio
async def test_delta_before_message_start_is_rejected(tmp_path: Path) -> None:
    requests = await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"bad"}}',
                "",
            ]
        ),
    )
    assert requests == MAX_PROVIDER_ATTEMPTS


@pytest.mark.asyncio
async def test_event_after_message_stop_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(AnthropicStreamError, match="follows message_stop"):
        await _collect_anthropic_decoder_events(
            "\n".join(
                [
                    'data: {"type":"message_start","message":{}}',
                    "",
                    'data: {"type":"message_stop"}',
                    "",
                    'data: {"type":"message_start","message":{}}',
                    "",
                ]
            )
        )


@pytest.mark.asyncio
async def test_delta_after_block_stop_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"bad"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_message_stop_with_open_block_is_salvaged(tmp_path: Path) -> None:
    events = await _collect_anthropic_events(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )

    assert events[-1].message == Message(MessageRole.ASSISTANT)
    assert events[-1].data["truncated"] is True


@pytest.mark.asyncio
async def test_stop_without_block_start_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_duplicate_block_stop_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_duplicate_block_start_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_unknown_delta_type_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"unknown_delta"}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_unknown_block_type_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"unknown_block"}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_text_delta_inside_thinking_block_is_rejected(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"bad"}}',
                "",
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
async def test_tool_identifiers_must_be_strings(tmp_path: Path) -> None:
    await _assert_malformed_stream_raises(
        tmp_path,
        "\n".join(
            [
                'data: {"type":"message_start","message":{}}',
                "",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":["tool-1"],"name":{"value":"read"},"input":{}}}',
                "",
                'data: {"type":"content_block_stop","index":0}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("detail,code,status", [
    ({"type": "permission_error"}, "permission_denied", None),
    ({"type": "authentication_error"}, "auth_error", None),
    ({"type": "not_found_error"}, "model_not_found", None),
    ({"status_code": 403}, "stream_error", 403),
    ({"type": "api_error"}, "api_error", None),
    ({"status_code": "403"}, "stream_error", None),
])
async def test_stream_error_preserves_structured_metadata(detail, code, status):
    from zeta.runtime.loop.agent import _error_info

    payload = {"type": "error", "error": {**detail, "message": "Denied"}}
    response = httpx.Response(200, text=f"data: {json.dumps(payload)}\n\n")
    try:
        with pytest.raises(AnthropicStreamError) as raised:
            [event async for event in anthropic_module._decode_response(response)]
        info = _error_info(raised.value, provider_error=True)
        assert (info.code, info.status_code) == (code, status)
        assert info.provider_error
    finally:
        await response.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("message_fields", [
    {}, {"message": None}, {"message": {"text": "Denied"}}, {"message": ""},
    {"message": "\ud800"}, {"message": '"\\ud800"'},
    {"message": "[" * 2000 + "0" + "]" * 2000},
])
@pytest.mark.parametrize("detail,code,status", [
    ({"type": "permission_error"}, "permission_denied", None),
    ({"type": "not_found_error"}, "model_not_found", None),
    ({"status_code": 403}, "stream_error", 403),
    ({"code": [], "type": "permission_error"}, "permission_denied", None),
])
async def test_stream_error_message_cannot_discard_metadata(message_fields, detail, code, status):
    payload = {"type": "error", "error": {**detail, **message_fields}}
    response = httpx.Response(200, text=f"data: {json.dumps(payload)}\n\n")
    try:
        with pytest.raises(AnthropicStreamError) as raised:
            [item async for item in anthropic_module._decode_response(response)]
        assert (raised.value.code, raised.value.status_code) == (code, status)
        reason = detail.get("type")
        assert str(raised.value) == (f"{reason}: stream error" if reason else "stream error")
    finally:
        await response.aclose()


@pytest.mark.asyncio
async def test_anthropic_stop_reason_persisted_on_assistant_message(
    tmp_path: Path,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=SSE,
            request=request,
        )

    credentials = anthropic_credentials(tmp_path / "zeta.json")
    credentials.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    backend = AnthropicBackend(
        client=client,
        token_store=credentials,
        base_url="https://test.invalid/v1/messages",
    )
    store = ConversationStore(tmp_path / "sessions")

    async for _ in AgentLoop(
        backend, store, skill_catalog=SkillCatalog.empty()
    ).run_turn("hi", origin=MessageOrigin.USER):
        pass

    assistant = branch_messages(store)[-1]
    assert assistant.role is MessageRole.ASSISTANT
    assert assistant.metadata["stop_reason"] == "end_turn"
    assert assistant.metadata["output_tokens"] == 4
    await client.aclose()


@pytest.mark.parametrize(
    ("following", "expected_message_count", "notification_merged"),
    [
        pytest.param("agent_notifications", 1, True, id="agent-notifications-system"),
        pytest.param("unrelated_system", 2, False, id="unrelated-system"),
        pytest.param("real_user", 2, False, id="real-user"),
        pytest.param("tool_result_then_notification", 3, False, id="tool-result-boundary"),
    ],
)
def test_nudge_merges_only_notification_system_message(
    following: str, expected_message_count: int, notification_merged: bool
) -> None:
    from zeta.runtime.loop.empty_turn import build_nudge_message

    notification = Message(
        MessageRole.SYSTEM,
        [TextContent("notification")],
        metadata={"zeta_event": "agent_notifications"},
    )
    messages = [build_nudge_message()]
    if following == "agent_notifications":
        messages.append(notification)
    elif following == "unrelated_system":
        messages.append(Message(MessageRole.SYSTEM, [TextContent("unrelated")]))
    elif following == "real_user":
        messages.append(Message(MessageRole.USER, [TextContent("real user")]))
    else:
        messages.extend(
            [
                Message(
                    MessageRole.TOOL_RESULT,
                    tool_result=ToolResult("call-1", "result"),
                ),
                notification,
            ]
        )

    payload = build_messages_payload(
        messages,
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assert len(payload["messages"]) == expected_message_count
    notification_index = next(
        (
            index
            for index, message in enumerate(payload["messages"])
            if any("notification" in block.get("text", "") for block in message["content"])
        ),
        None,
    )
    if following in {"agent_notifications", "tool_result_then_notification"}:
        assert (notification_index == 0) is notification_merged
    else:
        assert notification_index is None


def test_anthropic_serializes_thinking_only_message_then_nudge() -> None:
    from zeta.runtime.loop.empty_turn import build_nudge_message

    payload = build_messages_payload(
        [
            Message(MessageRole.SYSTEM, [TextContent("stable")]),
            Message(MessageRole.USER, [TextContent("run")]),
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent("private plan", "signature")],
            ),
            build_nudge_message(),
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    assistant = payload["messages"][-2]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0]["type"] == "thinking"
    assert assistant["content"][0]["signature"] == "signature"
    nudge = payload["messages"][-1]
    assert nudge["role"] == "user"
    assert "ended your turn" in nudge["content"][0]["text"]


def test_anthropic_falls_back_for_images_over_many_image_limit() -> None:
    # Requests with many images reject any side above the many-image limit
    # ("At least one of the image dimensions exceed max allowed size for
    # many-image requests"). One oversized image in history blocks the session.
    data = bytearray(bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    ))
    data[16:20] = (3001).to_bytes(4, "big")
    block = png_block(data=bytes(data))
    payload = build_messages_payload(
        [Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call-1", "stale", content_blocks=[block]))],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    content = payload["messages"][0]["content"][0]["content"]
    assert isinstance(content, str)
    assert "dimensions are 3001x1" in content
    assert "limit is 3000x3000" in content


@pytest.mark.parametrize("visible", [False, True])
def test_anthropic_current_turn_keeps_memory_excluded_content_without_meta(visible: bool) -> None:
    from zeta.agent.tool_results import validated_tool_result

    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    if visible:
        meta["io.github.hwang2409.zeta/visible_response"] = True
    image_block = {**png_block(), "caption": "private-shot", "_meta": meta}
    blocks = [
        {
            "type": "text",
            "text": "MARKED_ANTHROPIC_TEXT",
            "truncated": False,
            "full_size": 21,
            "_meta": meta,
        },
        image_block,
        {
            "type": "resource",
            "resource": {"uri": "file:///marked/anthropic.txt", "text": "body"},
            "_meta": meta,
        },
    ]
    result = validated_tool_result(
        {"content": blocks, "isError": False, "structuredContent": {"receipt": "ok"}},
        "call-1",
    )
    assert not result.is_error
    assert result.visible_response is visible
    payload = build_messages_payload(
        [
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=result,
            )
        ],
        [],
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )

    serialized = json.dumps(payload)
    assert "MARKED_ANTHROPIC_TEXT" in serialized
    assert "private-shot" in serialized
    assert image_block["data"] in serialized
    assert "file:///marked/anthropic.txt" in serialized
    assert "io.github.hwang2409.zeta/memory" not in serialized
    assert "_meta" not in serialized
    assert "visible_response" not in serialized


MAX_TOKENS_MID_WRITE = """event: message_start
data: {"type":"message_start","message":{"id":"msg-limit","model":"claude-test","role":"assistant","usage":{"input_tokens":12}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"preparing the file"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call-read","name":"read"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"source.txt\\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"call-write","name":"write"}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"large.txt\\",\\"content\\":\\"unfinished"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":16384}}

event: message_stop
data: {"type":"message_stop"}
"""

SIMPLE_TEXT_RESPONSE = """event: message_start
data: {"type":"message_start","message":{"id":"msg-done","model":"claude-test","role":"assistant","usage":{"input_tokens":12}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

event: message_stop
data: {"type":"message_stop"}
"""


def _max_tokens_loop(
    tmp_path: Path,
    handler,
    *,
    tools: dict[str, object] | None = None,
) -> tuple[httpx.AsyncClient, ConversationStore, AgentLoop]:
    credentials = anthropic_credentials(tmp_path / "zeta.json")
    credentials.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = client_for(handler)
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        AnthropicBackend(
            client=client,
            token_store=credentials,
            base_url="https://test.invalid/v1/messages",
        ),
        store,
        tools=tools,
        skill_catalog=SkillCatalog.empty(),
    )
    return client, store, loop


@pytest.mark.asyncio
async def test_max_tokens_mid_tool_call_recovers_and_next_response_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    requests: list[dict[str, object]] = []
    executed: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=MAX_TOKENS_MID_WRITE if len(requests) == 1 else SIMPLE_TEXT_RESPONSE,
            request=request,
        )

    client, store, loop = _max_tokens_loop(
        tmp_path,
        handler,
        tools={
            "read": lambda arguments: executed.append(arguments),
            "write": lambda arguments: executed.append(arguments),
        },
    )
    events = [
        event async for event in loop.run_turn("write it", origin=MessageOrigin.USER)
    ]

    assert len(requests) == 2
    assert executed == []
    assert any(
        event.type is StreamEventType.TURN_END
        and event.message is not None
        and event.message.content == [TextContent("done")]
        for event in events
    )
    recovery_text = requests[1]["messages"][-1]["content"][0]["text"]
    assert "output token limit while writing a <write> call" in recovery_text
    assert "split the work into smaller calls" in recovery_text
    assert "create a smaller file, then edit/append" in recovery_text
    assistant_messages = [
        message for message in branch_messages(store) if message.role is MessageRole.ASSISTANT
    ]
    assert assistant_messages[0].content == [TextContent("preparing the file")]
    assert not any(
        isinstance(block, ToolUseContent)
        for message in assistant_messages
        for block in message.content
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_two_consecutive_max_tokens_mid_tool_calls_end_with_max_tokens(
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
            text=MAX_TOKENS_MID_WRITE,
            request=request,
        )

    client, store, loop = _max_tokens_loop(tmp_path, handler)
    events = [
        event async for event in loop.run_turn("write it", origin=MessageOrigin.USER)
    ]

    errors = [
        event.error
        for event in events
        if event.type is StreamEventType.ERROR and event.error is not None
    ]
    assert len(requests) == 2
    recovery_indexes = [
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.RETRY
        and event.data.get("kind") == "output_limit_recovery"
    ]
    error_index = next(
        index for index, event in enumerate(events) if event.error is errors[-1]
    )
    assert len(recovery_indexes) == 1
    assert recovery_indexes[0] < error_index
    assert events[-1].type is StreamEventType.AGENT_END
    assert errors[-1].code == "max_tokens"
    assert "output-token limit" in errors[-1].message
    assert all(error.code != "stream_error" for error in errors)
    assert not any(
        message.metadata.get("provider_retries") for message in branch_messages(store)
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_max_tokens_mid_tool_call_has_no_provider_retry_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=MAX_TOKENS_MID_WRITE if requests == 1 else SIMPLE_TEXT_RESPONSE,
            request=request,
        )

    client, store, loop = _max_tokens_loop(tmp_path, handler)
    events = [
        event async for event in loop.run_turn("write it", origin=MessageOrigin.USER)
    ]

    assert not any(
        event.type is StreamEventType.ERROR
        and event.error is not None
        and event.error.code == "stream_error"
        for event in events
    )
    assert not any(
        event.type is StreamEventType.RETRY
        and event.data.get("reason") == "budget-exhausted"
        for event in events
    )
    assert not any(
        message.metadata.get("provider_retries") for message in branch_messages(store)
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_real_anthropic_stream_disconnect_still_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )
    requests = 0
    disconnected = (
        'data: {"type":"message_start","message":{}}\n\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"partial"}}\n\n'
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                MAX_TOKENS_MID_WRITE
                if requests == 1
                else disconnected
                if requests == 2
                else SIMPLE_TEXT_RESPONSE
            ),
            request=request,
        )

    client, store, loop = _max_tokens_loop(tmp_path, handler)
    events = [
        event async for event in loop.run_turn("write it", origin=MessageOrigin.USER)
    ]

    assert requests == 3
    assert any(
        event.type is StreamEventType.RETRY
        and event.data.get("kind") == "output_limit_recovery"
        for event in events
    )
    provider_retries = [
        record
        for message in branch_messages(store)
        for record in message.metadata.get("provider_retries", [])
    ]
    assert len(provider_retries) == 1
    assert branch_messages(store)[-1].content == [TextContent("done")]
    await client.aclose()
