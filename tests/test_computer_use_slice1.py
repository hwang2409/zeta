"""Behavior tests for computer use slice 1 (ZETA-551): provider seam, tool, surfaces."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from contextlib import aclosing
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from rich.console import Console

from tests.support.completion import completion_control
from tests.support.credentials import anthropic_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, read_until, request, send
from zeta.agent.plan_mode import plan_mode_tool_schemas
from zeta.agent.tool_results import validated_tool_result
from zeta.config.settings import SettingsError, load_settings, resolve
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.project_context import ProjectContext
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import HALT_TEXT, ToolBatchOutcome, dispatch_tool_calls
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers.anthropic import (
    AnthropicApiKeyCredential,
    AnthropicBackend,
    AnthropicStreamError,
    OAuthTokens,
    _translate_event,
)
from zeta.providers.anthropic_payload import (
    COMPUTER_LEGACY_BETA,
    COMPUTER_LEGACY_TYPE,
    COMPUTER_TOOLSET_TYPE,
    build_messages_payload,
    request_betas,
)
from zeta.providers.codex_payload import build_responses_payload as build_codex_payload
from zeta.providers.ollama import _tools as ollama_tools
from zeta.runtime.composition import RuntimeComposition, compose_runtime
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.computer.executor import ExecutorFailure
from zeta.tools.computer.fake import DEFAULT_TARGET, FakeComputerExecutor
from zeta.tools.registry import ToolRegistry
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event, tool_summary

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def _tiny_png_b64(width: int = 8, height: int = 6) -> tuple[str, int]:
    image = Image.new("RGB", (width, height), color=(10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    raw = buffer.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw)


def _registry(
    tmp_path: Path,
    *,
    computer_executor: FakeComputerExecutor | None = None,
    tool_deny: tuple[str, ...] = (),
) -> ToolRegistry:
    return ToolRegistry(
        tmp_path,
        approval_policy=ApprovalPolicy(default=ApprovalDecision.ALLOW),
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        inbox_enabled=False,
        code_mode_enabled=False,
        tool_deny=tool_deny,
        computer_executor=computer_executor,
    )


def _loop(tmp_path: Path, registry: ToolRegistry) -> tuple[AgentLoop, ConversationStore]:
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    loop = AgentLoop(FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty())
    return loop, store


async def _compose_session(
    home: Path, cwd: Path, model: str, settings_toml: str | None = None
) -> RuntimeComposition:
    home.mkdir(mode=0o700, exist_ok=True)
    if settings_toml is not None:
        (home / "settings.toml").write_text(settings_toml, encoding="utf-8")
    loaded = load_settings(home=home)
    config = resolve(
        loaded.settings,
        cli_provider="claude",
        cli_model=model,
        cli_yolo=None,
        cli_token_budget=None,
    )
    return await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=cwd,
        manager=SessionManager(home),
        config=config,
        provider="claude",
        model=model,
        project_context=ProjectContext(system_prompt="sys", files=()),
        backend_builder=lambda provider, selected, *_a, **_kw: (FakeBackend([]), selected or model),
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        auto_project=False,
    )


async def _dispatch_batch(loop: AgentLoop, calls: list[ToolCall]) -> list[ToolResult]:
    batch = ToolBatchOutcome(loop, calls, validated_tool_result)
    return [
        event.tool_result
        async for event in dispatch_tool_calls(batch)
        if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None
    ]


def _render_plain(renderable: Any, width: int = 120) -> str:
    buffer = StringIO()
    Console(file=buffer, width=width, force_terminal=False, color_system=None).print(renderable)
    return buffer.getvalue()


def _sse_stream(events: list[tuple[str, dict[str, Any]]]) -> bytes:
    return "".join(
        f"event: {kind}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
        for kind, payload in events
    ).encode("utf-8")


def _tool_sse(model: str, blocks: list[tuple[dict[str, Any], str]]) -> bytes:
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": {
            "id": f"msg-{model}", "model": model, "role": "assistant", "usage": {"input_tokens": 10},
        }}),
    ]
    for index, (content_block, partial_json) in enumerate(blocks):
        events.extend([
            ("content_block_start", {"type": "content_block_start", "index": index, "content_block": content_block}),
            ("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                "type": "input_json_delta", "partial_json": partial_json,
            }}),
            ("content_block_stop", {"type": "content_block_stop", "index": index}),
        ])
    events.extend([
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 12}}),
        ("message_stop", {"type": "message_stop"}),
    ])
    return _sse_stream(events)


def _text_sse(model: str, text: str = "done") -> bytes:
    return _sse_stream([
        ("message_start", {"type": "message_start", "message": {
            "id": "m1", "model": model, "role": "assistant", "usage": {"input_tokens": 5},
        }}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
        ("message_stop", {"type": "message_stop"}),
    ])


# Test 1: parse (toolset stream, legacy stream, wire_input collision + halt, public frame passthrough)
@pytest.mark.asyncio
async def test_1_parse_toolset_legacy_and_action_collision_halts_batch(tmp_path: Path) -> None:
    toolset_sse = _tool_sse("claude-opus-5-5", [
        ({"type": "tool_use", "id": "call-click", "name": "left_click", "toolset_name": "computer", "input": {}}, '{"coordinate":[32,24]}'),
        ({"type": "tool_use", "id": "call-collision", "name": "left_click", "toolset_name": "computer", "input": {}}, '{"action":"bogus","coordinate":[1,2]}'),
    ])
    legacy_sse = _tool_sse("claude-sonnet-4-6", [
        ({"type": "tool_use", "id": "call-click", "name": "computer", "input": {}}, '{"action":"left_click","coordinate":[32,24]}'),
    ])
    streams = iter([toolset_sse, legacy_sse])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=next(streams))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = AnthropicBackend(
            token_store=AnthropicApiKeyCredential("sk-ant-test"),
            model="claude-opus-5-5",
            client=client,
            diagnostics_path=tmp_path / "diag.jsonl",
        )
        progress_names: list[str] = []
        toolset_message = legacy_message = None
        async for event in backend.complete([Message(MessageRole.USER, [TextContent("click")])], [], control=completion_control()):
            if event.type is StreamEventType.MESSAGE_UPDATE and event.tool_call is not None:
                progress_names.append(event.tool_call.name)
            if event.type is StreamEventType.MESSAGE_END:
                toolset_message = event.message
        async for event in backend.complete([Message(MessageRole.USER, [TextContent("click")])], [], control=completion_control()):
            if event.type is StreamEventType.MESSAGE_END:
                legacy_message = event.message

    assert progress_names == ["computer", "computer"]
    assert toolset_message is not None and legacy_message is not None
    ts_calls = [b.tool_call for b in toolset_message.content if isinstance(b, ToolUseContent)]
    leg_calls = [b.tool_call for b in legacy_message.content if isinstance(b, ToolUseContent)]
    assert ts_calls[0] == ToolCall("call-click", "computer", {"action": "left_click", "coordinate": [32, 24]})
    assert leg_calls[0] == ts_calls[0]
    collision_call = ts_calls[1]
    assert collision_call == ToolCall(
        "call-collision", "computer", {"action": "left_click", "wire_input": {"action": "bogus", "coordinate": [1, 2]}}
    )

    # Empty toolset_name is rejected; valid toolset_name passes through public messages_events frames.
    with pytest.raises(AnthropicStreamError):
        _translate_event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "left_click", "toolset_name": ""}},
            {}, set(), set(), {},
        )
    pub = _translate_event(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "left_click", "toolset_name": "computer"}},
        {}, set(), set(), {}, messages_events=True,
    )
    assert pub is not None and pub.frame["content_block"]["toolset_name"] == "computer"

    # F9: wire_input fails validation -> is_error -> halts the next computer call; replay emits wire_input verbatim.
    fake = FakeComputerExecutor()
    registry = _registry(tmp_path, computer_executor=fake)
    loop, store = _loop(tmp_path, registry)
    try:
        results = await _dispatch_batch(loop, [collision_call, ToolCall("call-after", "computer", {"action": "screenshot"})])
        assert results[0].is_error is True
        assert results[1].is_error is True and results[1].content == HALT_TEXT
        assert fake.actions == []
        replay = build_messages_payload(
            [
                Message(MessageRole.USER, [TextContent("go")]),
                Message(MessageRole.ASSISTANT, [ToolUseContent(collision_call)]),
                Message(MessageRole.TOOL_RESULT, [TextContent("err")], tool_result=ToolResult(collision_call.id, "err", is_error=True)),
            ],
            registry.schemas,
            model="claude-opus-5-5",
            max_tokens=4096,
            thinking_budget=0,
        )
        assert replay["messages"][1]["content"][0] == {
            "type": "tool_use",
            "id": "call-collision",
            "name": "left_click",
            "toolset_name": "computer",
            "input": {"action": "bogus", "coordinate": [1, 2]},
        }
    finally:
        await loop.close()
        store.close()


# Test 2: toolset payload (claude-opus-5-5, image result, halt result [N6], interrupted stand-in,
# missing/non-string action [N7], policy-narrowed configs)
@pytest.mark.asyncio
async def test_2_toolset_payload_shapes_echoes_and_policy_configs(tmp_path: Path) -> None:
    registry = _registry(tmp_path, computer_executor=FakeComputerExecutor())
    narrowed_registry = _registry(tmp_path, computer_executor=FakeComputerExecutor(), tool_deny=("computer(type)",))
    try:
        schemas = registry.schemas
        narrowed_schemas = narrowed_registry.schemas
    finally:
        await registry.close()
        await narrowed_registry.close()

    png_b64, png_size = _tiny_png_b64()
    shot_call = ToolCall("c-shot", "computer", {"action": "screenshot"})
    fail_call = ToolCall("c-click", "computer", {"action": "left_click", "coordinate": [10, 20]})
    halt_call = ToolCall("c-halt", "computer", {"action": "type", "text": "hello"})
    interrupted_call = ToolCall("c-int", "computer", {"action": "key", "text": "Return"})
    bad_action_call = ToolCall("c-bad", "computer", {"action": 42})

    messages = [
        Message(MessageRole.USER, [TextContent("start")]),
        Message(MessageRole.ASSISTANT, [
            ToolUseContent(shot_call), ToolUseContent(fail_call), ToolUseContent(halt_call), ToolUseContent(bad_action_call),
        ]),
        Message(MessageRole.TOOL_RESULT, [TextContent("screenshot 8x6")], tool_result=ToolResult(
            shot_call.id, "screenshot 8x6", is_error=False,
            content_blocks=[
                {"type": "text", "text": "screenshot 8x6", "truncated": False, "full_size": 14},
                {"type": "image", "data": png_b64, "mimeType": "image/png", "width": 8, "height": 6, "size": png_size},
            ],
            structured_content={"format": "png", "width": 8, "height": 6, "original": {"width": 16, "height": 12}},
        )),
        Message(MessageRole.TOOL_RESULT, [TextContent("needs_foreground: blocked")], tool_result=ToolResult(fail_call.id, "needs_foreground: blocked", is_error=True)),
        Message(MessageRole.TOOL_RESULT, [TextContent(HALT_TEXT)], tool_result=ToolResult(halt_call.id, HALT_TEXT, is_error=True)),
        Message(MessageRole.TOOL_RESULT, [TextContent("invalid action")], tool_result=ToolResult(bad_action_call.id, "invalid action", is_error=True)),
        Message(MessageRole.ASSISTANT, [ToolUseContent(interrupted_call)]),
        Message(MessageRole.USER, [TextContent("continue")]),
    ]

    payload = build_messages_payload(messages, schemas, model="claude-opus-5-5", max_tokens=4096, thinking_budget=0)
    assert payload["tools"][0] == {"type": COMPUTER_TOOLSET_TYPE}
    assert "cache_control" not in payload["tools"][0] and "cache_control" in payload["tools"][-1]
    assert request_betas(payload) == ()

    tool_uses = {
        b["id"]: b
        for m in payload["messages"] if m["role"] == "assistant"
        for b in m["content"] if b.get("type") == "tool_use"
    }
    assert tool_uses["c-shot"] == {"type": "tool_use", "id": "c-shot", "name": "screenshot", "toolset_name": "computer", "input": {}}
    assert tool_uses["c-click"] == {"type": "tool_use", "id": "c-click", "name": "left_click", "toolset_name": "computer", "input": {"coordinate": [10, 20]}}
    assert tool_uses["c-halt"]["name"] == "type" and tool_uses["c-halt"]["toolset_name"] == "computer" and "action" not in tool_uses["c-halt"]["input"]
    assert tool_uses["c-int"]["name"] == "key" and tool_uses["c-int"]["toolset_name"] == "computer"
    assert tool_uses["c-bad"] == {"type": "tool_use", "id": "c-bad", "name": "computer", "input": {"action": 42}}

    tool_results = {
        b["tool_use_id"]: b
        for m in payload["messages"] if m["role"] == "user"
        for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"
    }
    for call_id in ("c-shot", "c-click", "c-halt", "c-int"):
        assert tool_results[call_id]["toolset_name"] == "computer", call_id
    assert tool_results["c-halt"]["content"] == HALT_TEXT and tool_results["c-halt"]["is_error"] is True
    assert "toolset_name" not in tool_results["c-bad"]

    narrowed_payload = build_messages_payload(
        [Message(MessageRole.USER, [TextContent("hi")])], narrowed_schemas,
        model="claude-opus-5-5", max_tokens=4096, thinking_budget=0,
    )
    assert narrowed_payload["tools"][0] == {"type": COMPUTER_TOOLSET_TYPE, "configs": {"type": {"enabled": False}}}


# Test 3: plain history (F1) when setting off or in plan mode on claude-opus-5-5
@pytest.mark.asyncio
async def test_3_plain_history_when_no_computer_entry_setting_off_and_plan_mode(tmp_path: Path) -> None:
    call = ToolCall("c-1", "computer", {"action": "left_click", "coordinate": [5, 6]})
    messages = [
        Message(MessageRole.USER, [TextContent("click")]),
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        Message(MessageRole.TOOL_RESULT, [TextContent("OK")], tool_result=ToolResult("c-1", "OK", is_error=False)),
        Message(MessageRole.USER, [TextContent("now plan")]),
    ]
    off_registry = _registry(tmp_path, computer_executor=None)
    on_registry = _registry(tmp_path, computer_executor=FakeComputerExecutor())
    try:
        off_schemas, on_schemas = off_registry.schemas, on_registry.schemas
    finally:
        await off_registry.close()
        await on_registry.close()
    plan_schemas = plan_mode_tool_schemas(FakeBackend([]), on_schemas)

    for schemas in (off_schemas, plan_schemas):
        payload = build_messages_payload(messages, schemas, model="claude-opus-5-5", max_tokens=4096, thinking_budget=0)
        assert not any(t.get("type") in {COMPUTER_TOOLSET_TYPE, COMPUTER_LEGACY_TYPE} for t in payload.get("tools", []))
        assert "toolset_name" not in json.dumps(payload)
        assert payload["messages"][1]["content"][0] == {
            "type": "tool_use", "id": "c-1", "name": "computer", "input": {"action": "left_click", "coordinate": [5, 6]},
        }


# Test 4: unsupported model (F2 + N2)
@pytest.mark.asyncio
async def test_4_unsupported_model_omits_entry_uses_plain_history_and_emits_notice(tmp_path: Path) -> None:
    home = tmp_path / "home"
    composition = await _compose_session(home, tmp_path, "claude-haiku-4-5", '[computer]\nexecutor = "fake"\n')
    expected_notice = "computer use is not available on claude-haiku-4-5; the computer tool stays hidden for this model"
    try:
        assert composition.notices == (expected_notice,)
        call = ToolCall("c-1", "computer", {"action": "screenshot"})
        payload = build_messages_payload(
            [
                Message(MessageRole.USER, [TextContent("look")]),
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                Message(MessageRole.TOOL_RESULT, [TextContent("ok")], tool_result=ToolResult("c-1", "ok")),
            ],
            composition.loop.tool_registry.schemas,
            model="claude-haiku-4-5",
            max_tokens=4096,
            thinking_budget=0,
        )
        assert not any(t.get("type") in {COMPUTER_TOOLSET_TYPE, COMPUTER_LEGACY_TYPE} for t in payload.get("tools", []))
        assert request_betas(payload) == ()
        assert "toolset_name" not in json.dumps(payload)
        assert payload["messages"][1]["content"][0]["name"] == "computer"
    finally:
        await composition.loop.close()
        composition.opened.store.close()

    # N2: serve delivers the same composition notice as a harness_notice event on new_session.
    server = ZetaServer(
        home=home, cwd=tmp_path, port=0, provider="claude",
        backend_factory=lambda provider, model, backend_home: (FakeBackend([]), model or "claude-haiku-4-5"),
    )
    await server.start()
    assert server.port is not None
    token = json.loads((home / "run" / f"serve.tcp.{server.port}.json").read_text())["token"]
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
    try:
        await request(reader, writer, 1, "hello", {"protocol_version": "1.2", "token": token})
        await send(reader, writer, 2, "new_session", {"provider": "claude", "model": "claude-haiku-4-5"})
        frames = await read_until(reader, lambda f: f.get("id") == 2, what="new_session response")
        await send(reader, writer, 3, "status", {})
        frames += await read_until(reader, lambda f: f.get("id") == 3, what="status response")
        notice_events = [
            f["params"]["data"] for f in frames
            if f.get("method") == "event" and f.get("params", {}).get("event") == "sub_agent_receipt"
        ]
        assert any(d.get("kind") == "harness_notice" and d.get("text") == expected_notice for d in notice_events), frames
    finally:
        await close_serve(server, writer)


# Test 5: legacy payload (claude-sonnet-4-6) + beta header for both credential types
@pytest.mark.asyncio
async def test_5_legacy_payload_size_and_beta_header_for_both_credentials(tmp_path: Path) -> None:
    fake = FakeComputerExecutor(width=2000, height=1000, scale=2.0)
    registry = _registry(tmp_path, computer_executor=fake)
    loop, store = _loop(tmp_path, registry)
    try:
        [shot] = await _dispatch_batch(loop, [ToolCall("shot-1", "computer", {"action": "screenshot"})])
        assert not shot.is_error
        expected_w, expected_h = shot.structured_content["width"], shot.structured_content["height"]
        schemas = registry.schemas

        call = ToolCall("c-1", "computer", {"action": "left_click", "coordinate": [10, 20]})
        messages = [
            Message(MessageRole.USER, [TextContent("click")]),
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            Message(MessageRole.TOOL_RESULT, [TextContent("OK")], tool_result=ToolResult("c-1", "OK")),
            Message(MessageRole.USER, [TextContent("next")]),
        ]

        captured: list[tuple[dict[str, str], dict[str, Any]]] = []
        done_sse = _text_sse("claude-sonnet-4-6")

        def handler(req: httpx.Request) -> httpx.Response:
            captured.append(({k.lower(): v for k, v in req.headers.items()}, json.loads(req.content.decode("utf-8"))))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=done_sse)

        oauth_store = anthropic_credentials(tmp_path / "oauth-home")
        oauth_store.save(OAuthTokens("oauth-access", "oauth-refresh", 9_999_999_999.0))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for credential in (oauth_store, AnthropicApiKeyCredential("sk-ant-static")):
                backend = AnthropicBackend(
                    token_store=credential, model="claude-sonnet-4-6",
                    client=client, diagnostics_path=tmp_path / "diag.jsonl",
                )
                async for _event in backend.complete(messages, schemas, control=completion_control()):
                    pass

        assert len(captured) == 2
        for headers, payload in captured:
            assert COMPUTER_LEGACY_BETA in headers["anthropic-beta"].split(",")
            assert payload["tools"][0] == {
                "type": COMPUTER_LEGACY_TYPE,
                "name": "computer",
                "display_width_px": expected_w,
                "display_height_px": expected_h,
                "enable_zoom": True,
            }
            assert "toolset_name" not in json.dumps(payload)
            assert payload["messages"][1]["content"][0] == {
                "type": "tool_use", "id": "c-1", "name": "computer", "input": {"action": "left_click", "coordinate": [10, 20]},
            }
    finally:
        await loop.close()
        store.close()


# Test 6: Codex (and Ollama) skip client_tool schemas; Codex replays computer call as function_call
@pytest.mark.asyncio
async def test_6_codex_and_ollama_skip_computer_schema_and_codex_replays_history(tmp_path: Path) -> None:
    registry = _registry(tmp_path, computer_executor=FakeComputerExecutor())
    try:
        schemas = registry.schemas
    finally:
        await registry.close()
    assert any(schema["name"] == "computer" for schema in schemas)

    call = ToolCall("c-1", "computer", {"action": "left_click", "coordinate": [12, 34]})
    messages = [
        Message(MessageRole.USER, [TextContent("go")]),
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        Message(MessageRole.TOOL_RESULT, [TextContent("OK")], tool_result=ToolResult("c-1", "OK")),
    ]
    codex_payload = build_codex_payload(messages, schemas, model="gpt-5.3-codex")
    assert all(tool["name"] != "computer" for tool in codex_payload.get("tools", []))
    fn_calls = [item for item in codex_payload["input"] if item.get("type") == "function_call"]
    assert len(fn_calls) == 1 and fn_calls[0]["name"] == "computer"
    assert json.loads(fn_calls[0]["arguments"]) == {"action": "left_click", "coordinate": [12, 34]}
    assert all(tool["function"]["name"] != "computer" for tool in ollama_tools(schemas))


# Test 7: batch halt, effect text, ExecutorFailure.completed [N5], release_all() [N5], later bash runs
@pytest.mark.asyncio
async def test_7_batch_halt_stops_later_computer_calls_and_runs_other_tools(tmp_path: Path) -> None:
    fake = FakeComputerExecutor(
        fail={1: ExecutorFailure("needs_foreground", "target window is not focused", completed=True)},
        effects={"left_click": "clicked button"},
    )
    registry = _registry(tmp_path, computer_executor=fake)
    loop, store = _loop(tmp_path, registry)
    try:
        await _dispatch_batch(loop, [ToolCall("init-shot", "computer", {"action": "screenshot"})])
        fake.actions.clear()
        fake.released_count = 0

        results = await _dispatch_batch(loop, [
            ToolCall("c-1", "computer", {"action": "left_click", "coordinate": [10, 10]}),
            ToolCall("c-2", "computer", {"action": "left_click", "coordinate": [20, 20]}),
            ToolCall("c-3", "computer", {"action": "type", "text": "never"}),
            ToolCall("c-4", "computer", {"action": "key", "text": "Return"}),
            ToolCall("b-1", "bash", {"command": "printf 'still-ran'"}),
        ])
        assert [r.tool_call_id for r in results] == ["c-1", "c-2", "c-3", "c-4", "b-1"]
        assert results[0].is_error is False and results[0].content == "clicked button"
        assert results[1].is_error is True and results[1].content == "needs_foreground: target window is not focused; the action was performed"
        assert results[2].is_error is True and results[2].content == HALT_TEXT
        assert results[3].is_error is True and results[3].content == HALT_TEXT
        assert results[4].is_error is False and "still-ran" in results[4].content
        assert len(fake.actions) == 2
        assert fake.released_count == 0
    finally:
        await loop.close()
        store.close()


# Test 7b: held input persists across tool batches, releases at agent turn end and on abort/cancel,
# and release_all() failures are logged and swallowed without replacing turn or batch outcomes.
@pytest.mark.asyncio
async def test_7b_release_all_at_turn_end_and_abort_swallows_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeComputerExecutor()
    registry = _registry(tmp_path, computer_executor=fake)
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[
            ToolCall("s-1", "computer", {"action": "screenshot"}),
            ToolCall("d-1", "computer", {"action": "left_mouse_down", "coordinate": [10, 20]}),
        ]),
        ScriptedTurn(tool_calls=[
            ToolCall("m-1", "computer", {"action": "mouse_move", "coordinate": [30, 40]}),
        ]),
        ScriptedTurn([TextContent("drag finished")]),
    ])
    store = ConversationStore(tmp_path / "turn-session", cwd=tmp_path)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())
    turn_end_states: list[tuple[bool, int]] = []
    agent_end_state: tuple[bool, int] | None = None
    try:
        async for event in loop.run_turn("drag it", origin=MessageOrigin.USER):
            if event.type is StreamEventType.TURN_END:
                turn_end_states.append((fake.mouse_down, fake.released_count))
            elif event.type is StreamEventType.AGENT_END:
                agent_end_state = (fake.mouse_down, fake.released_count)
        # Held across batch 1 and batch 2; released once at agent turn end.
        assert turn_end_states[:2] == [(True, 0), (True, 0)]
        assert agent_end_state == (False, 1)

        # Abort during computer(wait) cancels via run_handler_with_abort and calls release_all().
        fake.released_count = 0
        await _dispatch_batch(loop, [ToolCall("d-2", "computer", {"action": "left_mouse_down", "coordinate": [10, 20]})])
        assert fake.mouse_down is True and fake.released_count == 0

        abort_signal = AbortSignal()
        batch = ToolBatchOutcome(loop, [ToolCall("w-1", "computer", {"action": "wait", "duration": 30})], validated_tool_result)
        wait_results: list[ToolResult] = []
        async for event in dispatch_tool_calls(batch, abort_signal=abort_signal):
            if event.type is StreamEventType.TOOL_EXECUTION_START:
                abort_signal.abort()
            elif event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None:
                wait_results.append(event.tool_result)
        assert len(wait_results) == 1 and wait_results[0].is_canceled is True
        assert fake.mouse_down is False and fake.released_count == 1
    finally:
        await loop.close()
        store.close()

    # Failing release_all() is logged and swallowed: never replaces a turn or cancelled batch outcome.
    class FailingReleaseExecutor(FakeComputerExecutor):
        async def release_all(self) -> None:
            self.released_count += 1
            raise RuntimeError("release fault")

    bad_fake = FailingReleaseExecutor()
    bad_cwd = tmp_path / "bad-rel"
    bad_cwd.mkdir()
    bad_registry = _registry(bad_cwd, computer_executor=bad_fake)
    bad_backend = FakeBackend([ScriptedTurn([TextContent("ok anyway")])])
    bad_store = ConversationStore(tmp_path / "bad-rel-session", cwd=bad_cwd)
    bad_loop = AgentLoop(bad_backend, bad_store, registry=bad_registry, skill_catalog=SkillCatalog.empty())
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            events = [event async for event in bad_loop.run_turn("hi", origin=MessageOrigin.USER)]
        assert any(event.type is StreamEventType.AGENT_END for event in events)
        assert bad_fake.released_count == 1
        assert any("release_all failed" in rec.message for rec in caplog.records)

        # Cancelled batch still raises CancelledError, not RuntimeError from release_all().
        caplog.clear()
        batch = ToolBatchOutcome(bad_loop, [ToolCall("w-2", "computer", {"action": "wait", "duration": 30})], validated_tool_result)

        async def run_and_cancel() -> None:
            async with aclosing(dispatch_tool_calls(batch)) as stream:
                async for event in stream:
                    if event.type is StreamEventType.TOOL_EXECUTION_START:
                        raise asyncio.CancelledError

        with caplog.at_level(logging.WARNING), pytest.raises(asyncio.CancelledError):
            await run_and_cancel()
        assert bad_fake.released_count == 2
        assert any("release_all failed" in rec.message for rec in caplog.records)
    finally:
        # close() calls release_all(); swallow expected fault in test teardown.
        bad_fake.release_all = FakeComputerExecutor.release_all.__get__(bad_fake, FakeComputerExecutor)
        await bad_loop.close()
        bad_store.close()


# Test 8: scaling + target + N1 title stability + N4 structured_content + N5 zoom stale
@pytest.mark.asyncio
async def test_8_scaling_target_local_points_cursor_and_zoom_staleness(tmp_path: Path) -> None:
    fake = FakeComputerExecutor(
        width=2560, height=1600, scale=2.0, origin=(100.0, 50.0), target=DEFAULT_TARGET, title="Untitled",
    )
    registry = _registry(tmp_path, computer_executor=fake)
    loop, store = _loop(tmp_path, registry)
    try:
        [shot] = await _dispatch_batch(loop, [ToolCall("s-1", "computer", {"action": "screenshot"})])
        assert shot.is_error is False
        assert shot.content.splitlines()[0] == "screenshot 1356x847"
        assert shot.structured_content == {
            "format": "png", "width": 1356, "height": 847, "original": {"width": 2560, "height": 1600},
        }

        # N1: changing the mutable window title does not break target identity equality.
        fake.title = "Untitled — Edited"
        [click] = await _dispatch_batch(loop, [ToolCall("c-1", "computer", {"action": "left_click", "coordinate": [678, 423]})])
        assert click.is_error is False
        member, target, args = fake.actions[-1]
        assert member == "left_click" and target == DEFAULT_TARGET
        assert args["point"][0] == pytest.approx(640.0)
        assert args["point"][1] == pytest.approx(399.53, abs=0.01)

        [pos] = await _dispatch_batch(loop, [ToolCall("p-1", "computer", {"action": "cursor_position"})])
        assert pos.is_error is False and pos.content == "678, 423"

        [oob] = await _dispatch_batch(loop, [ToolCall("c-oob", "computer", {"action": "left_click", "coordinate": [1356, 0]})])
        assert oob.is_error is True and oob.content.startswith("bad_request:")

        fake.cursor_target = "fake pid 2 start 99 window 9"
        [stale_pos] = await _dispatch_batch(loop, [ToolCall("p-stale", "computer", {"action": "cursor_position"})])
        assert stale_pos.is_error is True and stale_pos.content.startswith("stale:")

        # Valid zoom does not overwrite screenshot geometry; changed frame size yields stale (N5).
        fake.cursor_target = None
        [zoom_ok] = await _dispatch_batch(loop, [ToolCall("z-ok", "computer", {"action": "zoom", "region": [0, 0, 100, 100]})])
        assert zoom_ok.is_error is False
        assert registry.definition_reference("computer").schema()["client_tool"]["image_width"] == 1356

        fake.width = 1920
        [stale_zoom] = await _dispatch_batch(loop, [ToolCall("z-stale", "computer", {"action": "zoom", "region": [0, 0, 100, 100]})])
        assert stale_zoom.is_error is True and stale_zoom.content.startswith("stale:")
    finally:
        await loop.close()
        store.close()


# Test 9: separation between computer(wait) and zeta wait
@pytest.mark.asyncio
async def test_9_computer_wait_and_zeta_wait_dispatch_separately(tmp_path: Path) -> None:
    fake = FakeComputerExecutor()
    registry = _registry(tmp_path, computer_executor=fake)
    zeta_wait_calls: list[dict[str, Any]] = []

    async def spy_wait(arguments: dict[str, Any]) -> str:
        zeta_wait_calls.append(dict(arguments))
        return "zeta-waited"

    registry.register(
        "wait", spy_wait, binding="shared", requires_approval=False,
        parameters={"type": "object", "properties": {"task_ids": {"type": "array", "items": {"type": "string"}}}, "additionalProperties": False},
    )
    loop, store = _loop(tmp_path, registry)
    try:
        results = await _dispatch_batch(loop, [
            ToolCall("cu-wait", "computer", {"action": "wait", "duration": 0}),
            ToolCall("z-wait", "wait", {"task_ids": ["task-1"]}),
        ])
        assert [r.is_error for r in results] == [False, False]
        assert results[0].content == "OK" and results[1].content == "zeta-waited"
        assert fake.actions == []
        assert zeta_wait_calls == [{"task_ids": ["task-1"]}]
    finally:
        await loop.close()
        store.close()


# Test 10: enable path (off by default, [computer] executor = "fake", project stripped, clone drops + N3 close ownership)
@pytest.mark.asyncio
async def test_10_enable_off_by_default_root_only_and_close_ownership(tmp_path: Path) -> None:
    bad_home = tmp_path / "bad-home"
    bad_home.mkdir(mode=0o700)
    (bad_home / "settings.toml").write_text('[computer]\nexecutor = "real"\n', encoding="utf-8")
    with pytest.raises(SettingsError):
        load_settings(home=bad_home)

    # Untrusted project [computer] is stripped with a warning.
    proj = tmp_path / "proj" / ".zeta"
    proj.mkdir(parents=True)
    (proj / "settings.toml").write_text('[computer]\nexecutor = "fake"\n', encoding="utf-8")
    loaded_proj = load_settings(home=tmp_path / "empty-home", project_dir=proj)
    assert loaded_proj.settings.computer_executor is None
    assert any("computer" in w for w in loaded_proj.warnings)

    comp_default = await _compose_session(tmp_path / "default-home", tmp_path, "claude-opus-5-5")
    try:
        assert all(s["name"] != "computer" for s in comp_default.loop.tool_registry.schemas)
    finally:
        await comp_default.loop.close()
        comp_default.opened.store.close()

    comp_enabled = await _compose_session(
        tmp_path / "enabled-home", tmp_path, "claude-opus-5-5", '[computer]\nexecutor = "fake"\n',
    )
    child_store = ConversationStore(tmp_path / "child-session", cwd=tmp_path)
    root_registry = comp_enabled.loop.tool_registry
    executor = root_registry.computer_executor
    assert executor is not None and comp_enabled.notices == ()
    assert any(s["name"] == "computer" for s in root_registry.schemas)
    clone = root_registry.clone_for_session(child_store)
    try:
        assert clone.computer_executor is None
        assert all(s["name"] != "computer" for s in clone.schemas)
        await clone.close()
        assert executor.closed is False
    finally:
        await comp_enabled.loop.close()
        assert executor.closed is True
        child_store.close()
        comp_enabled.opened.store.close()


# Test 11: TUI rendering via tui/render.py (open card + folded tool_summary [N4] + wait + halt/error)
def test_11_tui_render_computer_screenshot_folded_summary_wait_and_halt() -> None:
    png_b64, png_size = _tiny_png_b64(1356, 847)
    shot_event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("t-shot", "computer", {"action": "screenshot"}),
        tool_result=ToolResult(
            "t-shot", "screenshot 1356x847", is_error=False,
            content_blocks=[
                {"type": "text", "text": "screenshot 1356x847", "truncated": False, "full_size": 19},
                {"type": "image", "data": png_b64, "mimeType": "image/png", "width": 1356, "height": 847, "size": png_size},
            ],
            structured_content={"format": "png", "width": 1356, "height": 847, "original": {"width": 2560, "height": 1600}},
        ),
    )
    rendered_shot = render_event(shot_event)
    assert isinstance(rendered_shot, Fold)
    assert "computer screenshot · image 1356x847" in tool_summary(shot_event).plain
    assert "computer screenshot · image 1356x847" in _render_plain(rendered_shot.summary)
    assert "computer screenshot · image 1356x847" in _render_plain(rendered_shot.full)

    wait_event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("t-wait", "computer", {"action": "wait", "duration": 2}),
        tool_result=ToolResult("t-wait", "OK", is_error=False),
    )
    rendered_wait = render_event(wait_event)
    assert isinstance(rendered_wait, Fold)
    assert "computer wait 2s" in rendered_wait.summary.plain
    assert "computer wait 2s" in _render_plain(rendered_wait.full)

    halt_event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("t-halt", "computer", {"action": "left_click", "coordinate": [10, 20]}),
        tool_result=ToolResult("t-halt", HALT_TEXT, is_error=True),
    )
    rendered_halt = render_event(halt_event)
    assert not isinstance(rendered_halt, Fold)
    halt_plain = _render_plain(rendered_halt)
    assert "computer left_click (10, 20)" in halt_plain and HALT_TEXT in halt_plain

    # Running card strips unsafe terminal control sequences from raw coordinate/region elements.
    for args in (
        {"action": "left_click", "coordinate": ["\x1b[2J10", 20]},
        {"action": "left_click_drag", "start_coordinate": ["\x1b]0;pwn\x071", 2], "coordinate": [3, "\x1b[2J4"]},
        {"action": "zoom", "region": [0, "\x1b]0;title\x071", 2, 3]},
    ):
        running_plain = _render_plain(
            render_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_START,
                    tool_call=ToolCall("t-ctrl", "computer", args),
                )
            )
        )
        assert "\x1b" not in running_plain and "\x07" not in running_plain


# Test 12: serve via the TCP harness (scripted provider stream): tool_end and session_read match image block
@pytest.mark.asyncio
async def test_12_serve_tcp_tool_end_and_session_read_carry_screenshot_image_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text('[retention]\ndays = 0\n\n[computer]\nexecutor = "fake"\n', encoding="utf-8")
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("cu-shot", "computer", {"action": "screenshot"})]),
        ScriptedTurn([TextContent("captured")]),
    ])
    server = ZetaServer(
        home=home, cwd=tmp_path, port=0, provider="claude",
        backend_factory=lambda provider, model, backend_home: (backend, model or "claude-opus-5-5"),
        approval_reconnect_grace=0,
    )
    await server.start()
    assert server.port is not None
    token = json.loads((home / "run" / f"serve.tcp.{server.port}.json").read_text())["token"]
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port, limit=4 * 1024 * 1024)
    try:
        features = ["session_history_fidelity", "session_history_read_v1", "session_replay_seq"]
        hello = await request(reader, writer, 1, "hello", {"protocol_version": "1.2", "token": token, "features": features})
        assert "result" in hello[-1]
        created = await request(reader, writer, 2, "new_session", {"provider": "claude", "model": "claude-opus-5-5"})
        session_id = created[-1]["result"]["session"]["session_id"]
        policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
        assert policy is not None
        policy.default = ApprovalDecision.ALLOW

        await request(reader, writer, 3, "send", {"text": "take a screenshot"})
        frames = await frames_until_event(reader, "agent_end")
        [end] = [f["params"] for f in frames if f.get("params", {}).get("event") == "tool_end"]
        assert end["tool_call"] == {
            "id": "cu-shot", "name": "computer", "arguments": {"action": "screenshot"}, "arguments_truncated": False,
        }
        live_result = end["tool_result"]
        assert live_result["is_error"] is False
        assert live_result["structured_content"] == {
            "format": "png", "width": 1356, "height": 847, "original": {"width": 2560, "height": 1600},
        }
        [live_img] = [b for b in live_result.get("content_blocks", []) if b.get("type") == "image"]
        assert (live_img["mimeType"], live_img["width"], live_img["height"]) == ("image/png", 1356, 847)

        # Switch to a second session so session_history_read reads the stored session via session_read.
        await request(reader, writer, 4, "new_session", {"provider": "claude", "model": "claude-opus-5-5"})
        read_reply = await request(reader, writer, 5, "session_history_read", {"session_id": session_id})
        assert "result" in read_reply[-1], read_reply[-1]
        [stored] = [
            row["tool_result"] for row in read_reply[-1]["result"]["messages"]
            if row.get("role") == "tool_result" and row.get("tool_result")
        ]
        assert stored["tool_call_id"] == "cu-shot"
        assert stored["structured_content"] == live_result["structured_content"]
        [stored_img] = [b for b in stored.get("content_blocks", []) if b.get("type") == "image"]
        assert (stored_img["mimeType"], stored_img["width"], stored_img["height"], stored_img["size"], stored_img["data_omitted"]) == (
            "image/png", 1356, 847, live_img["size"], True
        )
    finally:
        await close_serve(server, writer)
