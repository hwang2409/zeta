"""Per-request model timing in the assistant row, through each real provider stream."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.support.branch_reads import branch_entries
from tests.support.credentials import anthropic_credentials, codex_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, StreamEvent, StreamEventType, TextContent
from zeta.providers.anthropic import AnthropicBackend, OAuthTokens
from zeta.providers.codex import CodexBackend
from zeta.providers.ollama import OllamaBackend
from zeta.runtime.loop import AgentLoop, _completion
from zeta.runtime.loop._completion import InferenceObservation
from zeta.skills import SkillCatalog

_ANTHROPIC_EVENTS = [
    {"type": "message_start", "message": {"id": "msg-1", "model": "claude-test", "role": "assistant", "usage": {"input_tokens": 12}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
    {"type": "message_stop"},
]
_CODEX_EVENTS = [
    {"type": "response.created", "response": {"id": "response-test"}},
    {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": "m-1", "role": "assistant"}},
    {"type": "response.content_part.added", "output_index": 0, "content_index": 0, "part": {"type": "output_text"}},
    {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hello"},
    {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "hello"},
    {"type": "response.content_part.done", "output_index": 0, "content_index": 0},
    {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {"type": "message", "id": "m-1", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]},
    },
    {"type": "response.completed", "response": {"id": "response-test", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2}}},
]
_OLLAMA_ROWS = [
    {"message": {"role": "assistant", "content": "hello"}},
    {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 5, "eval_count": 2},
]


def _sse(events: list[dict[str, object]]) -> str:
    return "".join(f"event: {value['type']}\ndata: {json.dumps(value)}\n\n" for value in events)


def _codex_token() -> str:
    def encode(value: object) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")

    claims = {"exp": 4_000_000_000, "https://api.openai.com/auth": {"chatgpt_account_id": "account-test"}}
    return ".".join((encode({"alg": "none"}), encode(claims), encode({"signature": "fixture"})))


def _anthropic(client: httpx.AsyncClient, home: Path) -> AnthropicBackend:
    store = anthropic_credentials(home / "anthropic.json")
    store.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    return AnthropicBackend(client=client, token_store=store, base_url="https://test.invalid/v1/messages")


def _codex(client: httpx.AsyncClient, home: Path) -> CodexBackend:
    store = codex_credentials(home / "codex.json")
    store.save(OAuthTokens(_codex_token(), "refresh-fixture", 4_000_000_000))
    return CodexBackend(client=client, token_store=store)


def _ollama(client: httpx.AsyncClient, home: Path) -> OllamaBackend:
    del home
    return OllamaBackend(client=client)


_PROVIDERS: dict[str, tuple[Callable[[httpx.AsyncClient, Path], object], httpx.Response]] = {
    "anthropic": (_anthropic, httpx.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(_ANTHROPIC_EVENTS))),
    "codex": (_codex, httpx.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(_CODEX_EVENTS))),
    "ollama": (_ollama, httpx.Response(200, content="\n".join(json.dumps(row) for row in _OLLAMA_ROWS).encode())),
}


async def _two_turns(provider: str, home: Path) -> tuple[list[bytes], list[dict[str, object]]]:
    """Run two turns; return each request body and each stored assistant row."""
    build, response = _PROVIDERS[provider]
    bodies: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        return httpx.Response(response.status_code, headers=response.headers, content=response.content, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = ConversationStore(home / "sessions")
    loop = AgentLoop(build(client, home), store, skill_catalog=SkillCatalog.empty())
    try:
        for prompt in ("first", "second"):
            async for _ in loop.run_turn(prompt, origin=MessageOrigin.USER):
                pass
        rows = [
            entry.data["message"]
            for entry in branch_entries(store)
            if entry.type == "message" and entry.data["message"]["role"] == "assistant"
        ]
    finally:
        await loop.close()
        store.close()
        await client.aclose()
    return bodies, rows


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(_PROVIDERS))
async def test_assistant_row_stores_request_timing(provider: str, tmp_path: Path) -> None:
    before = time.time()
    _, rows = await _two_turns(provider, tmp_path)
    after = time.time()

    assert len(rows) == 2
    for row in rows:
        assert "request_timing" in row["metadata"], row["metadata"]
        timing = row["metadata"]["request_timing"]
        assert set(timing) == {"started_at", "ttft_ms", "duration_ms"}
        started = datetime.fromisoformat(timing["started_at"]).timestamp()
        assert before - 0.001 <= started <= after
        assert 0 <= timing["ttft_ms"] <= timing["duration_ms"] <= (after - before) * 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(_PROVIDERS))
async def test_request_timing_never_reaches_the_request(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timed_bodies, timed_rows = await _two_turns(provider, tmp_path / "timed")
    monkeypatch.setattr(InferenceObservation, "request_timing", lambda self: None)
    plain_bodies, plain_rows = await _two_turns(provider, tmp_path / "plain")

    assert "request_timing" in timed_rows[0]["metadata"]
    assert "request_timing" not in plain_rows[0]["metadata"]
    # the second request replays the first assistant row; its bytes must not change
    assert b"hello" not in timed_bodies[0] and b"hello" in timed_bodies[1]
    assert timed_bodies == plain_bodies


def test_a_failed_retry_after_a_salvaged_end_times_the_whole_call(monkeypatch: pytest.MonkeyPatch) -> None:
    class Span:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_: object) -> None:
            return None

        def retry(self, **_: object) -> None:
            return None

    now = [0]
    monkeypatch.setattr(_completion, "time", SimpleNamespace(monotonic_ns=lambda: now[0]))
    inference = InferenceObservation()
    inference.start(Span())
    now[0] = 100_000_000
    inference.observe(StreamEvent(StreamEventType.MESSAGE_END, data={"truncated": True}))
    now[0] = 200_000_000
    inference.observe(StreamEvent(StreamEventType.RETRY, data={"reason": "stream_error", "attempt": 1}))
    now[0] = 900_000_000  # the retry fails without a MESSAGE_END; the row is written now

    timing = inference.request_timing()
    assert timing is not None and timing["duration_ms"] == 900


@pytest.mark.asyncio
async def test_a_setup_failure_row_carries_no_timing_from_the_previous_turn(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(FakeBackend([ScriptedTurn([TextContent("first")])]), store, skill_catalog=SkillCatalog.empty())
    try:
        async for _ in loop.run_turn("first", origin=MessageOrigin.USER):
            pass

        async def failing_setup() -> None:
            raise RuntimeError("mcp setup failed")

        loop.ensure_mcp_servers_for_dispatch = failing_setup
        async for _ in loop.run_turn("second", origin=MessageOrigin.USER):
            pass
        rows = [
            entry.data["message"]
            for entry in branch_entries(store)
            if entry.type == "message" and entry.data["message"]["role"] == "assistant"
        ]
    finally:
        await loop.close()
        store.close()
    assert "request_timing" in rows[0]["metadata"]
    assert len(rows) == 2 and "request_timing" not in rows[1]["metadata"], rows[1]["metadata"]
    assert "stop_reason" not in rows[1]["metadata"]
