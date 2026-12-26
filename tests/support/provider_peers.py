"""Synthetic HTTP peers shared by the final-body adapter tests and capture gate."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx

from zeta.codex import JWT_AUTH_CLAIM


def codex_jwt(account_id: str) -> str:
    claims = base64.urlsafe_b64encode(
        json.dumps({JWT_AUTH_CLAIM: {"chatgpt_account_id": account_id}}).encode()
    )
    return f"fake.{claims.decode().rstrip('=')}.fake"


class FakeOAuthAnthropicCredential:
    def __init__(self, token: str = "sk-ant-oat01-secret-token-value") -> None:
        self._token = token

    async def access_token(self, client: httpx.AsyncClient) -> str:
        del client
        return self._token

    async def refresh_token(self, client: httpx.AsyncClient) -> str:
        del client
        return self._token

    def auth_headers(self, token: str) -> dict[str, str]:
        return {"authorization": f"Bearer {token}"}

    def beta_header(self) -> str:
        return "oauth-2025-04-20,claude-code-20250219"


class FakeCodexCredential:
    def __init__(self, tmp_path: Path, token: str = "codex-oauth-secret-token") -> None:
        self.path = tmp_path / "codex-auth.json"
        self._token = token

    async def access_token(self, client: httpx.AsyncClient) -> str:
        del client
        return self._token

    async def refresh_token(self, client: httpx.AsyncClient) -> str:
        del client
        return self._token

    def auth_headers(self, token: str) -> dict[str, str]:
        return {"authorization": f"Bearer {token}", "chatgpt-account-id": "acct-secret-123"}


def anthropic_sse_response(text: str = "ok") -> httpx.Response:
    events = [
        {"type": "message_start", "message": {"id": "msg_1", "model": "claude-sonnet-4-6", "usage": {"input_tokens": 5, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]
    payload = "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events).encode()
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)


def codex_sse_response(text: str = "ok") -> httpx.Response:
    events = [
        {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": []}},
        {"type": "response.content_part.added", "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": ""}},
        {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": text},
        {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": text},
        {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": text}]}},
        {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}},
    ]
    payload = "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events).encode()
    return httpx.Response(200, headers={"content-type": "text/event-stream", "content-length": str(len(payload))}, content=payload)


def ollama_ndjson_response(text: str = "ok") -> httpx.Response:
    lines = [
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": text}, "done": False},
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 4, "eval_count": 2},
    ]
    payload = "".join(json.dumps(row) + "\n" for row in lines).encode()
    return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=payload)


class FakeStreamWriter:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self._closing = False

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None

    def is_closing(self) -> bool:
        return self._closing
