"""Anthropic request bodies go gzip-compressed to the official endpoint (ZETA-625)."""

from __future__ import annotations

import gzip

import httpx
import pytest

import zeta.providers.anthropic as anthropic_module
from tests.support.completion import completion_control
from tests.support.provider_peers import (
    FakeOAuthAnthropicCredential,
    anthropic_sse_response,
)
from zeta.protocol.types import Message, MessageRole, StreamEventType, TextContent
from zeta.providers.anthropic import API_URL, AnthropicBackend

LARGE = [Message(MessageRole.USER, [TextContent(" ".join(f"word{i} value {i * 7}" for i in range(4000)))])]
SMALL = [Message(MessageRole.USER, [TextContent("hi")])]
ENCODING_REJECTED = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": 'Unsupported Content-Encoding "gzip": send the request body uncompressed.',
    },
}


@pytest.fixture(autouse=True)
def fresh_latch(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Reset the process latch and record the bytes every observation hook sees."""
    # test-contract: seam the gzip latch is process state; reset it so no test leaks it into another
    monkeypatch.setattr(anthropic_module, "_request_gzip_rejected", False, raising=False)
    observed: list[bytes] = []

    def observe(body: bytes, **_: object) -> None:
        observed.append(body)

    monkeypatch.setattr(anthropic_module, "observe_final_body", observe)

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)
    return observed


async def _run(handler, messages, *, base_url: str = API_URL) -> list:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = AnthropicBackend(
            client=client, token_store=FakeOAuthAnthropicCredential(), base_url=base_url,
            diagnostics_path=None,
        )
        return [event async for event in backend.complete(messages, [], control=completion_control())]


def _identity(request: httpx.Request) -> bytes:
    if request.headers.get("content-encoding") == "gzip":
        return gzip.decompress(request.content)
    return request.content


@pytest.mark.asyncio
async def test_large_body_to_official_endpoint_is_gzip_of_the_observed_identity_bytes(
    fresh_latch: list[bytes],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return anthropic_sse_response()

    await _run(handler, LARGE)

    [request] = requests
    assert request.headers.get("content-encoding") == "gzip"
    [observed] = fresh_latch
    assert len(observed) > anthropic_module.REQUEST_GZIP_MIN_BYTES
    assert gzip.decompress(request.content) == observed
    assert len(request.content) < len(observed) // 2
    assert int(request.headers["content-length"]) == len(request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "base_url"),
    [(SMALL, API_URL), (LARGE, "https://proxy.example/v1/messages")],
    ids=["small-body", "custom-base-url"],
)
async def test_small_body_and_custom_endpoint_stay_identity(
    fresh_latch: list[bytes], messages: list[Message], base_url: str
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return anthropic_sse_response()

    await _run(handler, messages, base_url=base_url)

    [request] = requests
    assert "content-encoding" not in request.headers
    assert request.content == fresh_latch[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 415])
async def test_encoding_rejection_resends_identity_once_and_latches(
    fresh_latch: list[bytes], status: int
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.headers.get("content-encoding") == "gzip":
            return httpx.Response(status, json=ENCODING_REJECTED)
        return anthropic_sse_response()

    first = await _run(handler, LARGE)
    second = await _run(handler, LARGE)

    assert [r.headers.get("content-encoding") for r in requests] == ["gzip", None, None]
    assert {_identity(r) for r in requests} == {fresh_latch[0]}
    assert len(fresh_latch) == 2
    for events in (first, second):
        assert not any(event.type is StreamEventType.RETRY for event in events)
        assert any(event.type is StreamEventType.MESSAGE_END for event in events)


@pytest.mark.asyncio
async def test_other_400_is_not_resent_and_keeps_gzip() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "bad tool"}})

    for _ in range(2):
        with pytest.raises(anthropic_module.AnthropicHTTPError, match="bad tool"):
            await _run(handler, LARGE)

    assert [r.headers.get("content-encoding") for r in requests] == ["gzip", "gzip"]


@pytest.mark.asyncio
async def test_dropped_upload_retry_resends_a_complete_gzip_body(fresh_latch: list[bytes]) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raise httpx.WriteError("connection reset during upload", request=request)
        return anthropic_sse_response()

    events = await _run(handler, LARGE)

    assert [r.headers.get("content-encoding") for r in requests] == ["gzip", "gzip"]
    assert [gzip.decompress(r.content) for r in requests] == fresh_latch
    assert fresh_latch[0] == fresh_latch[1]
    assert [event.type for event in events].count(StreamEventType.RETRY) == 1
    assert any(event.type is StreamEventType.MESSAGE_END for event in events)
