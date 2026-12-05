"""Exercise the fixed Responses grammar through its byte-preserving seam."""

import hashlib
import json
from pathlib import Path

import pytest

from zeta.subscription_proxy.responses import (
    InvalidResponses,
    rewrite_request,
    validated_sse,
)

_FIXTURES = Path(__file__).parent / "fixtures/subscription_proxy"
_ROUTE = "codex:fixture/gpt-5.6-luna"


@pytest.mark.parametrize(("name", "digest"), [
    ("ordinary", "1e44ccb8c2020769ee2a8ad011f90608c475830ba82859781d73c18a9572f6f8"),
    ("followup", "c9685f6d5556babd7c88a8a2def0948464ea6f2332284e21f6f26d61435afdf3"),
])
def test_only_top_level_model_token_changes(name, digest):
    data = (_FIXTURES / f"codex-{name}-fixture.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    span = json.dumps(_ROUTE).encode()
    decorated = data.replace(span, b'"codex:fixture\\/gpt-5.6-luna"', 1)
    expected = data.replace(span, b'"gpt-5.6-luna"', 1)
    assert rewrite_request(decorated, _ROUTE) == expected
    with pytest.raises(InvalidResponses):
        rewrite_request(decorated, "codex:other/gpt-5.6-luna")
    with pytest.raises(InvalidResponses):
        rewrite_request(b'{"m\\u006fdel":"x",' + data[1:], _ROUTE)


@pytest.mark.parametrize(("leaf", "value", "ok"), [
    ("image_url", "data:image/png;base64,YQ==", True),
    ("image_url", "data:image/jpeg;base64,YQ==", True),
    ("image_url", "data:image/gif;base64,YQ==", True),
    ("image_url", "data:image/webp;base64,YQ==", True),
    ("image_url", "data:image/png;base64,YR==", False),
    ("image_url", "data:audio/wav;base64,YQ==", False),
    ("image_url", "https://example.test:443/the%20image.png", True),
    ("image_url", "https://127.0.0.1/private", False),
    ("image_url", "https://example.test/a?q=b", False),
    ("image_url", "https://example.test/a\0", False),
    ("file_id", " https://example.test:90/file?# é\0", True),
    ("file_id", "é" * 128, True),
    ("file_id", "é" * 129, False),
    ("file_id", "", False),
])
def test_image_url_and_opaque_file_id_are_distinct(leaf, value, ok):
    request = json.loads((_FIXTURES / "codex-ordinary-fixture.json").read_bytes())
    request["input"] = [{"type": "message", "role": "user", "content": [{"type": "input_image", leaf: value}]}]
    body = json.dumps(request).encode()
    if ok:
        assert rewrite_request(body, _ROUTE) == body.replace(json.dumps(_ROUTE).encode(), b'"gpt-5.6-luna"', 1)
    else:
        with pytest.raises(InvalidResponses):
            rewrite_request(body, _ROUTE)


_CREATED = b'event: response.created\r\ndata: {"type":"response.created"}\r\n\r\n'
_DELTA = b'data: {"type":"response.output_text.delta",\ndata: "delta":"a"}\n\n'
_COMPLETE = b'data: {"type":"response.completed"}\n\n'
_DONE = b'data: [DONE]\n\n'


async def _stream(data):
    for byte in data:
        yield bytes([byte])


@pytest.mark.asyncio
async def test_sse_preserves_events_across_single_byte_reads():
    comment = b": keepalive\n\n"
    frames = [comment, _CREATED, _DELTA, _COMPLETE, _DONE]
    assert [frame async for frame in validated_sse(_stream(b"".join(frames)))] == frames


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", [
    _DELTA + _CREATED + _COMPLETE + _DONE,
    _CREATED + _CREATED + _COMPLETE + _DONE,
    _CREATED + _COMPLETE + _DELTA + _DONE,
    _CREATED + _COMPLETE,
    _CREATED + b'data: {"type":"response.failed"}\n\n' + _DONE,
    _CREATED + _COMPLETE + _DONE + b"\n",
    _CREATED + b"id: 3\n" + _COMPLETE + _DONE,
    _CREATED + b"event: wrong\n" + _COMPLETE + _DONE,
])
async def test_invalid_sse_cannot_finish(wire):
    with pytest.raises(InvalidResponses):
        async for _ in validated_sse(_stream(wire)):
            pass
