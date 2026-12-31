"""Stored images are base64-decoded in full once, at load; requests read headers only."""

import asyncio
import base64
import io
import json
import random
import struct

import httpx
import pytest
from PIL import Image

from tests.support.credentials import anthropic_credentials
from zeta.core.store import ConversationStore
from zeta.media import images as media_images
from zeta.media.images import (
    IMAGE_DEGRADATION_WARNING,
    decoded_image_bytes,
    image_dimensions,
    image_signature_matches,
)
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    ImageContent,
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers.anthropic import AnthropicBackend, OAuthTokens
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

_EVENTS = [
    {"type": "message_start", "message": {"id": "msg-1", "model": "claude-test", "role": "assistant", "usage": {"input_tokens": 12}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
]
_SSE = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in _EVENTS).encode()


def _encoded(image: Image.Image, format_name: str, **options) -> bytes:
    out = io.BytesIO()
    image.save(out, format_name, **options)
    return out.getvalue()


def _noise(size: tuple[int, int], seed: int) -> Image.Image:
    rng = random.Random(seed)
    return Image.frombytes("RGB", size, bytes(rng.randrange(256) for _ in range(size[0] * size[1] * 3)))


def _with_app_segment(jpeg: bytes, marker: int, payload: bytes) -> bytes:
    """Insert one APPn segment right after SOI, ahead of SOF."""
    segment = bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload
    return jpeg[:2] + segment + jpeg[2:]


def _fixtures() -> dict[str, tuple[str, bytes]]:
    picture = _noise((120, 80), 1)
    baseline = _encoded(picture, "JPEG", quality=80)
    return {
        "png": ("image/png", _encoded(picture, "PNG")),
        "jpeg-baseline": ("image/jpeg", baseline),
        "jpeg-progressive": ("image/jpeg", _encoded(picture, "JPEG", progressive=True)),
        # 60 KiB of EXIF and 3 x 60 KiB more APP2 before SOF: the prefix must grow.
        "jpeg-exif-before-sof": (
            "image/jpeg",
            _with_app_segment(
                _with_app_segment(
                    _with_app_segment(
                        _with_app_segment(baseline, 0xE2, bytes(60_000)), 0xE2, bytes(60_000)
                    ),
                    0xE2,
                    bytes(60_000),
                ),
                0xE1,
                b"Exif\x00\x00" + bytes(60_000),
            ),
        ),
        "gif": ("image/gif", _encoded(picture.convert("P"), "GIF")),
        "webp": ("image/webp", _encoded(picture, "WEBP")),
        "png-huge-dims": ("image/png", _encoded(Image.new("L", (9000, 2)), "PNG")),
    }


def _old_check(block: dict) -> tuple[bool, bool, tuple[int, int] | None]:
    """The provider payload facts as main computed them: one full decode."""
    data = decoded_image_bytes(block)
    return (
        data is not None,
        data is not None and image_signature_matches(block["mimeType"], data),
        image_dimensions(block, data),
    )


def _new_check(block: dict) -> tuple[bool, bool, tuple[int, int] | None]:
    check = media_images.check_image_block(block)
    return check.decodable, check.signature, check.dimensions


@pytest.mark.parametrize("name", sorted(_fixtures()))
def test_header_check_matches_full_decode_for_each_format(name: str) -> None:
    mime_type, raw = _fixtures()[name]
    block = {"type": "image", "data": base64.b64encode(raw).decode(), "mimeType": mime_type}
    assert _new_check(block) == _old_check(block)
    assert _old_check(block)[1], name


def test_header_check_matches_full_decode_on_damaged_inputs() -> None:
    rng = random.Random(625)
    samples = list(_fixtures().values())
    for _ in range(1_500):
        mime_type, raw = rng.choice(samples)
        damaged = bytearray(raw)
        for _ in range(rng.randrange(1, 4)):
            where = rng.choice((rng.randrange(min(len(damaged), 64)), rng.randrange(len(damaged))))
            damaged[where] = rng.randrange(256)
        cut = rng.choice((len(damaged), rng.randrange(1, len(damaged) + 1), rng.randrange(1, 40)))
        data = base64.b64encode(bytes(damaged[:cut])).decode()
        if rng.random() < 0.2:
            # Broken base64 inside the header prefix, or a broken length.
            data = rng.choice((data[:-1], data[:8] + "!" + data[9:]))
        block = {"type": "image", "data": data, "mimeType": rng.choice((mime_type, "image/png", "image/jpeg"))}
        if rng.random() < 0.3:
            block |= {"width": rng.randrange(1, 9000), "height": rng.randrange(1, 9000)}
        assert _new_check(block) == _old_check(block), (block["mimeType"], cut, data[:40])


def _payload_inputs() -> list[tuple[str, str]]:
    inputs = [(mime, base64.b64encode(raw).decode()) for mime, raw in _fixtures().values()]
    mime_type, raw = _fixtures()["jpeg-exif-before-sof"]
    # A JPEG cut inside its APP segments: no SOF anywhere, so no header dimensions.
    inputs.append((mime_type, base64.b64encode(raw[:100_000]).decode()))
    inputs.append(("image/png", base64.b64encode(b"not an image at all" * 10).decode()))
    return inputs


def _payloads(images: list[tuple[str, str]]) -> list[str]:
    from zeta.models.catalog import OpenAIModelMetadata
    from zeta.providers.anthropic import build_messages_payload
    from zeta.providers.codex import build_responses_payload
    from zeta.providers.openai_errors import OpenAICompatError
    from zeta.providers.openai_payload import chat_payload

    messages = [Message(MessageRole.USER, [TextContent("look")])]
    for index, (mime_type, data) in enumerate(images):
        call = ToolCall(id=f"toolu_{index}", name="read", arguments={"path": f"/tmp/{index}"})
        messages.append(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        block = {"type": "image", "data": data, "mimeType": mime_type, "path": f"/tmp/{index}"}
        messages.append(
            Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call.id, "", content_blocks=[block]))
        )
    out = [
        json.dumps(build_messages_payload(messages, [], model="claude-test", max_tokens=32_000), sort_keys=True),
        json.dumps(build_responses_payload(messages, [], model="gpt-test"), sort_keys=True),
    ]
    for mime_type, data in images:
        user = Message(MessageRole.USER, [TextContent("see"), ImageContent(data, mime_type)])
        try:
            payload = chat_payload(
                [user], [], model="m", capabilities=OpenAIModelMetadata(input_modalities=("text", "image")), scope="s"
            )
        except OpenAICompatError as exc:
            payload = {"error": str(exc)}
        out.append(json.dumps(payload, sort_keys=True))
    return out


def test_provider_payload_bytes_match_full_decode(monkeypatch) -> None:
    from zeta.providers import anthropic_payload, codex_payload, openai_payload

    images = _payload_inputs()
    new = _payloads(images)

    def old(block):
        decodable, signature, dimensions = _old_check(block)
        return media_images.ImageCheck(decodable, signature, dimensions)

    for module in (anthropic_payload, codex_payload, openai_payload):
        monkeypatch.setattr(module, "check_image_block", old)
    assert new == _payloads(images)
    assert any("dimensions are 9000x2" in text for text in new)


def _append_images(store: ConversationStore, images: list[tuple[str, str]]) -> None:
    store.append_message(
        Message(MessageRole.USER, [TextContent("look")], metadata={MESSAGE_ORIGIN_METADATA: "user"})
    )
    for index, (mime_type, data) in enumerate(images):
        call = ToolCall(id=f"toolu_{index}", name="read", arguments={"path": f"/tmp/{index}"})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        block = {"type": "image", "data": data, "mimeType": mime_type, "path": f"/tmp/{index}"}
        store.append_message(
            Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call.id, "", content_blocks=[block]))
        )


async def _run_turns(
    tmp_path, images: list[tuple[str, str]], turns: int, monkeypatch
) -> tuple[list[int], list[bytes]]:
    """Run turns over a session holding ``images``; count full image decodes per turn."""
    real = base64.b64decode
    decodes = [0]

    def counting(value, *args, **kwargs):
        if isinstance(value, str) and len(value) > 4_000:
            decodes[0] += 1
        return real(value, *args, **kwargs)

    bodies: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_SSE, request=request)

    tokens = anthropic_credentials(tmp_path / "anthropic.json")
    tokens.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = await asyncio.to_thread(ConversationStore, tmp_path / "session")
    loop = None
    per_turn: list[int] = []
    try:
        await asyncio.to_thread(_append_images, store, images)
        backend = AnthropicBackend(client=client, token_store=tokens, base_url="https://test.invalid/v1/messages")
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        monkeypatch.setattr(base64, "b64decode", counting)
        for turn in range(turns):
            decodes[0] = 0
            async for _event in loop.run_turn(f"turn {turn}", origin=MessageOrigin.USER):
                pass
            per_turn.append(decodes[0])
    finally:
        monkeypatch.undo()
        if loop is not None:
            await loop.close()
        store.close()
        await client.aclose()
    return per_turn, bodies


async def test_turns_decode_each_stored_image_once(tmp_path, monkeypatch) -> None:
    images = [
        ("image/png", base64.b64encode(_encoded(_noise((60, 40 + index), index), "PNG")).decode())
        for index in range(10)
    ]

    per_turn, bodies = await _run_turns(tmp_path, images, 2, monkeypatch)

    # main: 30 then 10 (load + context decode + payload, then the payload every turn).
    assert per_turn == [10, 0]
    assert len(bodies) == 2
    sent = json.loads(bodies[-1])
    sent_images = [
        block["source"]["data"]
        for message in sent["messages"]
        if isinstance(message["content"], list)
        for item in message["content"]
        for block in ([item] + (item.get("content") if isinstance(item.get("content"), list) else []))
        if block.get("type") == "image"
    ]
    assert sent_images == [data for _mime, data in images]


async def test_incomplete_stored_image_is_still_dropped(tmp_path, monkeypatch) -> None:
    good = base64.b64encode(_encoded(_noise((30, 20), 7), "PNG")).decode()
    # A valid PNG header with the end cut off: it loads as a degraded receipt.
    cut = base64.b64encode(_encoded(_noise((90, 60), 8), "PNG")[:6_000]).decode()

    _per_turn, bodies = await _run_turns(tmp_path, [("image/png", good), ("image/png", cut)], 1, monkeypatch)

    body = bodies[-1].decode()
    assert good in body
    assert cut not in body
    assert IMAGE_DEGRADATION_WARNING in body


def test_jpeg_prefix_grows_past_large_app_segments() -> None:
    _mime_type, raw = _fixtures()["jpeg-exif-before-sof"]
    data = base64.b64encode(raw).decode()
    assert media_images._jpeg_prefix_dimensions(data) == (120, 80)
