"""Side call that asks Codex hosted image generation for one image."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from ...accounts import AccountId
from ...accounts.home import AccountHome
from ...codex import DEFAULT_CODEX_MODEL
from ...core.abort import AbortSignal
from ...media.images import detect_image_media_type
from .. import _codex_side_call
from .._codex_side_call import CodexAccounts, CodexSideCallError
from .._web_clients import SessionWebClients

CODEX_IMAGE_MODEL = DEFAULT_CODEX_MODEL
CODEX_IMAGE_TIMEOUT = 120.0
CODEX_IMAGE_DEADLINE = 180.0
# A 1536x1024 high-quality PNG is a few MiB; the cap only stops a runaway stream.
CODEX_IMAGE_MAX_BASE64 = 32 * 1024 * 1024
_MAX_SSE_LINE = CODEX_IMAGE_MAX_BASE64 + 1024 * 1024
_REFUSAL_MARKERS = ("moderation", "content_policy", "safety", "policy_violation")

_MAX_SERVER_MESSAGE = 300
_GENERATE_INSTRUCTIONS = (
    "You are an image generator. Call the image_generation tool exactly "
    "once with the user's request."
)
_EDIT_INSTRUCTIONS = (
    "You are an image editor. Call the image_generation tool exactly once "
    "to edit the attached image as the user asks."
)

ErrorKind = Literal["account_limit", "invalid_arguments", "refused", "unavailable"]


class ImageGenerationError(RuntimeError):
    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes
    size: str | None
    revised_prompt: str | None


@dataclass(frozen=True)
class InputImage:
    """An image to edit, already normalized for the Codex wire."""

    media_type: str
    data: bytes


async def generate(
    prompt: str,
    abort_signal: AbortSignal,
    web_clients: SessionWebClients,
    *,
    account: AccountId | None = None,
    home: Path | None = None,
    account_runtime: AccountHome | None = None,
    size: str | None = None,
    quality: str | None = None,
    image: InputImage | None = None,
) -> GeneratedImage:
    tool: dict[str, Any] = {"type": "image_generation", "output_format": "png"}
    if size is not None:
        tool["size"] = size
    if quality is not None:
        tool["quality"] = quality
    content: list[dict[str, str]] = [{"type": "input_text", "text": prompt}]
    if image is not None:
        tool["action"] = "edit"
        encoded = base64.b64encode(image.data).decode("ascii")
        content.append(
            {"type": "input_image", "image_url": f"data:{image.media_type};base64,{encoded}"}
        )
    payload = {
        "model": CODEX_IMAGE_MODEL,
        "store": False,
        "stream": True,
        "instructions": _GENERATE_INSTRUCTIONS if image is None else _EDIT_INSTRUCTIONS,
        "input": [{"type": "message", "role": "user", "content": content}],
        "tools": [tool],
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }
    body = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")

    async def read(response: httpx.Response) -> GeneratedImage:
        return await _read_image(response, abort_signal)

    try:
        return await _codex_side_call.post(
            CodexAccounts.of(account=account, home=home, account_runtime=account_runtime),
            web_clients,
            body,
            read=read,
            timeout=CODEX_IMAGE_TIMEOUT,
            deadline=CODEX_IMAGE_DEADLINE,
            endpoint_class="image_generation",
            serializer_version="codex-image-v1",
            adapter="codex-image",
            model=CODEX_IMAGE_MODEL,
        )
    except CodexSideCallError as exc:
        raise _side_call_error(exc, editing=image is not None) from exc


def _side_call_error(exc: CodexSideCallError, *, editing: bool) -> ImageGenerationError:
    if exc.reason == "timeout":
        return ImageGenerationError("unavailable", "Codex image generation timed out")
    if exc.reason == "transport":
        return ImageGenerationError("unavailable", "Codex image generation request failed")
    if exc.reason == "limited":
        return ImageGenerationError("account_limit", str(exc))
    status = exc.status
    if status == 429:
        # a verified usage limit never reaches here (the side call records it and moves on)
        return ImageGenerationError(
            "unavailable", "Codex is rate limiting image requests (HTTP 429); try again shortly"
        )
    error = _error(exc.body)
    if _is_refusal(_code(error)):
        return ImageGenerationError("refused", "Codex refused the image request (content policy)")
    if (
        editing
        and status == 400
        and error.get("code") == "invalid_value"
        and error.get("param") == "input"
    ):
        message = str(error.get("message", ""))[:_MAX_SERVER_MESSAGE]
        return ImageGenerationError(
            "invalid_arguments", f"Codex could not read the input image: {message}"
        )
    if status in {401, 403}:
        return ImageGenerationError(
            "unavailable",
            f"Codex rejected account {exc.account} (HTTP {status}); "
            "run `zeta login --provider codex`",
        )
    return ImageGenerationError("unavailable", f"Codex image generation failed with HTTP {status}")


def _error(body: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    error = payload.get("error") if isinstance(payload, dict) else None
    return error if isinstance(error, dict) else {}


def _code(error: object) -> str:
    if not isinstance(error, dict):
        return ""
    return " ".join(str(error.get(key, "")) for key in ("code", "type"))


def _is_refusal(code: str) -> bool:
    lowered = code.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


async def _read_image(response: httpx.Response, abort_signal: AbortSignal) -> GeneratedImage:
    image: GeneratedImage | None = None
    async for event in _events(response, abort_signal):
        event_type = event.get("type")
        if event_type in {"error", "response.failed", "response.incomplete"}:
            raise _stream_failure(event)
        item = event.get("item")
        if (
            event_type == "response.output_item.done"
            and isinstance(item, dict)
            and item.get("type") == "image_generation_call"
        ):
            image = _image_item(item)
        if event_type in {"response.completed", "response.done"}:
            break
    if image is None:
        raise ImageGenerationError("unavailable", "Codex returned no image")
    return image


def _image_item(item: dict[str, Any]) -> GeneratedImage:
    if item.get("status") != "completed":
        raise ImageGenerationError("refused", "Codex did not complete the image (refused or failed)")
    result = item.get("result")
    if not isinstance(result, str) or not result:
        raise ImageGenerationError("unavailable", "Codex returned an empty image")
    if len(result) > CODEX_IMAGE_MAX_BASE64:
        raise ImageGenerationError("unavailable", "Codex returned an image over the size limit")
    try:
        data = base64.b64decode(result, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ImageGenerationError("unavailable", "Codex returned invalid image data") from exc
    if detect_image_media_type(data, complete=True) is None:
        raise ImageGenerationError("unavailable", "Codex returned data that is not a valid image")
    size = item.get("size")
    revised = item.get("revised_prompt")
    return GeneratedImage(
        data,
        size if isinstance(size, str) else None,
        revised if isinstance(revised, str) else None,
    )


def _stream_failure(event: dict[str, Any]) -> ImageGenerationError:
    response = event.get("response")
    error = response.get("error") if isinstance(response, dict) else event.get("error", event)
    if _is_refusal(_code(error)):
        return ImageGenerationError("refused", "Codex refused the image request (content policy)")
    return ImageGenerationError("unavailable", "Codex image generation stream failed")


async def _events(
    response: httpx.Response, abort_signal: AbortSignal
) -> AsyncIterator[dict[str, Any]]:
    """Yield SSE data events; refuse a line longer than the image cap allows."""

    pending = bytearray()
    async for chunk in response.aiter_bytes():
        if abort_signal.aborted:
            raise asyncio.CancelledError
        pending.extend(chunk)
        while (newline := pending.find(b"\n")) >= 0:
            line = bytes(pending[:newline]).rstrip(b"\r")
            del pending[: newline + 1]
            if (event := _event(line)) is not None:
                yield event
        if len(pending) > _MAX_SSE_LINE:
            raise ImageGenerationError("unavailable", "Codex returned an image over the size limit")
    if (event := _event(bytes(pending).rstrip(b"\r"))) is not None:
        yield event


def _event(line: bytes) -> dict[str, Any] | None:
    if not line.startswith(b"data:"):
        return None
    value = line[5:].strip()
    if not value or value == b"[DONE]":
        return None
    try:
        event = json.loads(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImageGenerationError("unavailable", "Codex returned invalid SSE data") from exc
    return event if isinstance(event, dict) else None
