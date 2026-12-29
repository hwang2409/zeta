"""Side call that asks Codex hosted image generation for one image."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from ...accounts import AccountCredentials
from ...accounts.exhaustion import classify_subscription_limit
from ...accounts.store import credential_wait_timeout_seconds, refresh_client_borrow
from ...accounts.usage import record_usage_snapshot
from ...codex import CODEX_API_URL, DEFAULT_CODEX_MODEL, CodexHTTPError
from ...core.abort import AbortSignal
from ...media.images import detect_image_media_type
from ...telemetry.facts import Kind, OperationOutcome, ProviderTerminal, Result
from ...telemetry.final_body import observe_final_body
from ...telemetry.operation import OperationHandle
from .._web_clients import SessionWebClients

CODEX_IMAGE_MODEL = DEFAULT_CODEX_MODEL
CODEX_IMAGE_TIMEOUT = 120.0
CODEX_IMAGE_DEADLINE = 180.0
# A 1536x1024 high-quality PNG is a few MiB; the cap only stops a runaway stream.
CODEX_IMAGE_MAX_BASE64 = 32 * 1024 * 1024
_MAX_SSE_LINE = CODEX_IMAGE_MAX_BASE64 + 1024 * 1024
_MAX_ERROR_BODY = 64 * 1024
_REFUSAL_MARKERS = ("moderation", "content_policy", "safety", "policy_violation")

ErrorKind = Literal["account_limit", "refused", "unavailable"]


class ImageGenerationError(RuntimeError):
    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes
    size: str | None
    revised_prompt: str | None


async def generate(
    prompt: str,
    abort_signal: AbortSignal,
    store: AccountCredentials,
    web_clients: SessionWebClients,
    *,
    size: str | None = None,
    quality: str | None = None,
) -> GeneratedImage:
    timeout = httpx.Timeout(CODEX_IMAGE_TIMEOUT)
    attempt: OperationHandle | None = None
    attempt_result, terminal = Result.FAILED, ProviderTerminal.FAILED

    def bind_attempt(operation: OperationHandle) -> None:
        nonlocal attempt
        attempt = operation

    tool: dict[str, Any] = {"type": "image_generation", "output_format": "png"}
    if size is not None:
        tool["size"] = size
    if quality is not None:
        tool["quality"] = quality
    try:
        async with asyncio.timeout(CODEX_IMAGE_DEADLINE):
            # The account home owns any OAuth refresh on its own client borrow.
            async with web_clients.codex(timeout) as client:
                with refresh_client_borrow(client, web_clients.codex(timeout)):
                    token = await store.access_token(
                        client, lock_timeout=credential_wait_timeout_seconds()
                    )
            headers = {**store.auth_headers(token), "content-type": "application/json"}
            payload = {
                "model": CODEX_IMAGE_MODEL,
                "store": False,
                "stream": True,
                "instructions": (
                    "You are an image generator. Call the image_generation tool exactly "
                    "once with the user's request."
                ),
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}],
                    }
                ],
                "tools": [tool],
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            }
            body = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            # The body-only side-call class hosted search uses; no new receiver fact value.
            observe_final_body(
                body,
                endpoint_class="websearch",
                serializer_version="codex-image-v1",
                adapter="codex-image", provider="codex", model=CODEX_IMAGE_MODEL,
                on_body_only_attempt=bind_attempt,
                logical_owner_class="model_tool",
            )
            async with web_clients.codex(timeout) as client, client.stream(
                "POST", CODEX_API_URL, headers=headers, content=body
            ) as response:
                if response.status_code >= 400:
                    terminal = ProviderTerminal.UPSTREAM_STATUS
                    raise await _http_failure(response, store)
                image = await _read_image(response, abort_signal)
            attempt_result, terminal = Result.SUCCESS, ProviderTerminal.SUCCESS
            return image
    except asyncio.CancelledError:
        attempt_result, terminal = Result.CANCELLED, ProviderTerminal.CANCELLED
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        terminal = ProviderTerminal.TIMEOUT
        raise ImageGenerationError("unavailable", "Codex image generation timed out") from exc
    except httpx.HTTPError as exc:
        terminal = ProviderTerminal.TRANSPORT_ERROR
        raise ImageGenerationError(
            "unavailable", "Codex image generation request failed"
        ) from exc
    finally:
        if attempt is not None:
            attempt.finish(OperationOutcome(Kind.ATTEMPT, attempt_result, terminal_code=terminal))


async def _http_failure(
    response: httpx.Response, store: AccountCredentials
) -> ImageGenerationError:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk[: _MAX_ERROR_BODY - len(body)])
        if len(body) >= _MAX_ERROR_BODY:
            break
    status = response.status_code
    if status == 429:
        failure = CodexHTTPError("usage limit", status_code=status, response_body=bytes(body))
        reset = await asyncio.to_thread(_record_limit, store, failure)
        when = f"; resets {reset:%Y-%m-%d %H:%M} UTC" if reset is not None else ""
        return ImageGenerationError(
            "account_limit", f"Codex account {store.account} reached its usage limit{when}"
        )
    if _is_refusal(_error_code(bytes(body))):
        return ImageGenerationError("refused", "Codex refused the image request (content policy)")
    if status in {401, 403}:
        return ImageGenerationError(
            "unavailable",
            f"Codex rejected account {store.account} (HTTP {status}); "
            "run `zeta login --provider codex`",
        )
    return ImageGenerationError("unavailable", f"Codex image generation failed with HTTP {status}")


def _record_limit(store: AccountCredentials, failure: CodexHTTPError) -> datetime | None:
    """Record a verified usage limit as the model-turn path does, so account selection holds it."""

    limit = classify_subscription_limit("codex", store.account, failure)
    if limit is None:
        return None
    now = datetime.now(UTC)
    state = limit.usage_state(now)
    assert state.snapshot is not None
    record_usage_snapshot(store.store, store.account, state.snapshot, now)
    return limit.resets_at


def _error_code(body: bytes) -> str:
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ""
    error = payload.get("error") if isinstance(payload, dict) else None
    return _code(error)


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
