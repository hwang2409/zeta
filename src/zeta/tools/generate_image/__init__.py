"""Generate an image through a Codex (ChatGPT) subscription account."""

from __future__ import annotations

import asyncio
import base64
import os
import uuid
from pathlib import Path
from typing import Any

from ...accounts import AccountError
from ...accounts.home import AccountHome
from ...accounts.store import AccountStore
from ...codex import CodexAuthError
from ...core.abort import AbortSignal
from ...core.session import account_home
from ...core.session_files import child_directory
from ...media.image_normalization import prepare_image
from ...protocol.types import StructuredToolResult
from ...telemetry.final_body import current_tool_recorder, logical_call_scope
from ..registry import ToolRegistry, _error_result, text_block
from . import codex
from .codex import ImageGenerationError

IMAGES_DIRECTORY = "images"
SIZES = ("auto", "1024x1024", "1536x1024", "1024x1536")
QUALITIES = ("auto", "low", "medium", "high")
_LOGIN_HINT = "no usable Codex account; run `zeta login --provider codex`"


async def _generate_image(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
) -> StructuredToolResult:
    session_dir = registry.session_dir
    if session_dir is None:
        return _error_result("generate_image needs a session directory", kind="unavailable")
    try:
        context = registry.account_context
        account_kwargs = (
            await asyncio.to_thread(context.backend_kwargs, "codex")
            if context is not None
            else {}
        )
        runtime = account_kwargs.get("account_runtime")
        if not isinstance(runtime, AccountHome):
            home = account_kwargs.get("home")
            runtime = AccountHome(AccountStore(account_home(home if isinstance(home, Path) else None)))
        store = await asyncio.to_thread(runtime.credentials, "codex", account_kwargs.get("account"))
        with logical_call_scope(
            recorder=current_tool_recorder(), logical_owner_class="model_tool"
        ):
            image = await codex.generate(
                arguments["prompt"],
                abort_signal,
                store,
                registry.web_clients,
                size=arguments.get("size"),
                quality=arguments.get("quality"),
            )
    except ImageGenerationError as exc:
        return _error_result(str(exc), kind=exc.kind)
    except (AccountError, CodexAuthError) as exc:
        return _error_result(f"{_LOGIN_HINT} ({exc})", kind="unavailable")
    path, descriptor = await asyncio.to_thread(
        _save, registry.session_store.directory_fd, session_dir, image.data
    )
    normalized = await prepare_image(
        descriptor, file_size=len(image.data), policy=registry.image_policy
    )
    prepared = normalized.image
    if normalized.error is not None or prepared is None or prepared.data is None:
        reason = normalized.error or "the image could not be prepared for the model"
        return _error_result(f"generated image saved to {path}, but {reason}", kind="unavailable")
    size = image.size or f"{prepared.original_width}x{prepared.original_height}"
    summary = f"generated {size} {prepared.original_format} saved to {path}"
    if image.revised_prompt:
        summary += f"\nrevised prompt: {image.revised_prompt}"
    return {
        "content": [
            text_block(summary),
            {
                "type": "image",
                "data": base64.b64encode(prepared.data).decode("ascii"),
                "mimeType": prepared.media_type,
                "path": str(path),
                "size": len(prepared.data),
            },
        ],
        "isError": False,
        "structuredContent": {
            "path": str(path),
            "size": size,
            "format": prepared.original_format,
            "bytes": len(image.data),
            "revised_prompt": image.revised_prompt,
        },
    }


def _save(directory_fd: int, session_dir: Path, data: bytes) -> tuple[Path, int]:
    """Write the full image privately under the session; return its path and an open fd."""

    name = f"{uuid.uuid4().hex}.png"
    with child_directory(directory_fd, IMAGES_DIRECTORY, create=True) as images_fd:
        descriptor = os.open(
            name,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=images_fd,
        )
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view):]
    except BaseException:
        os.close(descriptor)
        raise
    return session_dir / IMAGES_DIRECTORY / name, descriptor


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "generate_image",
        _generate_image,
        binding="shared",
        description=(
            "Generate one PNG image from a text prompt with the Codex (ChatGPT) "
            "subscription account. Saves the image in the session and returns it."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1},
                "size": {"type": "string", "enum": list(SIZES)},
                "quality": {"type": "string", "enum": list(QUALITIES)},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    )
