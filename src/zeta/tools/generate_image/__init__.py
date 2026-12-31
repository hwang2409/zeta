"""Generate an image through a Codex (ChatGPT) subscription account."""

from __future__ import annotations

import asyncio
import base64
import os
import uuid
from pathlib import Path
from typing import Any

from ...accounts import AccountError
from ...codex import CodexAuthError
from ...core.abort import AbortSignal
from ...core.session_files import child_directory
from ...media.image_normalization import prepare_image
from ...media.image_policy import CODEX_IMAGE_POLICY
from ...media.images import detect_image_media_type
from ...protocol.types import StructuredToolResult
from ...telemetry.final_body import current_tool_recorder, logical_call_scope
from .._shared.sandbox import open_target
from ..registry import ToolExecutionContext, ToolRegistry, _error_result, text_block
from . import codex
from .codex import ImageGenerationError, InputImage

IMAGES_DIRECTORY = "images"
SIZES = ("auto", "1024x1024", "1536x1024", "1024x1536")
QUALITIES = ("auto", "low", "medium", "high")
_LOGIN_HINT = "no usable Codex account; run `zeta login --provider codex`"


async def _generate_image(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
    *,
    execution_context: ToolExecutionContext,
) -> StructuredToolResult:
    session_dir = registry.session_dir
    if session_dir is None:
        return _error_result("generate_image needs a session directory", kind="unavailable")
    source: Path | None = None
    input_image: InputImage | None = None
    if "image" in arguments:
        if arguments.get("size", "auto") != "auto":
            return _error_result(
                "size cannot be set when editing; the edit keeps the input image's aspect ratio",
                kind="invalid_arguments",
            )
        loaded = await _load_input(registry, arguments["image"], execution_context)
        if isinstance(loaded, str):
            return _error_result(loaded, kind="invalid_arguments")
        input_image, source = loaded
    try:
        context = registry.account_context
        account_kwargs = (
            await asyncio.to_thread(context.backend_kwargs, "codex")
            if context is not None
            else {}
        )
        with logical_call_scope(
            recorder=current_tool_recorder(), logical_owner_class="model_tool"
        ):
            image = await codex.generate(
                arguments["prompt"],
                abort_signal,
                registry.web_clients,
                size=arguments.get("size"),
                quality=arguments.get("quality"),
                image=input_image,
                **account_kwargs,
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
    if source is None:
        summary = f"generated {size} {prepared.original_format} saved to {path}"
    else:
        summary = f"edited {size} {prepared.original_format} {source} saved to {path}"
    if image.revised_prompt:
        summary += f"\nrevised prompt: {image.revised_prompt}"
    structured: dict[str, Any] = {
        "path": str(path),
        "size": size,
        "format": prepared.original_format,
        "bytes": len(image.data),
        "revised_prompt": image.revised_prompt,
    }
    if source is not None:
        structured["source"] = str(source)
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
        "structuredContent": structured,
    }


async def _load_input(
    registry: ToolRegistry, raw_path: str, execution_context: ToolExecutionContext
) -> tuple[InputImage, Path] | str:
    """Open ``raw_path`` under the read tool's access policy and normalize it for Codex.

    Access errors raise ``ValueError`` as ``read`` does; a file that is not a usable
    image returns the reason.
    """

    try:
        with open_target(
            registry,
            raw_path,
            flags=os.O_RDONLY | os.O_CLOEXEC,
            execution_context=execution_context,
        ) as (descriptor, resolved):
            file_size = os.fstat(descriptor).st_size
            if detect_image_media_type(os.pread(descriptor, 12, 0)) is None:
                return f"{resolved} is not a PNG, JPEG, GIF, or WebP image"
            normalized = await prepare_image(
                os.dup(descriptor), file_size=file_size, policy=CODEX_IMAGE_POLICY
            )
    except OSError as exc:
        raise ValueError(f"could not read file: {exc}") from exc
    prepared = normalized.image
    if normalized.error is not None or prepared is None or prepared.data is None:
        reason = normalized.error or "the image could not be prepared for Codex"
        return f"{resolved} cannot be edited: {reason}"
    return InputImage(prepared.media_type, prepared.data), resolved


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
            "Generate one PNG image from a text prompt, or edit the image at `image`, "
            "with the Codex (ChatGPT) subscription account. Saves the result in the "
            "session and returns it."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1},
                "image": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "path to a PNG, JPEG, GIF, or WebP image to edit; "
                        "omit to generate a new image"
                    ),
                },
                "size": {
                    "type": "string",
                    "enum": list(SIZES),
                    "description": (
                        "size of a new image; an edit keeps the input image's aspect ratio"
                    ),
                },
                "quality": {"type": "string", "enum": list(QUALITIES)},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    )
