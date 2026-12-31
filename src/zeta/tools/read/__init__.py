"""The built-in file reading tool."""

from __future__ import annotations

import asyncio
import base64
import codecs
import hashlib
import os
from collections import deque
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from ...core.abort import AbortSignal
from ...core.thread_call import run_must_complete_thread_call, run_owned_thread_call
from ...media.image_normalization import prepare_image
from ...media.images import detect_image_media_type
from ...protocol.types import StructuredToolResult
from .._shared.file_arguments import MAX_FILES, PATH, file_subject
from .._shared.file_io import open_off_loop
from .._shared.sandbox import open_target
from ..code import output_budget
from ..registry import (
    ToolExecutionContext,
    ToolRegistry,
    _BoundedText,
    _error_result,
    _success_result,
)


class _Digest(Protocol):
    def update(self, data: bytes, /) -> None: ...

    def hexdigest(self) -> str: ...


def _read_handle(
    handle: BinaryIO,
    path: Path,
    offset: int,
    limit: int | None,
    output: _BoundedText,
    digest: _Digest,
    abort_signal: AbortSignal,
    *,
    ranges: list[list[int]] | None = None,
    numbered: bool = False,
    remaining_input: int | None = None,
) -> StructuredToolResult:
    pending = deque(sorted(ranges or []))
    line_count = 0
    last_byte: int | None = None
    decoder = codecs.getincrementaldecoder("utf-8")()
    line_index = 0
    selected_count = 0
    line_has_data = False
    line_started = False
    pending_carriage_return = False

    def selected() -> bool:
        if ranges is None:
            return line_index >= offset and (limit is None or selected_count < limit)
        while pending and pending[0][1] <= line_index:
            pending.popleft()
        return bool(pending and pending[0][0] <= line_index + 1)

    def begin_line() -> None:
        output.begin_line()
        if numbered:
            output.append(f"{line_index + 1}\t")

    def append_newline() -> None:
        nonlocal line_has_data, line_index, line_started, selected_count
        if selected():
            if not line_started:
                begin_line()
            selected_count += 1
        line_index += 1
        line_has_data = False
        line_started = False

    def append_chunk(text: str) -> None:
        nonlocal line_has_data, line_started, pending_carriage_return
        if not text:
            return
        if pending_carriage_return:
            pending_carriage_return = False
            append_newline()
            text = text.removeprefix("\n")
        if text.endswith("\r"):
            pending_carriage_return = True
            text = text[:-1]
        parts = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for index, part in enumerate(parts):
            if part:
                line_has_data = True
                if selected():
                    if not line_started:
                        begin_line()
                        line_started = True
                    output.append(part)
            if index + 1 < len(parts):
                append_newline()

    while True:
        if abort_signal.is_set():
            raise asyncio.CancelledError
        chunk = handle.read(64 * 1024)
        if not chunk:
            break
        if remaining_input is not None:
            remaining_input -= len(chunk)
            if remaining_input < 0:
                raise ValueError("batch read exceeds its 32 MiB input budget")
        digest.update(chunk)
        line_count += chunk.count(b"\n")
        last_byte = chunk[-1]
        append_chunk(decoder.decode(chunk, final=False))
    append_chunk(decoder.decode(b"", final=True))
    if pending_carriage_return:
        pending_carriage_return = False
        append_newline()
    if line_has_data and selected() and not line_started:
        begin_line()
    if remaining_input is not None:
        line_count = line_index + int(line_has_data)
    elif last_byte is not None and last_byte != ord("\n"):
        line_count += 1
    return _success_result(
        output.render(),
        structured_content={
            "path": str(path),
            "sha256": digest.hexdigest(),
            "line_count": line_count,
        },
    )


@contextmanager
def _open_read(registry, raw_path, execution_context):
    with (
        open_target(registry, raw_path, flags=os.O_RDONLY | os.O_CLOEXEC,
                    execution_context=execution_context) as (fd, path),
        os.fdopen(fd, "rb", closefd=False) as handle,
    ):
        yield handle, path, os.fstat(fd).st_size, detect_image_media_type(os.pread(fd, 12, 0))


async def _read_single(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
    *,
    execution_context: ToolExecutionContext,
) -> StructuredToolResult:
    raw_path = arguments["path"]
    offset = arguments.get("offset", 0)
    limit = arguments.get("limit")
    output = _BoundedText(output_budget(registry, execution_context))
    digest = hashlib.sha256()
    try:
        async with open_off_loop(_open_read(registry, raw_path, execution_context)) as (
            handle, resolved_path, file_size, sniffed_type,
        ):
            if sniffed_type is not None:
                if "offset" in arguments or "limit" in arguments:
                    raise ValueError(
                        "offset and limit are not supported for image reads"
                    )
                normalized = await prepare_image(
                    os.dup(handle.fileno()),
                    file_size=file_size,
                    policy=registry.image_policy,
                )
                if normalized.utf8_text:
                    def read_fallback():
                        handle.seek(0)
                        return _read_handle(handle, resolved_path, offset, limit, output, digest, abort_signal)

                    return await run_must_complete_thread_call(read_fallback)
                if normalized.error is not None:
                    raise ValueError(normalized.error)
                prepared = normalized.image
                if prepared is None:
                    raise ValueError("image worker returned no result")
                filename = resolved_path.name
                original = {
                    "bytes": prepared.original_bytes,
                    "width": prepared.original_width,
                    "height": prepared.original_height,
                    "format": prepared.original_format,
                }
                sent = {
                    "bytes": len(prepared.data) if prepared.data is not None else 0,
                    "width": prepared.sent_width,
                    "height": prepared.sent_height,
                    "format": prepared.sent_format,
                }
                receipt = (
                    f"filename={filename} original="
                    f"{original['width']}x{original['height']} "
                    f"{original['bytes']}B {original['format']} sent="
                    f"{sent['width']}x{sent['height']} {sent['bytes']}B "
                    f"{sent['format']} original_unchanged=true path={resolved_path}"
                )
                if prepared.note:
                    receipt = f"{receipt} note={prepared.note}"
                content: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": receipt,
                        "truncated": False,
                        "full_size": len(receipt.encode("utf-8")),
                    }
                ]
                if prepared.data is not None:
                    content.append(
                        {
                            "type": "image",
                            "data": base64.b64encode(prepared.data).decode("ascii"),
                            "mimeType": prepared.media_type,
                            "path": str(resolved_path),
                            "size": len(prepared.data),
                        }
                    )
                return {
                    "content": content,
                    "isError": False,
                    "structuredContent": {
                        "path": str(resolved_path),
                        "filename": filename,
                        "bytes": len(prepared.data) if prepared.data is not None else 0,
                        "format": prepared.sent_format,
                        "sha256": prepared.original_sha256,
                        "original": original,
                        "sent": sent,
                        "original_path": str(resolved_path),
                        "original_unchanged": True,
                    },
                }
            return await run_must_complete_thread_call(partial(
                _read_handle, handle, resolved_path, offset, limit, output, digest, abort_signal,
            ))
    except UnicodeError as exc:
        return _error_result(str(exc), diagnostic="could not decode file as UTF-8")
    except ValueError as exc:
        return _error_result(str(exc))
    except OSError as exc:
        return _error_result(f"could not read file: {exc}")



async def _read(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
    *,
    execution_context: ToolExecutionContext,
) -> StructuredToolResult:
    if "files" not in arguments:
        if "path" not in arguments or "numbered" in arguments:
            raise ValueError("supply files, or path with optional offset and limit")
        return await _read_single(registry, arguments, abort_signal, execution_context=execution_context)

    file_subject(arguments)
    files = arguments["files"]
    for file in files:
        if any(start > end for start, end in file.get("ranges", [])):
            raise ValueError("range start must not exceed range end")
    return await run_owned_thread_call(partial(_read_files, registry, files, arguments.get("numbered", True), abort_signal, execution_context))


def _read_files(registry, files, numbered, abort_signal, execution_context):
    output = _BoundedText(output_budget(registry, execution_context))
    receipts = []
    remaining_input = 32 * 1024 * 1024
    for file in files:
        if abort_signal.is_set():
            raise asyncio.CancelledError
        with _open_read(registry, file["path"], execution_context) as (handle, path, _, sniffed_type):
            if sniffed_type is not None:
                raise ValueError("batch read accepts text only; read images with path")
            output.begin_line()
            output.append(f"==> {path} <==")
            result = _read_handle(
                handle, path, 0, None, output, hashlib.sha256(), abort_signal,
                ranges=file.get("ranges"), numbered=numbered,
                remaining_input=remaining_input,
            )
            remaining_input -= handle.tell()
            receipts.append(result["structuredContent"])
    return _success_result(output.render(), structured_content={"files": receipts})

def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "read",
        _read,
        binding="shared",
        approval_subject="path",
        approval_subject_resolver=file_subject,
        description=(
            "Read UTF-8 files via `files` with optional 1-based inclusive line `ranges` and "
            "numbered lines (default), or read one text or image file (PNG, JPEG, GIF, WebP) "
            "via `path`. Image reads return the image bytes. Relative paths resolve from the "
            "session cwd; ~ and absolute paths outside the cwd are allowed."
        ),
        parallel_safe=True,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    **PATH,
                    "description": "Single text or image file path; cannot combine with files or numbered.",
                },
                "files": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_FILES,
                    "description": (
                        "UTF-8 text files to read (up to 16); omit ranges for a whole file. "
                        "Cannot combine with path, offset, or limit."
                    ),
                    "items": {
                        "type": "object",
                        "required": ["path"],
                        "additionalProperties": False,
                        "properties": {
                            "path": PATH,
                            "ranges": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 32,
                                "description": "1-based inclusive [start, end] line ranges, e.g. [[1, 40]].",
                                "items": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "integer", "minimum": 1},
                                },
                            },
                        },
                    },
                },
                "numbered": {
                    "type": "boolean",
                    "description": "Prefix lines with 1-based line numbers (files mode only; default true).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "0-based starting line index for path text reads (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum number of lines for path text reads.",
                },
            },
            "additionalProperties": False,
        },
    )
