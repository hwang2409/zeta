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


class _InputBudget:
    __slots__ = ("remaining",)

    def __init__(self, remaining: int) -> None:
        self.remaining = remaining

    def charge(self, amount: int) -> None:
        self.remaining -= amount
        if self.remaining < 0:
            raise ValueError("batch read exceeds its 32 MiB input budget")


def _count_line_endings(chunk: bytes, carried_cr: bool) -> int:
    count = chunk.count(b"\n")
    if b"\r" in chunk:
        count += chunk.count(b"\r") - chunk.count(b"\r\n")
    if carried_cr and chunk[0] == 10:
        count -= 1
    return count


def _advance_lines(
    chunk: bytes, pos: int, count: int, carried_cr: bool,
) -> tuple[int, int, bool]:
    length = len(chunk)
    if carried_cr and pos < length and chunk[pos] == 10:
        pos += 1
        carried_cr = False
    skipped = 0
    while skipped < count and pos < length:
        nl = chunk.find(b"\n", pos)
        cr = chunk.find(b"\r", pos)
        if nl == -1 and cr == -1:
            return length, skipped, False
        if cr != -1 and (nl == -1 or cr < nl):
            pos = cr + 1
            skipped += 1
            if pos < length and chunk[pos] == 10:
                pos += 1
                carried_cr = False
            else:
                carried_cr = pos == length
        else:
            pos = nl + 1
            skipped += 1
            carried_cr = False
    return pos, skipped, carried_cr


def _build_pending_ranges(
    offset: int, limit: int | None, ranges: list[list[int]] | None,
) -> deque[tuple[int, int | None]]:
    if ranges is None:
        return deque([(offset, None if limit is None else offset + limit)])
    merged: list[tuple[int, int | None]] = []
    for start, end in sorted(ranges):
        zero_start = start - 1
        if merged and merged[-1][1] is not None and zero_start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((zero_start, end))
    return deque(merged)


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
    input_budget: _InputBudget | None = None,
) -> StructuredToolResult:
    batch_mode = input_budget is not None
    pending = _build_pending_ranges(offset, limit, ranges)
    newline_byte_count = 0
    last_byte: int | None = None
    decoder = codecs.getincrementaldecoder("utf-8")()
    line_index = 0
    line_has_data = False
    line_started = False
    pending_carriage_return = False
    carried_cr = False
    decoding = False
    fast_truncated = False
    tail_bytes = 0
    tail_crlf = 0
    tail_has_data = False
    tail_ends_eol = False
    need_leading_sep = False

    def selected() -> bool:
        if not pending:
            return False
        start, end = pending[0]
        return line_index >= start and (end is None or line_index < end)

    def begin_line() -> None:
        output.begin_line()
        if numbered:
            output.append(f"{line_index + 1}\t")

    def append_newline() -> None:
        nonlocal line_has_data, line_index, line_started
        if selected() and not line_started:
            begin_line()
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
        digest.update(chunk)
        newline_byte_count += chunk.count(b"\n")
        last_byte = chunk[-1]
        if not pending:
            if batch_mode:
                line_index += _count_line_endings(chunk, carried_cr)
                carried_cr = chunk[-1] == 13
            continue
        if fast_truncated:
            if carried_cr and chunk[0] == 10:
                if not tail_has_data:
                    sub = chunk[1:]
                    carried_cr = False
                    if sub:
                        tail_has_data = True
                        tail_bytes += len(sub)
                        tail_crlf += sub.count(b"\r\n")
                        carried_cr = sub[-1] == 13
                        tail_ends_eol = sub[-1] in (10, 13)
                    continue
                tail_crlf += 1
            tail_has_data = True
            tail_bytes += len(chunk)
            tail_crlf += chunk.count(b"\r\n")
            carried_cr = chunk[-1] == 13
            tail_ends_eol = chunk[-1] in (10, 13)
            continue
        if not decoding and line_index < pending[0][0]:
            chunk_lines = _count_line_endings(chunk, carried_cr)
            if line_index + chunk_lines < pending[0][0]:
                line_index += chunk_lines
                carried_cr = chunk[-1] == 13
                continue
        pos = 0
        length = len(chunk)
        while pos < length and pending:
            start, end = pending[0]
            if not decoding and line_index < start:
                pos, skipped, carried_cr = _advance_lines(
                    chunk, pos, start - line_index, carried_cr,
                )
                line_index += skipped
                if line_index < start:
                    break
                if pos >= length:
                    break
            if not decoding:
                if carried_cr and chunk[pos] == 10:
                    pos += 1
                    carried_cr = False
                    if pos >= length:
                        break
                decoder = codecs.getincrementaldecoder("utf-8")()
                decoding = True
            if end is None:
                segment = chunk[pos:]
                pos = length
                if input_budget is not None:
                    input_budget.charge(len(segment))
                append_chunk(decoder.decode(segment, final=False))
                if not batch_mode and output.truncated:
                    pending_utf8 = len(decoder.getstate()[0])
                    if pending_carriage_return:
                        pending_carriage_return = False
                        append_newline()
                        carried_cr = True
                    else:
                        carried_cr = False
                    tail_bytes = pending_utf8
                    tail_crlf = 0
                    tail_has_data = pending_utf8 > 0
                    tail_ends_eol = False
                    need_leading_sep = not line_started
                    fast_truncated = True
                    decoding = False
            else:
                need = end - line_index - int(pending_carriage_return)
                seg_end, skipped, seg_carried_cr = _advance_lines(
                    chunk, pos, need, pending_carriage_return,
                )
                segment = chunk[pos:seg_end]
                if input_budget is not None:
                    input_budget.charge(len(segment))
                append_chunk(decoder.decode(segment, final=False))
                pos = seg_end
                if skipped == need:
                    append_chunk(decoder.decode(b"", final=True))
                    if pending_carriage_return:
                        pending_carriage_return = False
                        append_newline()
                    pending.popleft()
                    decoding = False
                    carried_cr = seg_carried_cr
        if pos < length and not pending and batch_mode:
            line_index += _count_line_endings(chunk[pos:], carried_cr)
            carried_cr = chunk[-1] == 13
    if decoding:
        append_chunk(decoder.decode(b"", final=True))
        if pending_carriage_return:
            pending_carriage_return = False
            append_newline()
        if line_has_data and selected() and not line_started:
            begin_line()
    if fast_truncated and tail_has_data:
        delta = (
            tail_bytes
            - tail_crlf
            - (1 if tail_ends_eol else 0)
            + (1 if need_leading_sep else 0)
        )
        output.add_truncated_bytes(delta)
    if batch_mode:
        line_count = line_index + (
            1 if last_byte is not None and last_byte not in (10, 13) else 0
        )
    else:
        line_count = newline_byte_count + (
            1 if last_byte is not None and last_byte != 10 else 0
        )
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
    budget = _InputBudget(32 * 1024 * 1024)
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
                input_budget=budget,
            )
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
