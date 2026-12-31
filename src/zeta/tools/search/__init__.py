"""Bounded ripgrep results over approved workspace roots."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from ...core.process.shell import create_tool_subprocess_exec
from ...runtime.cleanup import DeferredCancellation
from .._shared.file_arguments import MAX_FILES, PATH, distinct_paths
from .._shared.file_io import open_off_loop
from .._shared.sandbox import open_search_root
from ..code import output_budget
from ..registry import (
    AbortSignal,
    ToolExecutionContext,
    ToolRegistry,
    _BoundedText,
    _success_result,
)

_RECORD_LIMIT = 256 * 1024
_TIMEOUT = 15


def _roots(arguments: Mapping[str, Any]) -> str | tuple[str, ...]:
    # The string case is used when normalizing an exact approval rule.
    if isinstance(arguments.get("path"), str):
        return arguments["path"]
    return distinct_paths(tuple(arguments.get("paths", ["."])))


def _rg_text(value: dict[str, str]) -> str:
    if "text" in value:
        return value["text"]
    return base64.b64decode(value["bytes"]).decode("utf-8", "replace")


async def _read_stderr(reader: asyncio.StreamReader) -> str:
    retained = bytearray()
    while chunk := await reader.read(8192):
        retained.extend(chunk[:max(0, 2048 - len(retained))])
    return retained.decode("utf-8", "replace").strip()


async def _scan(
    argv: list[str], fd: int, cwd_fd: int, path: Path, is_dir: bool, count: int, maximum: int,
    output: _BoundedText, abort_signal: AbortSignal, context: int,
) -> tuple[int, str | None]:
    executable = await create_tool_subprocess_exec(
        [*argv, "." if is_dir else "-"],
        cwd_fd=cwd_fd, env={"LC_ALL": "C"}, limit=_RECORD_LIMIT,
        stdin=asyncio.subprocess.DEVNULL if is_dir else fd,
    )
    assert executable.stdout is not None and executable.stderr is not None
    stderr = asyncio.create_task(_read_stderr(executable.stderr))
    trailing_until = 0
    try:
        while True:
            if abort_signal.is_set():
                raise asyncio.CancelledError
            try:
                line = await executable.stdout.readline()
            except ValueError:
                return count, "ripgrep emitted an oversized record"
            if not line:
                break
            record = json.loads(line)
            kind = record["type"]
            if count == maximum and kind in {"match", "end"}:
                return count, "match cap"
            if kind not in {"match", "context"}:
                continue
            data = record["data"]
            current = str(path / _rg_text(data["path"])) if is_dir else str(path)
            if kind == "match":
                count += 1
                trailing_until = data["line_number"] + context
            elif count == maximum and data["line_number"] > trailing_until:
                return count, "match cap"
            separator = ":" if kind == "match" else "-"
            output.begin_line()
            output.append(f"{current}{separator}{data['line_number']}{separator}"
                          + _rg_text(data["lines"]).removesuffix("\n").removesuffix("\r"))
            if output.truncated:
                return count, "output cap"
            if count == maximum and data["line_number"] == trailing_until:
                return count, "match cap"
        error = await stderr
        if (status := await executable.wait()) not in {0, 1}:
            raise ValueError(f"ripgrep failed (exit {status}): {error}")
        return count, None
    finally:
        cleanup = DeferredCancellation()
        executable.close_pipes()
        try:
            await cleanup.finish(executable.stop(0.1))
        finally:
            stderr.cancel()
            await cleanup.finish(asyncio.gather(stderr, return_exceptions=True))
        if cleanup.cancelled:
            raise asyncio.CancelledError


@contextmanager
def _open_roots(registry, arguments, execution_context, abort_signal):
    rg = shutil.which("rg")
    if rg is None:
        raise ValueError("search requires ripgrep (rg) on the host PATH")
    with ExitStack() as stack:
        roots = []
        session_cwd_fd = None
        for raw in _roots(arguments):
            if abort_signal.is_set():
                raise asyncio.CancelledError
            fd, path, is_dir = stack.enter_context(open_search_root(
                registry, raw, execution_context=execution_context,
            ))
            if not is_dir and session_cwd_fd is None:
                # The child reads a file from stdin but still needs a cwd.
                session_cwd_fd = registry._open_cwd()
                stack.callback(os.close, session_cwd_fd)
            cwd_fd = fd if is_dir else session_cwd_fd
            assert cwd_fd is not None
            roots.append((fd, cwd_fd, path, is_dir))
        yield os.path.abspath(rg), roots


async def _search(
    registry: ToolRegistry, arguments: dict[str, Any], abort_signal: AbortSignal,
    *, execution_context: ToolExecutionContext,
):
    maximum = arguments.get("max", 200)
    context = arguments.get("context", 0)
    options = ["--no-config", "--no-follow", "--no-ignore-global",
            "--json", "--threads", "2", "--context", str(context),
            "-e", arguments["pattern"], "--"]
    output = _BoundedText(max(1, output_budget(registry, execution_context) - 100))
    count = 0
    stopped = None
    try:
        async with asyncio.timeout(_TIMEOUT), open_off_loop(
            _open_roots(registry, arguments, execution_context, abort_signal),
        ) as (rg, roots):
            for fd, cwd_fd, path, is_dir in roots:
                count, stopped = await _scan([rg, *options], fd, cwd_fd, path, is_dir, count, maximum, output, abort_signal, context)
                if stopped is not None:
                    break
    except TimeoutError:
        raise ValueError(f"search exceeded {_TIMEOUT}s; narrow the roots or pattern") from None
    block = output.render()
    headline = f"{count} {'match' if count == 1 else 'matches'}"
    if stopped:
        headline += f" (stopped: {stopped})"
    block["text"] = headline + ("\n" + block["text"] if block["text"] else "")
    block["full_size"] += len(headline) + bool(output.full_size)
    block["truncated"] = stopped is not None
    return _success_result(block, structured_content={"match_count": count, "stopped": stopped})


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "search", _search, binding="shared", parallel_safe=True,
        approval_subject="path", approval_subject_resolver=_roots,
        description=(
            "Search UTF-8 workspace files for matching lines using ripgrep regex, "
            "with a total match cap and optional context lines. "
            "Roots default to the session cwd; directory walks do not follow symlinks."
        ),
        parameters={
            "type": "object", "required": ["pattern"], "additionalProperties": False,
            "properties": {
                "pattern": {
                    "type": "string", "minLength": 1, "maxLength": 4096,
                    "description": "Ripgrep regular expression (use (?i) for case-insensitive matching).",
                },
                "paths": {
                    "type": "array", "minItems": 1, "maxItems": MAX_FILES, "items": PATH,
                    "description": "File or directory roots to search (defaults to session cwd).",
                },
                "context": {
                    "type": "integer", "minimum": 0, "maximum": 10,
                    "description": "Context lines before and after each match (default 0).",
                },
                "max": {
                    "type": "integer", "minimum": 1, "maximum": 1000,
                    "description": "Total match cap across all roots (default 200).",
                },
            },
        },
    )
