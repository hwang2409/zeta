"""The built-in UTF-8 str_replace file editing tool."""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
from collections.abc import Callable
from contextlib import ExitStack
from itertools import pairwise
from typing import NotRequired, TypedDict

from ...protocol.types import StructuredToolResult
from ...telemetry.effects import (
    EffectHandle,
    FileCancelled,
    FileEffectSpec,
    FileFailed,
    FilePartial,
    FileSuccess,
    normalize_path,
)
from ...telemetry.final_body import begin_current_effect, current_effect_link
from .._atomic_replace import (
    BatchRollbackError,
    ConcurrentFileChangeError,
    FilePublicationOutcomeUnknownError,
    FilePublishedWithoutDurabilityError,
    PublicationGuard,
    atomic_replace,
    file_version,
    publish_replacements,
    release_file_resource,
    run_file_worker,
    stage_replacement,
)
from .._shared.file_arguments import MAX_FILES, PATH, file_subject
from .._shared.sandbox import _path_from_fd, open_target
from ..registry import (
    AbortSignal,
    ToolExecutionContext,
    ToolRegistry,
    _error_result,
    _success_result,
    text_block,
)


class EditReplacement(TypedDict):
    old_string: str
    new_string: str


class EditArguments(TypedDict):
    path: NotRequired[str]
    files: NotRequired[list[dict]]
    old_string: NotRequired[str]
    new_string: NotRequired[str]
    edits: NotRequired[list[EditReplacement]]


class EditStructuredContent(TypedDict):
    path: str
    bytes_before: int
    bytes_after: int
    sha256_after: str
    # Single edits only: the 1-based file line where new_string starts.
    start_line: NotRequired[int]


def _count_overlapping(content: str, old_string: str, start: int) -> int:
    count = 0
    while (match := content.find(old_string, start)) != -1:
        count += 1
        start = match + 1
    return count


_EDIT_LOCK = threading.Lock()
_BATCH_BYTES = 32 * 1024 * 1024


class _CurrentExcerpt(TypedDict):
    start_line: int
    text: str


def _near_current(content: str, old: str) -> _CurrentExcerpt:
    """Prefer a surviving exact line, then a short prefix, then the file start."""
    anchors = [line.strip()[:120] for line in old.split("\n", 24)[:24] if line.strip()]
    seen: dict[str, int] = {}

    def find(key: str) -> int:
        found = seen.get(key)
        if found is None:
            found = seen[key] = content.find(key)
        return found

    position = -1
    for anchor in sorted(anchors, key=len, reverse=True):
        if len(anchor) < 4:
            break
        # Every longer key starts with anchor[:12], so if that prefix is absent
        # none of the longer keys can match.
        if find(anchor[:12]) < 0:
            continue
        for key in (anchor, anchor[:24], anchor[:12]):
            if (position := find(key)) >= 0:
                break
        if position >= 0:
            break
    start = max(0, position - 240)
    if position > start:
        # Keep the anchor near the top of the ordinary conflict card, even
        # when the surrounding lines are very short.
        prefix = content[start:position].rsplit("\n", 6)
        if len(prefix) > 6:
            start += len(prefix[0]) + 1
    end = min(len(content), start + 800)
    line = content.count("\n", 0, start) + 1
    return {"start_line": line, "text": content[start:end]}


def _missing_match(message: str, content: str, old_string: str) -> StructuredToolResult:
    line = _near_current(content, old_string)
    result = _error_result(message)
    assert result["structuredContent"] is not None
    result["structuredContent"]["current_excerpt"] = dict(line)
    result["content"].append(text_block(
        f"current excerpt (from line {line['start_line']}):\n{line['text']}"
    ))
    return result


def _match_replacements(
    content: str,
    replacements: list[tuple[str, str]],
    raw_path: str,
    *,
    batch: bool,
) -> list[tuple[int, int, str, int]] | StructuredToolResult:
    """Match each old_string with one scan of content.

    Return the matches in file order, or a diagnostic with optional retry data.
    """
    matches: list[tuple[int, int, str, int]] = []
    for index, (old_string, new_string) in enumerate(replacements):
        label = f"edits {index + 1}: " if batch else ""
        start = content.find(old_string)
        if start == -1:
            return _missing_match(f"{label}old_string not found in {raw_path}", content, old_string)
        if content.find(old_string, start + 1) != -1:
            # only the error message needs the exact overlapping count
            return _error_result(
                f"{label}old_string found "
                f"{_count_overlapping(content, old_string, start)} times in "
                f"{raw_path}; must be unique"
            )
        matches.append((start, start + len(old_string), new_string, index))

    matches.sort(key=lambda match: match[0])
    for previous, current in pairwise(matches):
        if current[0] < previous[1]:
            return _error_result(f"edits {previous[3] + 1} and {current[3] + 1} overlap in {raw_path}")
    return matches


def _apply_matches(content: str, matches: list[tuple[int, int, str, int]]) -> bytes:
    parts: list[str] = []
    position = 0
    for start, end, new_string, _ in matches:
        parts.extend((content[position:start], new_string))
        position = end
    parts.append(content[position:])
    return "".join(parts).encode("utf-8")


def _serial_edit_target(*args, **kwargs) -> StructuredToolResult:
    with _EDIT_LOCK:
        if kwargs["abort_signal"].is_set():
            raise asyncio.CancelledError
        return _edit_target(*args, **kwargs)


def _edit_target(
    registry: ToolRegistry,
    raw_path: str,
    replacements: list[tuple[str, str]],
    *,
    batch: bool,
    abort_signal: AbortSignal,
    execution_context: ToolExecutionContext,
    publication: PublicationGuard,
    opened: Callable[[EffectHandle], None],
) -> StructuredToolResult:
    try:
        for old_string, new_string in replacements:
            old_string.encode("utf-8")
            new_string.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("old_string and new_string must be valid UTF-8") from exc

    with open_target(
        registry,
        raw_path,
        flags=os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
        execution_context=execution_context,
    ) as (file_descriptor, _resolved_path):
        path = _path_from_fd(file_descriptor)
        state = os.fstat(file_descriptor)
        with os.fdopen(file_descriptor, "rb", closefd=False) as handle:
            content_bytes = handle.read()
        try:
            content = content_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"file is not valid UTF-8: {path}") from exc

        matches = _match_replacements(content, replacements, raw_path, batch=batch)
        if not isinstance(matches, list):
            return matches

        updated_bytes = _apply_matches(content, matches)
        expected_digest = hashlib.sha256(content_bytes).digest()
        if current_effect_link() is not None:
            opened(begin_current_effect(FileEffectSpec(
                "file", "edit", normalize_path(path, cwd=registry.bash_cwd, home=os.environ.get("HOME", "")),
                "atomic_replace", len(matches), len(content_bytes), len(updated_bytes),
            )))
        try:
            atomic_replace(
                file_descriptor,
                path,
                updated_bytes,
                abort_signal,
                publication,
                expected_digest=expected_digest,
                expected_state=state,
            )
        except ConcurrentFileChangeError as exc:
            raise ValueError(
                f"target changed while edit was in progress: {path}"
            ) from exc

    structured_content: EditStructuredContent = {
        "path": path,
        "bytes_before": len(content_bytes),
        "bytes_after": len(updated_bytes),
        "sha256_after": hashlib.sha256(updated_bytes).hexdigest(),
    }
    if not batch:
        structured_content["start_line"] = content.count("\n", 0, matches[0][0]) + 1
    message = f"edited {path}: {len(content_bytes)} bytes → {len(updated_bytes)} bytes"
    if batch:
        message += f" ({len(replacements)} replacements)"
    return _success_result(
        text_block(message),
        structured_content=structured_content,
    )


def _edit_files(
    registry: ToolRegistry, files: list[dict], execution_context: ToolExecutionContext,
    check_cancel: Callable[[], None],
) -> StructuredToolResult:
    warnings: list[str] = []
    with _EDIT_LOCK, ExitStack() as stack:
        prepared = []
        receipts = []
        identities = set()
        remaining = _BATCH_BYTES
        for file in files:
            check_cancel()
            raw_path = file["path"]
            replacements = [(edit["old_string"], edit["new_string"]) for edit in file["edits"]]
            for old, new in replacements:
                old.encode("utf-8")
                new.encode("utf-8")
            opener = open_target(registry, raw_path, flags=os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 execution_context=execution_context)
            fd, resolved = opener.__enter__()
            stack.callback(release_file_resource, lambda opener=opener: opener.__exit__(None, None, None),
                           warnings, raw_path)
            state = os.fstat(fd)
            identity = state.st_dev, state.st_ino
            if identity in identities:
                raise ValueError(f"duplicate edit target: {resolved}")
            identities.add(identity)
            with os.fdopen(fd, "rb", closefd=False) as handle:
                before = handle.read(remaining + 1)
            if file_version(os.fstat(fd)) != file_version(state):
                raise ConcurrentFileChangeError(f"target changed while reading: {resolved}")
            remaining -= len(before)
            if remaining < 0:
                raise ValueError("batch edit exceeds its 32 MiB input/output budget")
            content = before.decode("utf-8")
            matches = _match_replacements(content, replacements, raw_path, batch=True)
            if not isinstance(matches, list):
                return matches
            if sum(len(new.encode("utf-8")) for _, _, new, _ in matches) > _BATCH_BYTES:
                raise ValueError("batch replacement text exceeds 32 MiB")
            after = _apply_matches(content, matches)
            remaining -= len(after)
            if remaining < 0:
                raise ValueError("batch edit exceeds its 32 MiB input/output budget")
            path = str(resolved)
            prepared.append((path, state, before, after, warnings))
            receipts.append({"path": path, "bytes_before": len(before), "bytes_after": len(after),
                             "sha256_after": hashlib.sha256(after).hexdigest()})

        staged = []
        for entry in prepared:
            check_cancel()
            staged.append(stack.enter_context(stage_replacement(*entry)))
        try:
            publish_replacements(staged, check_cancel)
        except BatchRollbackError as exc:
            result = _error_result(str(exc), hint="inspect the affected paths before retrying")
            assert result["structuredContent"] is not None
            result["structuredContent"]["outcome"] = "partial"
            result["structuredContent"]["uncertain_paths"] = exc.unrestored
            result["structuredContent"]["backup_paths"] = exc.backups
            return result
    message = f"edited {len(receipts)} files"
    if warnings:
        message += f"; committed with {len(warnings)} cleanup warning(s)"
    return _success_result(text_block(message), structured_content={
        "files": receipts, "outcome": "committed", "cleanup_warnings": warnings,
    })


async def _run_batch(registry, files, execution_context, abort_signal):
    cancelled = threading.Event()

    def check_cancel():
        if cancelled.is_set() or abort_signal.is_set():
            raise asyncio.CancelledError

    task = asyncio.create_task(asyncio.to_thread(
        _edit_files, registry, files, execution_context, check_cancel,
    ))
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            if task.done():
                return task.result()


async def _edit(
    registry: ToolRegistry,
    arguments: EditArguments,
    abort_signal: AbortSignal,
    *,
    execution_context: ToolExecutionContext,
) -> StructuredToolResult:
    if "files" in arguments:
        file_subject(arguments)
        return await _run_batch(registry, arguments["files"], execution_context, abort_signal)
    if "path" not in arguments:
        raise ValueError("supply files or a single path")
    batch = arguments.get("edits")
    if batch is None:
        if "old_string" not in arguments or "new_string" not in arguments:
            return _error_result(
                "invalid arguments: supply old_string and new_string, or edits",
                kind="invalid_arguments",
            )
        replacements = [(arguments["old_string"], arguments["new_string"])]
    else:
        if "old_string" in arguments or "new_string" in arguments:
            return _error_result(
                "invalid arguments: use edits or old_string/new_string, not both",
                kind="invalid_arguments",
            )
        replacements = [(edit["old_string"], edit["new_string"]) for edit in batch]

    effect: EffectHandle | None = None
    terminal: FileSuccess | FileFailed | FileCancelled | FilePartial | None = None
    loop = asyncio.get_running_loop()

    def accept(handle: EffectHandle) -> None:
        nonlocal effect
        effect = handle
        if terminal is not None:
            handle.finish(terminal)

    def opened(handle: EffectHandle) -> None:
        loop.call_soon_threadsafe(accept, handle)

    def finish(facts: FileSuccess | FileFailed | FileCancelled | FilePartial) -> None:
        nonlocal terminal
        terminal = facts
        if effect is not None:
            effect.finish(facts)

    try:
        result = await run_file_worker(
            _serial_edit_target,
            registry,
            arguments["path"],
            replacements,
            batch=batch is not None,
            abort_signal=abort_signal,
            execution_context=execution_context,
            signal=abort_signal,
            opened=opened,
        )
    except BaseException as exc:
        if isinstance(exc, FilePublicationOutcomeUnknownError):
            finish(FilePartial("partial", "publication_outcome_unknown"))
        elif isinstance(exc, FilePublishedWithoutDurabilityError):
            finish(FilePartial("partial", "published_not_durable"))
        elif isinstance(exc, asyncio.CancelledError):
            finish(FileCancelled("cancelled"))
        elif isinstance(exc.__cause__, ConcurrentFileChangeError):
            finish(FileFailed("failed", "concurrent_change"))
        else:
            finish(FileFailed("failed", "publication_failed"))
        raise
    finish(FileSuccess("success", "durable"))
    return result


_EDITS = {
    "type": "array", "minItems": 1, "maxItems": 50,
    "items": {
        "type": "object", "required": ["old_string", "new_string"], "additionalProperties": False,
        "properties": {
            "old_string": {"type": "string", "minLength": 1},
            "new_string": {"type": "string"},
        },
    },
}


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "edit", _edit, binding="shared",
        approval_subject="path", approval_subject_resolver=file_subject,
        description=(
            "Atomically replace unique, non-overlapping exact UTF-8 strings in one file "
            "(`path` with `old_string`/`new_string` or `edits`) or multiple files (`files`). "
            "All matches are checked against the originals before publication; a handled "
            "failure rolls back published files where possible. Relative paths resolve from the session cwd."
        ),
        parameters={
            "type": "object", "additionalProperties": False,
            "properties": {
                "path": {
                    **PATH,
                    "description": "Single target file path; pair with old_string/new_string or edits (cannot combine with files).",
                },
                "old_string": {
                    "type": "string",
                    "description": "Exact unique text to replace (single-file mode only; cannot combine with edits or files).",
                },
                "new_string": {
                    "type": "string",
                    "description": "Replacement text for old_string.",
                },
                "edits": {
                    **_EDITS,
                    "description": "Non-overlapping exact replacements for path (cannot combine with old_string/new_string or files).",
                },
                "files": {
                    "type": "array", "minItems": 1, "maxItems": MAX_FILES,
                    "description": "Multi-file batch of {path, edits} entries checked and staged together (cannot combine with path).",
                    "items": {
                        "type": "object", "required": ["path", "edits"], "additionalProperties": False,
                        "properties": {"path": PATH, "edits": _EDITS},
                    },
                },
            },
        },
    )
