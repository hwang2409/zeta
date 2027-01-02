"""Sessionless controller-only `folder_complete` handler under the serve user's home."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "folder_complete_v1"
MAX_TEXT_BYTES = 4096


def _parse_folder_target(text: object, home: Path) -> tuple[Path, str]:
    from ..protocol import ErrorDescriptor, ProtocolError

    if not isinstance(text, str):
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "text must be a string")
    if "\x00" in text:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "text must not contain NUL bytes")
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "text must be valid Unicode") from exc
    if encoded_size > MAX_TEXT_BYTES:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "text must be at most 4096 UTF-8 bytes",
        )
    if text == "~":
        return home, ""
    if text.startswith("~/"):
        slash = text.rfind("/")
        rel_dir = text[2:slash]
        directory = home / rel_dir if rel_dir else home
        return directory, text[slash + 1 :]
    if text.startswith("/"):
        slash = text.rfind("/")
        dir_text = text[:slash] or "/"
        return Path(dir_text), text[slash + 1 :]
    raise ProtocolError(
        ErrorDescriptor.INVALID_PARAMS,
        "text must be an absolute path or start with ~/",
    )


async def folder_complete(client, request_id, params, controller):
    from ...core.commands import path_completion as core_completion
    from ..protocol import ErrorDescriptor, ProtocolError
    from .path_completion import _drain_scan

    require_params(params, "text")
    home = Path.home()
    directory, basename = _parse_folder_target(params["text"], home)
    cancel_event = threading.Event()
    scan = asyncio.create_task(
        client.connections.run_blocking(
            lambda: core_completion.complete_folders(
                directory,
                basename,
                root=home,
                cancel_event=cancel_event,
            )
        )
    )
    try:
        rows, truncated = await asyncio.shield(scan)
    except asyncio.CancelledError:
        await _drain_scan(scan, cancel_event)
        raise
    except ValueError as exc:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "path must be under the home directory",
        ) from exc
    return {
        "entries": [{"text": row.text, "display": row.display} for row in rows],
        "truncated": truncated,
    }


METHODS = (ResourceMethod("folder_complete", Access.CONTROLLER_READ, folder_complete),)
