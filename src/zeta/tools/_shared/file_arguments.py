"""Extract all file targets before approval, not after dispatch."""

from collections.abc import Mapping
from typing import Any

MAX_FILES = 16
PATH = {"type": "string", "minLength": 1, "maxLength": 4096}


def distinct_paths(paths: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate paths are not allowed")
    return paths


def file_subject(arguments: Mapping[str, Any]) -> str | tuple[str, ...] | None:
    if "files" not in arguments:
        path = arguments.get("path")
        if path is None:
            raise ValueError("supply files or a single path")
        return path
    if any(field in arguments for field in ("path", "offset", "limit", "edits", "old_string", "new_string")):
        raise ValueError("use files or single-file arguments, not both")
    return distinct_paths(tuple(file["path"] for file in arguments["files"]))
