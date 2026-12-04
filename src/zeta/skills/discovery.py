"""Shared markdown discovery primitives for skills and agents."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

_logger = logging.getLogger(__name__)
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_WHITESPACE_RE = re.compile(r"\s")


@dataclass(frozen=True, slots=True)
class MarkdownDocument:
    """A parsed markdown definition and its pinned discovery root."""

    entry_path: Path
    path: Path
    root: Path
    metadata: dict[str, object]
    body: str
    raw: bytes


class NamedItem(Protocol):
    name: str


def is_slash_safe_name(name: str) -> bool:
    """Return whether a name can be addressed by slash input."""

    return bool(name) and "/" not in name and _WHITESPACE_RE.search(name) is None


def contained_path(path: Path, root: Path, kind: str) -> Path:
    """Resolve a definition path while keeping it inside its discovery root."""

    try:
        resolved = path.resolve()
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"{kind} document {path} resolves outside {kind}s root {root}"
        ) from exc
    return resolved


class DiscoveryNotice(str):
    """A discovery warning that keeps its path and error for structured readers."""

    path: Path
    error: str


def warn_discovery(path: Path, error: Exception | str, kind: str) -> str:
    """Log and return one tolerant-discovery warning."""

    message = DiscoveryNotice(f"ignored {kind} {path}: {error}")
    message.path, message.error = path, str(error)
    _logger.warning(message)
    return message


def parse_frontmatter(
    lines: list[str], path: Path, kind: str
) -> dict[str, object]:
    """Parse common frontmatter while ignoring unknown keys."""

    try:
        values = yaml.load("\n".join(lines), Loader=_YAML_LOADER)
    except yaml.YAMLError as exc:
        raise ValueError(f"{kind} {path} has invalid YAML frontmatter") from exc
    if not isinstance(values, dict):
        raise ValueError(  # noqa: TRY004 — malformed metadata is skipped
            f"{kind} {path} frontmatter must be a mapping"
        )
    missing = [key for key in ("name", "description") if key not in values]
    if missing:
        raise ValueError(
            f"{kind} {path} frontmatter is missing: {', '.join(missing)}"
        )
    name = values["name"]
    if type(name) is not str or not name.strip():
        raise ValueError(f"{kind} {path} frontmatter name must be a nonempty string")
    if not is_slash_safe_name(name):
        raise ValueError(f"{kind} {path} frontmatter name must be one nonempty word")
    description = values["description"]
    if type(description) is not str or not description.strip():
        raise ValueError(
            f"{kind} {path} frontmatter description must be a nonempty string"
        )
    return values


def read_markdown(path: Path, kind: str) -> tuple[dict[str, object], str]:
    """Read common frontmatter and a non-empty markdown body."""

    return _parse_markdown(path.read_bytes(), path, kind)


def parse_document(raw: bytes, entry_path: Path, path: Path, root: Path, kind: str) -> MarkdownDocument:
    """Parse one definition's bytes exactly as discovery does; raise ValueError or UnicodeError."""

    metadata, body = _parse_markdown(raw, path, kind)
    return MarkdownDocument(
        entry_path=entry_path, path=path, root=root, metadata=metadata, body=body, raw=raw
    )


def _parse_markdown(raw: bytes, path: Path, kind: str) -> tuple[dict[str, object], str]:
    text = raw.decode("utf-8")
    if "\r" not in text:
        first_nl = text.find("\n")
        if first_nl == -1:
            if text.strip() != "---":
                raise ValueError(f"{kind} {path} is missing YAML frontmatter")
            raise ValueError(f"{kind} {path} has unterminated YAML frontmatter")
        if text[:first_nl].strip() != "---":
            raise ValueError(f"{kind} {path} is missing YAML frontmatter")
        pos = first_nl + 1
        fm_lines: list[str] = []
        end_pos = -1
        while True:
            next_nl = text.find("\n", pos)
            if next_nl == -1:
                line = text[pos:]
                if line.strip() == "---":
                    end_pos = len(text)
                break
            line = text[pos:next_nl]
            if line.strip() == "---":
                end_pos = next_nl + 1
                break
            fm_lines.append(line)
            pos = next_nl + 1
        if end_pos == -1:
            raise ValueError(f"{kind} {path} has unterminated YAML frontmatter")
        metadata = parse_frontmatter(fm_lines, path, kind)
        body = text[end_pos:].strip()
        if not body:
            raise ValueError(f"{kind} {path} has an empty prompt body")
        return metadata, body

    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{kind} {path} is missing YAML frontmatter")
    end = -1
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end == -1:
        raise ValueError(f"{kind} {path} has unterminated YAML frontmatter")
    metadata = parse_frontmatter(lines[1:end], path, kind)
    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise ValueError(f"{kind} {path} has an empty prompt body")
    return metadata, body


def discover_markdown[Item](
    directory: Path,
    *,
    kind: str,
    build: Callable[[MarkdownDocument], Item],
    notices: list[str] | None = None,
    document_name: str | None = None,
    capture: Callable[[Item, MarkdownDocument], None] | None = None,
) -> list[Item]:
    """Discover one tier of flat markdown or named directory documents."""

    if not directory.is_dir():
        return []
    try:
        root = directory.resolve()
        entries: list[tuple[str, Path, bool]] = []
        with os.scandir(directory) as scanner:
            for dir_entry in scanner:
                name = dir_entry.name
                if dir_entry.is_dir():
                    if document_name is not None:
                        entries.append((name, Path(dir_entry.path), True))
                elif name.endswith(".md"):
                    entries.append((name, Path(dir_entry.path), False))
        entries.sort(key=lambda item: item[0])
    except (OSError, RuntimeError, UnicodeError) as exc:
        notice = warn_discovery(directory, exc, kind)
        if notices is not None:
            notices.append(notice)
        return []

    discovered: list[Item] = []
    paths_by_name: dict[str, Path] = {}
    for _, entry_path, is_dir in entries:
        document_path = (
            entry_path / document_name
            if document_name is not None and is_dir
            else entry_path
        )
        try:
            resolved_path = contained_path(document_path, root, kind)
            if is_dir and not resolved_path.is_file():
                continue
            document = parse_document(
                resolved_path.read_bytes(), entry_path, resolved_path, root, kind
            )
            item = build(document)
        except (
            OSError,
            UnicodeError,
            ValueError,
            RecursionError,
            yaml.YAMLError,
        ) as exc:
            notice = warn_discovery(document_path, exc, kind)
            if notices is not None:
                notices.append(notice)
            continue
        name = document.metadata["name"]
        assert isinstance(name, str)
        previous_path = paths_by_name.get(name)
        if previous_path is not None:
            raise ValueError(
                f"duplicate {kind} name {name!r} in {previous_path} and {entry_path}"
            )
        paths_by_name[name] = entry_path
        discovered.append(item)
        if capture is not None:
            capture(item, document)
    return discovered


def discover_session_items[Item: NamedItem](
    *,
    home: str | Path | None,
    project_dir: str | Path | None,
    packaged: Callable[[list[str]], list[Item]],
    discover: Callable[[Path, str, list[str]], list[Item]],
    warn_override: Callable[[Item], str] | None = None,
) -> tuple[tuple[Item, ...], tuple[str, ...]]:
    """Discover packaged, home, and project items with last-tier precedence."""

    notices: list[str] = []
    tiers: list[list[Item]] = [packaged(notices)]
    if home is not None:
        tiers.append(discover(Path(home), "home", notices))
    if project_dir is not None:
        tiers.append(discover(Path(project_dir) / ".zeta", "project", notices))

    if warn_override is not None:
        packaged_names = {item.name for item in tiers[0]}
        for tier in tiers[1:]:
            for item in tier:
                if item.name in packaged_names:
                    notices.append(warn_override(item))

    selected: dict[str, Item] = {}
    for tier in tiers:
        for item in tier:
            selected[item.name] = item
    items = tuple(
        item for tier in tiers for item in tier if selected[item.name] is item
    )
    return items, tuple(notices)


def snapshot_metadata(
    *,
    name: str,
    description: str,
    source: str,
    path: Path | None,
    root_name: str,
    root: Path | None,
) -> dict[str, object]:
    """Build the shared metadata-only snapshot shape."""

    return {
        "name": name,
        "description": description,
        "source": source,
        "path": str(path) if path is not None else None,
        root_name: str(root) if root is not None else None,
    }


__all__ = [
    "DiscoveryNotice",
    "MarkdownDocument",
    "contained_path",
    "discover_markdown",
    "discover_session_items",
    "is_slash_safe_name",
    "parse_document",
    "parse_frontmatter",
    "read_markdown",
    "snapshot_metadata",
    "warn_discovery",
]
