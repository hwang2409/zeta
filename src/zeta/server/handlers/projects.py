"""Read-only project views for the serve protocol."""

from __future__ import annotations

import difflib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zeta.protocol import _fast_json as fast_json

from ...memory.entry_store import MemoryEntry
from ...memory.entry_views import entry_value, kind_views, render_all_kinds
from ...project_errors import (
    ProjectNotFoundError,
    ProjectRegistryBusyError,
    ProjectRegistryError,
    UnsupportedMemoryFormatError,
)
from ...project_inbox import InboxBusyError, InboxError, ProjectInbox
from ...project_inbox_provenance import is_trusted
from ...project_memory_history import PROJECT_MEMORY_FILES
from ...project_registry import Project, ProjectRegistry
from ..protocol import ErrorDescriptor
from ..session_visibility import ListedSessions, ReadScope

if TYPE_CHECKING:
    from ...core.session import SessionManager
    from ...core.session_metadata import SessionMetadata


ResponseFits = Callable[[object], bool]


class ProjectNotFound(Exception):
    def __init__(self, project_id: str) -> None:
        super().__init__(f"project not found: {project_id}")
        self.project_id = project_id


class RequestValidationError(Exception):
    """A project request contains invalid client parameters."""


PROJECT_REQUEST_EXCEPTIONS = (
    ProjectNotFound,
    RequestValidationError,
    ProjectRegistryError,
    InboxError,
)
DEFAULT_PAGE_LIMIT = 100
MAX_PAGE_LIMIT = 1_000
MAX_DIFF_BYTES = 64 * 1024
DEFAULT_VERSION_ENTRY_LIMIT = 25
MAX_VERSION_ENTRY_LIMIT = 100
DEFAULT_VERSION_SOURCE_LIMIT = 8
MAX_VERSION_SOURCE_LIMIT = 64
_MAX_OPTIONAL_DEPTH = 64
_MAX_OPTIONAL_NODES = 10_000
_OMIT = object()
_INBOX_STATUSES = frozenset({"new", "claimed", "done"})
_PROVENANCE_KEYS = frozenset(
    {
        "session_id",
        "seq_start",
        "seq_end",
        "model",
        "accepted_by",
        "source",
        "peer",
    }
)
_REQUIRED_MESSAGE_FIELDS = frozenset(
    {
        "schema_version",
        "id",
        "from",
        "to_project",
        "kind",
        "title",
        "body",
        "in_reply_to",
        "created_at",
    }
)
_KNOWN_OPTIONAL_MESSAGE_FIELDS = frozenset(
    {
        "origin",
        "to_session",
        "claimer_session",
        "claimed_at",
        "recovery_note",
        "outcome",
        "done_at",
        "reply",
        "reply_id",
    }
)


class ProjectRequests:
    """Build bounded project views without changing project or session state."""

    def __init__(
        self,
        *,
        home: Path,
        manager: SessionManager,
        registry: ProjectRegistry,
    ) -> None:
        self.manager = manager
        self.registry = registry
        self.inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        self.entry_views = EntryProjectViews(registry=registry, manager=manager)

    def project_sessions(
        self, project_id: object, scope: ReadScope | None
    ) -> tuple[list[Any], ListedSessions]:
        """Read sessions for one validated project and return their shared projection."""
        if not isinstance(project_id, str) or not project_id:
            raise RequestValidationError("project_id must be a non-empty string")
        listed = ListedSessions(self.registry.list_projects(), scope)
        listed.require_project(project_id)
        sessions = [
            item
            for item in self.manager.list_sessions_read_only()
            if listed.filter_project(item) == project_id
        ]
        return sessions, listed

    def show(
        self,
        fits: ResponseFits,
        params: dict[str, Any],
        *,
        entry_response: bool,
    ) -> dict[str, object]:
        project = self.require_project(self._project_id(params))
        self._only(params, {"project_id"})
        return (
            self.entry_views.show(fits, project)
            if entry_response
            else self._show(fits, project)
        )

    def memory_log(
        self,
        fits: ResponseFits,
        params: dict[str, Any],
        *,
        entry_response: bool,
    ) -> dict[str, object]:
        project = self.require_project(self._project_id(params))
        return (
            self.entry_views.memory_log(fits, project, params)
            if entry_response
            else self._memory_log(fits, project, params)
        )

    def inbox_view(
        self, fits: ResponseFits, params: dict[str, Any]
    ) -> dict[str, object]:
        project = self.require_project(self._project_id(params))
        return self._inbox(fits, project, params)

    def list_projects(
        self, fits: ResponseFits, params: dict[str, Any]
    ) -> dict[str, object]:
        self._only(params, {"offset", "limit"})
        offset = self._integer(params, "offset", 0, minimum=0)
        limit = self._integer(
            params, "limit", DEFAULT_PAGE_LIMIT, minimum=1, maximum=MAX_PAGE_LIMIT
        )
        projects = self.registry.list_projects()
        listed = ListedSessions(projects, None)
        linked: dict[str | None, list[SessionMetadata]] = defaultdict(list)
        for item in self.manager.list_sessions_read_only():
            linked[listed.filter_project(item)].append(item)
        summaries = [
            self._project_metadata(project, linked.get(project.project_id, []))
            for project in projects
        ]
        return self._page(fits, "projects", summaries, offset, limit)

    def _show(self, fits: ResponseFits, project: Project) -> dict[str, object]:
        linked = [
            item for item in self.manager.list_sessions_read_only()
            if item.project_id == project.project_id
        ]
        state = self.registry.memory_state(project.project_id)
        automatic = set(state.automatic_files)
        files = [
            {
                "name": name,
                "content": state.contents.get(name, ""),
                "automatic": name in automatic,
                "content_truncated": False,
            }
            for name in PROJECT_MEMORY_FILES
        ]
        result = {
            "project": self._project_metadata(project, linked, include_dates=True),
            "memory": {
                "version_id": state.version,
                "digest": state.digest,
                "files": files,
            },
        }
        while not fits(result):
            largest = max(files, key=lambda item: len(str(item["content"]).encode()))
            content = str(largest["content"])
            size = len(content.encode())
            if size == 0:
                raise RuntimeError("project metadata exceeds the protocol frame limit")
            largest["content"], _ = _truncate_utf8(content, size // 2)
            largest["content_truncated"] = True
        return result

    def _memory_log(
        self,
        fits: ResponseFits,
        project: Project,
        params: dict[str, Any],
    ) -> dict[str, object]:
        self._only(params, {"project_id", "offset", "limit", "version_id", "file"})
        version = params.get("version_id")
        name = params.get("file")
        if version is not None or name is not None:
            if not isinstance(version, str) or not version:
                raise RequestValidationError("version_id must be a non-empty string")
            if not isinstance(name, str) or name not in PROJECT_MEMORY_FILES:
                raise RequestValidationError("file must name a project memory file")
            if "offset" in params or "limit" in params:
                raise RequestValidationError(
                    "offset and limit cannot be used with version_id"
                )
            retained = self.registry.memory_log(project.project_id, limit=10_000)
            if version not in {item.get("version") for item in retained}:
                raise RequestValidationError(f"memory version not found: {version}")
            item = self.registry.memory_version_file(project.project_id, version, name)
            diff = "".join(
                difflib.unified_diff(
                    item.parent_content.splitlines(keepends=True),
                    item.content.splitlines(keepends=True),
                    fromfile=f"{name}@parent",
                    tofile=f"{name}@{version}",
                )
            )
            diff, truncated = _truncate_utf8(diff, MAX_DIFF_BYTES)
            result = {
                "version": {
                    **self._record(item.record),
                    "file": name,
                    "content": item.content,
                    "content_truncated": False,
                    "diff": diff,
                    "diff_truncated": truncated,
                }
            }
            while not fits(result):
                detail = result["version"]
                assert isinstance(detail, dict)
                field = "diff" if detail["diff"] else "content"
                value = str(detail[field])
                size = len(value.encode())
                if size == 0:
                    raise RuntimeError(
                        "memory version metadata exceeds the frame limit"
                    )
                detail[field], _ = _truncate_utf8(value, size // 2)
                detail[f"{field}_truncated"] = True
            return result
        offset = self._integer(params, "offset", 0, minimum=0)
        limit = self._integer(
            params, "limit", DEFAULT_PAGE_LIMIT, minimum=1, maximum=MAX_PAGE_LIMIT
        )
        records = [
            self._record(item)
            for item in self.registry.memory_log(project.project_id, limit=10_000)
        ]
        return self._page(fits, "versions", records, offset, limit)

    def _inbox(
        self,
        fits: ResponseFits,
        project: Project,
        params: dict[str, Any],
    ) -> dict[str, object]:
        self._only(params, {"project_id", "status", "offset", "limit"})
        status = params.get("status", "new")
        if not isinstance(status, str) or status not in _INBOX_STATUSES:
            raise RequestValidationError("status must be new, claimed, or done")
        offset = self._integer(params, "offset", 0, minimum=0)
        limit = self._integer(
            params, "limit", DEFAULT_PAGE_LIMIT, minimum=1, maximum=MAX_PAGE_LIMIT
        )
        state = self.inbox.read(project.project_id)
        projected = [
            self.inbox.decorate(project.project_id, item) for item in state[status]
        ]
        messages = [self._bounded_message(fits, item) for item in projected]
        projected_by_id = {item["id"]: item for item in projected}
        invalid = [item for item in state["invalid"] if item["status"] == status]
        return self._page(
            fits,
            "messages",
            messages,
            offset,
            limit,
            extra_for_page=lambda page: {
                "status": status,
                "untrusted": any(
                    not is_trusted(projected_by_id[message["id"]]) for message in page
                ),
                "invalid": invalid,
            },
        )

    def _bounded_message(
        self, fits: ResponseFits, message: dict[str, Any]
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        truncated: list[str] = []

        def mark(path: tuple[str | int, ...]) -> None:
            field = _field_path(path)
            if field not in truncated:
                truncated.append(field)
            result["truncated_fields"] = truncated

        for key, value in message.items():
            if key == "from" and isinstance(value, dict):
                sender: dict[str, object] = {}
                result[key] = sender
                for sender_key, sender_value in value.items():
                    if sender_key in {"project", "session"}:
                        sender[sender_key] = sender_value
                        continue
                    copied = _copy_optional_json(sender_value)
                    if copied is _OMIT:
                        mark(("from", sender_key))
                    else:
                        sender[sender_key] = copied
                continue
            if key in _REQUIRED_MESSAGE_FIELDS or key in _KNOWN_OPTIONAL_MESSAGE_FIELDS:
                result[key] = value
                continue
            copied = _copy_optional_json(value)
            if copied is _OMIT:
                mark((key,))
            else:
                result[key] = copied

        envelope = {
            "status": "claimed",
            "untrusted": not is_trusted(message),
            "messages": [result],
        }
        optional = [
            ((key,), value)
            for key, value in result.items()
            if key not in _REQUIRED_MESSAGE_FIELDS
            and key not in _KNOWN_OPTIONAL_MESSAGE_FIELDS
            and key != "truncated_fields"
        ]
        sender = result.get("from")
        if isinstance(sender, dict):
            optional.extend(
                (("from", key), value)
                for key, value in sender.items()
                if key not in {"project", "session"}
            )
        optional.sort(key=lambda item: _json_size(item[1]), reverse=True)
        for path, _value in optional:
            if fits(envelope):
                return result
            parent = result if len(path) == 1 else sender
            assert isinstance(parent, dict)
            parent.pop(path[-1], None)
            mark(path)

        while not fits(envelope):
            strings = _message_strings(result)
            if not strings:
                raise RuntimeError("validated inbox message cannot fit the frame limit")
            non_origin = [item for item in strings if item[0] != ("origin",)]
            path, parent, key, value = max(
                non_origin or strings,
                key=lambda item: len(item[3].encode()),
            )
            parent[key], _ = _truncate_utf8(value, len(value.encode()) // 2)
            mark(path)
        return result

    def _page(
        self,
        fits: ResponseFits,
        key: str,
        available: list[dict[str, object]],
        offset: int,
        limit: int,
        *,
        extra_for_page: Callable[[list[dict[str, object]]], dict[str, object]]
        | None = None,
    ) -> dict[str, object]:
        def metadata(items: list[dict[str, object]]) -> dict[str, object]:
            return extra_for_page(items) if extra_for_page is not None else {}

        selected = available[offset : offset + limit]
        page: list[dict[str, object]] = []
        for item in selected:
            candidate = [*page, item]
            result = {**metadata(candidate), key: candidate, "next_offset": None}
            if not fits(result):
                break
            page = candidate
        while True:
            end = offset + len(page)
            result = {
                **metadata(page),
                key: page,
                "next_offset": end if end < len(available) else None,
                **({"truncated": True} if len(page) < len(selected) else {}),
            }
            if fits(result) or not page:
                return result
            page.pop()

    @staticmethod
    def _record(record: dict[str, object]) -> dict[str, object]:
        raw_provenance = record.get("provenance")
        provenance: dict[str, object] = {}
        provenance_truncated = False
        if isinstance(raw_provenance, dict):
            for key, value in raw_provenance.items():
                if key in _PROVENANCE_KEYS:
                    if isinstance(value, str):
                        value, truncated = _truncate_utf8(value, 4096)
                        if truncated:
                            provenance_truncated = True
                    provenance[key] = value
        result: dict[str, object] = {
            "version_id": record.get("version"),
            "timestamp": record.get("created_at"),
            "kind": record.get("kind"),
            "files_changed": list(record.get("files", [])),
            "provenance": provenance,
        }
        if provenance_truncated:
            result["provenance_truncated"] = True
        if "target_version" in record:
            result["target_version_id"] = record["target_version"]
        return result

    @staticmethod
    def _project_metadata(
        project: Project, linked: list[SessionMetadata], *, include_dates: bool = False
    ) -> dict[str, object]:
        last_activity = max([project.updated_at, *(item.updated_at for item in linked)])
        result: dict[str, object] = {
            "id": project.project_id,
            "name": project.name,
            "scope": project.scope,
            "roots": [project.canonical_integration_root]
            if project.canonical_integration_root is not None
            else [],
            "session_count": len(linked),
            "last_activity": last_activity,
        }
        if include_dates:
            result.update(created_at=project.created_at, updated_at=project.updated_at)
        return result

    def require_project(self, project_id: str) -> Project:
        try:
            return self.registry.show_project(project_id)
        except ProjectNotFoundError as exc:
            raise ProjectNotFound(project_id) from exc

    @staticmethod
    def _project_id(params: dict[str, Any]) -> str:
        value = params.get("project_id")
        if not isinstance(value, str) or not value:
            raise RequestValidationError("project_id must be a non-empty string")
        return value

    @staticmethod
    def _only(params: dict[str, Any], allowed: set[str]) -> None:
        unknown = set(params) - allowed
        if unknown:
            raise RequestValidationError(f"unknown parameter: {min(unknown)}")

    @staticmethod
    def _integer(
        params: dict[str, Any],
        name: str,
        default: int,
        *,
        minimum: int,
        maximum: int | None = None,
    ) -> int:
        value = params.get(name, default)
        if (
            type(value) is not int
            or value < minimum
            or (maximum is not None and value > maximum)
        ):
            raise RequestValidationError(f"{name} is out of range")
        return value


class EntryProjectViews:
    """Build bounded entry responses behind one negotiated serve seam."""

    def __init__(
        self,
        *,
        registry: ProjectRegistry,
        manager: SessionManager,
    ) -> None:
        self.registry = registry
        self.manager = manager

    def show(self, fits: ResponseFits, project: Project) -> dict[str, object]:
        sessions = self.manager.list_sessions_read_only()
        projection = self.registry.memory_transactions.read(project.project_id)
        if projection.format != 2:
            raise ProjectRegistryError("project uses legacy memory format")
        snapshot = projection.snapshot
        kinds = kind_views(snapshot.state)
        result: dict[str, object] = {
            "project": self._project_metadata(project, sessions),
            "memory": {
                "version_id": snapshot.version,
                "digest": snapshot.digest,
                "schema_version": snapshot.state.schema.version,
                "profile": snapshot.state.schema.profile,
                "kinds": kinds,
            },
        }
        while not fits(result):
            largest = max(kinds, key=lambda item: len(str(item["rendered"]).encode()))
            rendered = str(largest["rendered"])
            size = len(rendered.encode())
            if size == 0:
                raise RuntimeError("project metadata exceeds the protocol frame limit")
            largest["rendered"], _ = _truncate_utf8(rendered, size // 2)
            largest["rendered_truncated"] = True
        return result

    def memory_log(
        self,
        fits: ResponseFits,
        project: Project,
        params: dict[str, Any],
    ) -> dict[str, object]:
        ProjectRequests._only(
            params,
            {
                "project_id",
                "offset",
                "limit",
                "source_offset",
                "source_limit",
                "version_id",
                "entry_id",
            },
        )
        version = params.get("version_id")
        entry_id = params.get("entry_id")
        if entry_id is not None and (not isinstance(entry_id, str) or not entry_id):
            raise RequestValidationError("entry_id must be a non-empty string")
        if version is not None:
            return self._version(fits, project, params, version, entry_id)
        offset = ProjectRequests._integer(params, "offset", 0, minimum=0)
        limit = ProjectRequests._integer(
            params, "limit", DEFAULT_PAGE_LIMIT, minimum=1, maximum=MAX_PAGE_LIMIT
        )
        records = self.registry._entry_memory_log(
            project.project_id, entry_id=entry_id, limit=10_000
        )
        return self._page(fits, "versions", records, offset, limit)

    def _version(
        self,
        fits: ResponseFits,
        project: Project,
        params: dict[str, Any],
        version: object,
        entry_id: object,
    ) -> dict[str, object]:
        if not isinstance(version, str) or not version:
            raise RequestValidationError("version_id must be a non-empty string")
        offset = ProjectRequests._integer(params, "offset", 0, minimum=0)
        limit = ProjectRequests._integer(
            params,
            "limit",
            DEFAULT_VERSION_ENTRY_LIMIT,
            minimum=1,
            maximum=MAX_VERSION_ENTRY_LIMIT,
        )
        source_offset = ProjectRequests._integer(params, "source_offset", 0, minimum=0)
        source_limit = ProjectRequests._integer(
            params,
            "source_limit",
            DEFAULT_VERSION_SOURCE_LIMIT,
            minimum=1,
            maximum=MAX_VERSION_SOURCE_LIMIT,
        )
        record, before, after = self.registry._entry_memory_version(
            project.project_id, version
        )
        touched = {
            item
            for operation in record["operations"]
            for item in (
                *operation.get("target_ids", []),
                *operation.get("result_ids", []),
            )
        }
        if entry_id is not None and entry_id not in touched:
            raise RequestValidationError(
                f"memory version does not touch entry: {entry_id}"
            )
        if isinstance(entry_id, str):
            touched = {entry_id}
        before_entries, before_count, before_next = self._entries(
            before.entries, touched, offset, limit, source_offset, source_limit
        )
        after_entries, after_count, after_next = self._entries(
            after.entries, touched, offset, limit, source_offset, source_limit
        )
        before_text = "\n".join(render_all_kinds(before).values())
        after_text = "\n".join(render_all_kinds(after).values())
        diff = "".join(
            difflib.unified_diff(
                before_text.splitlines(keepends=True),
                after_text.splitlines(keepends=True),
                fromfile=f"memory@{version}:before",
                tofile=f"memory@{version}",
            )
        )
        diff, truncated = _truncate_utf8(diff, MAX_DIFF_BYTES)
        result = {
            "version": {
                **record,
                "before_entries": before_entries,
                "before_entries_count": before_count,
                "before_entries_offset": offset,
                "before_entries_next_offset": before_next,
                "after_entries": after_entries,
                "after_entries_count": after_count,
                "after_entries_offset": offset,
                "after_entries_next_offset": after_next,
                "diff": diff,
                "diff_truncated": truncated,
            }
        }
        self._fit_version(fits, result)
        return result

    @staticmethod
    def _entries(
        entries: dict[str, object],
        touched: set[str],
        offset: int,
        limit: int,
        source_offset: int,
        source_limit: int,
    ) -> tuple[list[dict[str, object]], int, int | None]:
        available = [
            entry
            for key in sorted(touched)
            if isinstance((entry := entries.get(key)), MemoryEntry)
        ]
        selected: list[dict[str, object]] = []
        for entry in available[offset : offset + limit]:
            value = entry_value(entry)
            sources = value["sources"]
            assert isinstance(sources, list)
            value["sources_count"] = len(sources)
            value["sources"] = sources[source_offset : source_offset + source_limit]
            source_end = source_offset + len(value["sources"])
            value["sources_offset"] = source_offset
            value["sources_next_offset"] = (
                source_end if source_end < len(sources) else None
            )
            selected.append(value)
        end = offset + len(selected)
        return selected, len(available), end if end < len(available) else None

    def _fit_version(self, fits: ResponseFits, result: dict[str, object]) -> None:
        detail = result["version"]
        assert isinstance(detail, dict)
        while not fits(result):
            if detail["diff"]:
                value = str(detail["diff"])
                detail["diff"], _ = _truncate_utf8(value, len(value.encode()) // 2)
                detail["diff_truncated"] = True
                continue
            entries = [*detail["before_entries"], *detail["after_entries"]]
            with_sources = [entry for entry in entries if entry.get("sources")]
            if with_sources:
                largest = max(
                    with_sources,
                    key=lambda item: len(fast_json.dumps_bytes(item["sources"])),
                )
                sources = largest["sources"]
                assert isinstance(sources, list)
                sources.pop()
                largest["sources_next_offset"] = (
                    int(largest["sources_offset"]) + len(sources)
                )
                continue
            texts = [entry for entry in entries if entry.get("text")]
            if texts:
                largest = max(texts, key=lambda item: len(str(item["text"]).encode()))
                text = str(largest["text"])
                largest["text"], _ = _truncate_utf8(
                    text, len(text.encode()) // 2
                )
                largest["text_truncated"] = True
                continue
            removed = False
            for key in ("after_entries", "before_entries"):
                values = detail[key]
                assert isinstance(values, list)
                if values:
                    values.pop()
                    detail[f"{key}_next_offset"] = int(detail[f"{key}_offset"]) + len(
                        values
                    )
                    removed = True
                    break
            if not removed:
                raise RuntimeError("memory version metadata exceeds the frame limit")

    def _page(
        self,
        fits: ResponseFits,
        key: str,
        available: list[dict[str, object]],
        offset: int,
        limit: int,
    ) -> dict[str, object]:
        selected = available[offset : offset + limit]
        page: list[dict[str, object]] = []
        for item in selected:
            candidate = [*page, item]
            result = {key: candidate, "next_offset": None}
            if not fits(result):
                break
            page = candidate
        while True:
            end = offset + len(page)
            result = {
                key: page,
                "next_offset": end if end < len(available) else None,
                **({"truncated": True} if len(page) < len(selected) else {}),
            }
            if fits(result) or not page:
                return result
            page.pop()

    @staticmethod
    def _project_metadata(project: Project, sessions: list[Any]) -> dict[str, object]:
        linked = [item for item in sessions if item.project_id == project.project_id]
        return {
            "id": project.project_id,
            "name": project.name,
            "scope": project.scope,
            "roots": [project.canonical_integration_root]
            if project.canonical_integration_root is not None
            else [],
            "session_count": len(linked),
            "last_activity": max(
                [project.updated_at, *(item.updated_at for item in linked)]
            ),
            "created_at": project.created_at,
            "updated_at": project.updated_at,
        }


def _copy_optional_json(value: object) -> object:
    """Copy bounded JSON metadata without recursive traversal."""
    if not isinstance(value, (dict, list)):
        return value
    root: dict[str, object] | list[object] = {} if isinstance(value, dict) else []
    stack: list[
        tuple[dict[str, Any] | list[Any], dict[str, object] | list[object], int]
    ] = [(value, root, 0)]
    seen = {id(value)}
    nodes = 0
    while stack:
        source, target, depth = stack.pop()
        items = source.items() if isinstance(source, dict) else enumerate(source)
        for key, child in items:
            nodes += 1
            if nodes > _MAX_OPTIONAL_NODES:
                return _OMIT
            if isinstance(child, (dict, list)):
                if depth + 1 > _MAX_OPTIONAL_DEPTH or id(child) in seen:
                    return _OMIT
                seen.add(id(child))
                copied: dict[str, object] | list[object]
                copied = {} if isinstance(child, dict) else []
                if isinstance(target, dict):
                    target[key] = copied
                else:
                    target.append(copied)
                stack.append((child, copied, depth + 1))
            elif isinstance(target, dict):
                target[key] = child
            else:
                target.append(child)
    return root


def _json_size(value: object) -> int:
    return len(fast_json.dumps_bytes(value))


def _field_path(path: tuple[str | int, ...]) -> str:
    parts: list[str] = []
    for item in path:
        if isinstance(item, int):
            parts[-1] += f"[{item}]"
        else:
            parts.append(item)
    return ".".join(parts)


def _message_strings(
    value: object,
    path: tuple[str | int, ...] = (),
) -> list[
    tuple[
        tuple[str | int, ...],
        dict[str, object] | list[object],
        str | int,
        str,
    ]
]:
    strings = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "truncated_fields":
                continue
            child_path = (*path, key)
            if isinstance(child, str) and child:
                strings.append((child_path, value, key, child))
            else:
                strings.extend(_message_strings(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_path = (*path, index)
            if isinstance(child, str) and child:
                strings.append((child_path, value, index, child))
            else:
                strings.extend(_message_strings(child, child_path))
    return strings


def project_request_error(
    error: Exception,
) -> tuple[ErrorDescriptor, str, dict[str, object] | None]:
    """Map project request and storage errors to safe protocol fields."""
    if isinstance(error, ProjectNotFound):
        return (
            ErrorDescriptor.PROJECT_NOT_FOUND,
            str(error),
            {"project_id": error.project_id},
        )
    if isinstance(error, RequestValidationError):
        return ErrorDescriptor.INVALID_PARAMS, str(error), None
    if isinstance(error, (ProjectRegistryBusyError, InboxBusyError)):
        return (
            ErrorDescriptor.PROJECT_REGISTRY_BUSY,
            str(error),
            {"retryable": error.retryable},
        )
    if isinstance(error, UnsupportedMemoryFormatError):
        return ErrorDescriptor.INTERNAL_ERROR, str(error), None
    return (
        ErrorDescriptor.INTERNAL_ERROR,
        "project storage is invalid or unavailable",
        None,
    )


def _truncate_utf8(value: str, maximum: int) -> tuple[str, bool]:
    if len(value) * 4 <= maximum or (len(value) <= maximum and value.isascii()):
        return value, False
    payload = value.encode("utf-8")
    if len(payload) <= maximum:
        return value, False
    return payload[:maximum].decode("utf-8", errors="ignore"), True


__all__ = [
    "PROJECT_REQUEST_EXCEPTIONS",
    "ProjectRequests",
    "project_request_error",
]
