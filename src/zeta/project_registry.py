"""Hardened, identity-only project registry.

This module deliberately contains no session or execution concepts.  Records are
small JSON documents stored below ``~/.zeta/projects`` and are published only
while holding the registry lock.
"""

from __future__ import annotations

import ctypes
import datetime as _dt
import errno
import hashlib
import json
import os
import re
import secrets
import stat
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import project_schema
from .core.session_files import (
    SessionError,
    SessionFileTooLarge,
    atomic_publish_file,
    read_session_file,
    reference_publication,
    write_session_file_if_absent,
)
from .locking import format_lock
from .locking._lease_release import release_later
from .memory.transaction import MemoryTransactions
from .project_context.projection import (
    ProjectContextProjectionMixin,
)
from .project_errors import (
    ProjectNotFoundError,
    ProjectRegistryBusyError,
    ProjectRegistryError,
)
from .project_locking import ProjectLockingMixin
from .project_memory_history import ProjectMemoryHistoryMixin
from .project_schema import (
    ID_HEX_LENGTH,
    ID_PREFIX,
    MAX_MEMORY_FILE_SIZE,
    MAX_RECORD_SIZE,
    MAX_SCOPE_LENGTH,
    SCHEMA_VERSION,
    decode_legacy_memory,
    validate_project_name,
    validate_project_record,
    validate_project_root,
    validate_project_text,
)
from .storage_format import (
    WriterLease,
    mapping_mutations,
    open_writer,
    reject_unknown_keys,
    require_closed_variant,
)

MAX_NAME_LENGTH = project_schema.MAX_NAME_LENGTH
MAX_PROJECTS = project_schema.MAX_PROJECTS
MAX_SESSION_REFERENCE_SIZE = 4096
MAX_SESSION_REFERENCES = 10_000
MAX_CREATE_RETRIES = 32
_PROJECT_ID = project_schema.PROJECT_ID_PATTERN
_SESSION_ID = re.compile(r"[0-9a-f]{32}\Z")
_CHILD_SESSION_ID = re.compile(r"([0-9a-f]{32})(?::[1-9][0-9]*)+\Z")


def _is_represented_child_record(
    record: Mapping[str, object], root_ids: set[str]
) -> bool:
    if record.get("role") != "worker":
        return False
    session_id = record.get("session_id")
    parent_session_id = record.get("parent_session_id")
    if not isinstance(session_id, str) or not isinstance(parent_session_id, str):
        return False
    match = _CHILD_SESSION_ID.fullmatch(session_id)
    if match is None or match.group(1) not in root_ids:
        return False
    return parent_session_id == session_id.rpartition(":")[0]
@dataclass(frozen=True)
class Project:
    project_id: str
    name: str
    scope: str
    created_at: str
    updated_at: str
    canonical_integration_root: str | None
    repo_agents: str = "include"

    def to_dict(self) -> dict[str, object]:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "scope": self.scope,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "canonical_integration_root": self.canonical_integration_root,
            "repo_agents": self.repo_agents,
        }


def most_specific_containing(projects: Iterable[Project], path: Path) -> Project | None:
    """Return the project with the longest canonical root that contains path."""
    return max(
        (
            project
            for project in projects
            if project.canonical_integration_root is not None
            and path.is_relative_to(project.canonical_integration_root)
        ),
        key=lambda project: len(project.canonical_integration_root or ""),
        default=None,
    )


def _now() -> str:
    return (
        _dt.datetime.now(_dt.UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _validate_text(
    value: object,
    field: str,
    maximum: int,
    *,
    nonempty: bool = True,
    allow_surrogates: bool = False,
) -> str:
    if not isinstance(value, str) or (nonempty and not value) or len(value) > maximum:
        raise ProjectRegistryError(
            f"{field} must be a non-empty string of at most {maximum} characters"
        )
    if "\x00" in value or any(
        ord(char) < 32 or (not allow_surrogates and 0xD800 <= ord(char) <= 0xDFFF)
        for char in value
    ):
        raise ProjectRegistryError(f"{field} contains an invalid character")
    return value


def _validate_timestamp(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ProjectRegistryError(f"invalid {field}")
    try:
        parsed = _dt.datetime.fromisoformat(value)
    except ValueError as exc:
        raise ProjectRegistryError(f"invalid {field}") from exc
    if (
        parsed.tzinfo != _dt.UTC
        or parsed.isoformat(timespec="microseconds").replace("+00:00", "Z") != value
    ):
        raise ProjectRegistryError(f"invalid {field}")
    return value


def _validate_id(value: object, pattern: re.Pattern[str], field: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ProjectRegistryError(f"invalid {field}")
    return value


def _validate_root(value: object) -> str | None:
    if isinstance(value, Path):
        value = str(value)
    try:
        return validate_project_root(value)
    except ValueError as exc:
        raise ProjectRegistryError(str(exc)) from exc


def _new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(ID_HEX_LENGTH // 2)


def _rename_without_replacement(root_fd: int, staging: str, final: str) -> None:
    """Atomically rename a directory only if its destination is absent."""
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, "renameatx_np"):
        renameatx_np = libc.renameatx_np
        renameatx_np.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameatx_np.restype = ctypes.c_int
        result = renameatx_np(
            root_fd,
            os.fsencode(staging),
            root_fd,
            os.fsencode(final),
            0x00000004,  # RENAME_EXCL on Darwin
        )
    elif hasattr(libc, "renameat2"):
        renameat2 = libc.renameat2
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        result = renameat2(
            root_fd,
            os.fsencode(staging),
            root_fd,
            os.fsencode(final),
            0x1,  # RENAME_NOREPLACE on Linux
        )
    else:
        try:
            os.stat(final, dir_fd=root_fd, follow_symlinks=False)
        except FileNotFoundError:
            return os.rename(staging, final, src_dir_fd=root_fd, dst_dir_fd=root_fd)
        raise FileExistsError(final)
    if result != 0:
        error = ctypes.get_errno()
        if error == 0:
            error = errno.EIO
        raise OSError(error, os.strerror(error), final)


def resolve_project_ref(registry: ProjectRegistry, text: str) -> str | None:
    """Return the canonical id for one exact project name or id."""

    try:
        return registry.show_project(project_id=text).project_id
    except ProjectNotFoundError:
        try:
            return registry.show_project(name=text).project_id
        except ProjectNotFoundError:
            return None


def _retained_session_links(existing, remove_ids, charge):
    retained = []
    for record in existing:
        charge()
        if (
            record["session_id"] not in remove_ids
            and record.get("parent_session_id") not in remove_ids
        ):
            retained.append(record)
    return retained


class ProjectRegistry(
    ProjectLockingMixin, ProjectContextProjectionMixin, ProjectMemoryHistoryMixin
):
    """A local registry whose root can be overridden for tests."""

    _read_epoch: int | None = None

    def __init__(
        self,
        root: Path | str | None = None,
        *,
        _storage_lease: WriterLease | None = None,
    ):
        self.root = (
            Path(root).expanduser()
            if root is not None
            else Path.home() / ".zeta" / "projects"
        )
        self.memory_transactions = MemoryTransactions(self)
        if _storage_lease is None:
            with format_lock():
                self._storage_lease = open_writer(self.root.parent)
            self._release_storage_lease = weakref.finalize(
                self, release_later, self._storage_lease.close
            )
        else:
            self._storage_lease = _storage_lease

    @classmethod
    def for_state_read(cls, root: Path, observed_epoch: int) -> ProjectRegistry:
        """Use the owner decoders without opening a writer lease or any lock."""
        registry = cls.__new__(cls)
        registry.root = root
        registry.memory_transactions = MemoryTransactions(registry)
        registry._read_epoch = observed_epoch
        return registry

    @property
    def writer_root(self) -> Path:
        """Identify the writer root by its canonical home without following the root itself."""
        return self._storage_lease.home / self.root.name

    @property
    def observed_storage_epoch(self) -> int:
        """The stored-format epoch observed when this registry opened its lease."""
        if self._read_epoch is not None:
            return self._read_epoch
        return self._storage_lease.observed_epoch

    @contextmanager
    def state_project_fd(self, project_id: str) -> Iterator[int]:
        """Open an existing validated project without the identity or domain locks."""
        root_fd, _ = self._open_root()
        try:
            fd = self._validated_project_fd(root_fd, project_id)
            try:
                yield fd
            finally:
                os.close(fd)
        finally:
            os.close(root_fd)

    def _read_unlocked[T](self, operation: Callable[[int], list[T]]) -> list[T]:
        """Run one read on the root without the identity lock. Safe because every
        project directory and project.json is published whole by a rename."""
        try:
            root_fd, _ = self._open_root()
        except ProjectNotFoundError:
            return []
        try:
            return operation(root_fd)
        finally:
            os.close(root_fd)

    def state_projects_read_only(self) -> list[tuple[Project, int]]:
        """Read project records and count links without touching transcripts."""

        def read(root_fd: int) -> list[tuple[Project, int]]:
            rows = []
            for project in self._list_locked(root_fd):
                fd = self._project_dir(root_fd, project.project_id)
                try:
                    links = self._read_session_records(fd, repair_torn_final=False)
                    rows.append((project, len(links)))
                finally:
                    os.close(fd)
            return rows

        return self._read_unlocked(read)

    def list_projects_read_only(self) -> list[Project]:
        """Validated project records, so a busy registry does not block a read."""
        return self._read_unlocked(self._list_locked)

    def select_project_read_only(
        self, reference: str | None = None, *, directory: str | Path | None = None
    ) -> Project:
        """Select like ``show_project`` or ``find_for_directory`` without a lease or lock.

        An explicit reference matches an exact id first, then one exact name; without
        one, the most specific project containing ``directory`` wins.
        """
        projects = self.list_projects_read_only()
        if reference is None:
            assert directory is not None
            found = most_specific_containing(projects, Path(directory).expanduser().resolve())
            if found is None:
                raise ProjectNotFoundError(
                    "current directory is not associated with a project; use --project"
                )
            return found
        for candidates in (
            [p for p in projects if p.project_id == reference],
            [p for p in projects if p.name == reference],
        ):
            if len(candidates) == 1:
                return candidates[0]
        raise ProjectNotFoundError("project not found or ambiguous")

    def state_project_paths(self) -> tuple[Path, ...]:
        return tuple(path for path in sorted(self.root.glob("p_*")) if _PROJECT_ID.fullmatch(path.name))

    def _ensure_root(self) -> None:
        created = False
        try:
            existing = self.root.lstat()
        except FileNotFoundError:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            existing = self.root.lstat()
            created = True
        if not stat.S_ISDIR(existing.st_mode) or stat.S_ISLNK(existing.st_mode):
            raise ProjectRegistryError("projects registry root is not a directory")
        if not created and stat.S_IMODE(existing.st_mode) & 0o077:
            raise ProjectRegistryError("projects registry root has unsafe permissions")

    @staticmethod
    def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in pairs:
            if key in value:
                raise ProjectRegistryError("duplicate JSON object key")
            value[key] = item
        return value

    @staticmethod
    def _read_fd(directory_fd: int, name: str) -> dict[str, object]:
        def check_private(info: os.stat_result) -> None:
            if stat.S_IMODE(info.st_mode) & 0o077:
                raise ProjectRegistryError(
                    f"project record {name} is not a private regular file"
                )

        try:
            data = read_session_file(directory_fd, name, limit=MAX_RECORD_SIZE, check=check_private)
        except SessionFileTooLarge as exc:
            raise ProjectRegistryError(f"project record {name} is too large") from exc
        except (OSError, SessionError) as exc:
            raise ProjectRegistryError(f"cannot read project record {name}") from exc
        try:
            decoder = json.JSONDecoder(object_pairs_hook=ProjectRegistry._unique_object)
            text = data.decode("utf-8")
            value, end = decoder.raw_decode(text)
            if text[end:].strip():
                raise ProjectRegistryError(f"malformed project record {name}")
        except ProjectRegistryError:
            raise
        except (
            ValueError,
            RecursionError,
        ) as exc:
            raise ProjectRegistryError(f"malformed project record {name}") from exc
        if not isinstance(value, dict):
            raise ProjectRegistryError(f"malformed project record {name}")
        return value

    @staticmethod
    def _publish(
        lease: WriterLease,
        directory_fd: int,
        name: str,
        value: dict[str, object],
    ) -> None:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        if len(encoded) + 1 > MAX_RECORD_SIZE:
            raise ProjectRegistryError(f"project record {name} is too large")
        lease.publish_json(
            directory_fd,
            name,
            mapping_mutations(value),
            lambda fd, filename, data: atomic_publish_file(
                fd, filename, data, sync_directory=True
            ),
        )

    @staticmethod
    def _publish_directory(root_fd: int, staging: str, final: str) -> None:
        _rename_without_replacement(root_fd, staging, final)
        os.fsync(root_fd)

    def _project_dir(
        self, root_fd: int, project_id: str, *, create: bool = False
    ) -> int:
        _validate_id(project_id, _PROJECT_ID, "project_id")
        if create:
            try:
                os.mkdir(project_id, 0o700, dir_fd=root_fd)
            except FileExistsError as exc:
                raise ProjectRegistryError(
                    f"project {project_id} already exists"
                ) from exc
        try:
            fd = os.open(
                project_id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd
            )
        except OSError as exc:
            raise ProjectRegistryError(f"project {project_id} not found") from exc
        info = os.fstat(fd)
        if stat.S_IMODE(info.st_mode) & 0o077 or info.st_nlink < 1:
            os.close(fd)
            raise ProjectRegistryError("project directory has unsafe permissions")
        return fd

    @staticmethod
    def _decode(value: dict[str, object], expected_id: str | None = None) -> Project:
        try:
            require_closed_variant(
                "project.schema_version", value.get("schema_version")
            )
            fields = validate_project_record(value, expected_id)
            require_closed_variant("project.repo_agents", fields[-1])
        except ValueError as exc:
            raise ProjectRegistryError(str(exc)) from exc
        return Project(*fields)

    @staticmethod
    def _encode(project: Project) -> dict[str, object]:
        result = project.to_dict()
        result["schema_version"] = SCHEMA_VERSION
        return result

    def create_project(
        self,
        name: str,
        scope: str,
        canonical_integration_root: str | None = None,
        *,
        memory_profile: str | None = None,
    ) -> Project:
        try:
            name = validate_project_name(name)
            scope = validate_project_text(scope, "scope", MAX_SCOPE_LENGTH)
        except ValueError as exc:
            raise ProjectRegistryError(str(exc)) from exc
        canonical_integration_root = _validate_root(canonical_integration_root)
        if memory_profile is not None:
            self._ensure_entry_memory_capabilities()
        with self._identity_write(operation="create_project") as root_fd:
            projects = self._list_locked(root_fd)
            if len(projects) >= MAX_PROJECTS:
                raise ProjectRegistryError("project limit exceeded")
            if any(project.name == name for project in projects):
                raise ProjectRegistryError("project name already exists")
            if canonical_integration_root is not None and any(
                project.canonical_integration_root == canonical_integration_root
                for project in projects
            ):
                raise ProjectRegistryError("canonical integration root already exists")
            now = _now()
            for _ in range(MAX_CREATE_RETRIES):
                project = Project(
                    _new_id(ID_PREFIX),
                    name,
                    scope,
                    now,
                    now,
                    canonical_integration_root,
                )
                staging = f".staging-{project.project_id}-{uuid.uuid4().hex}"
                try:
                    os.mkdir(staging, 0o700, dir_fd=root_fd)
                except FileExistsError:
                    continue
                directory_fd = os.open(
                    staging,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=root_fd,
                )
                try:
                    self._publish(
                        self._writer_lease(),
                        directory_fd,
                        "project.json",
                        self._encode(project),
                    )
                    os.mkdir("inbox", 0o700, dir_fd=directory_fd)
                    inbox_fd = os.open(
                        "inbox",
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=directory_fd,
                    )
                    try:
                        inbox_lock_fd = self._open_named_lock(inbox_fd, ".lock")
                        os.close(inbox_lock_fd)
                        os.fsync(inbox_fd)
                    finally:
                        os.close(inbox_fd)
                    os.mkdir("memory", 0o700, dir_fd=directory_fd)
                    memory_fd = os.open(
                        "memory",
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=directory_fd,
                    )
                    try:
                        for filename, heading in (
                            ("brief.md", "# Brief\n"),
                            ("state.md", "# Current state\n"),
                            ("backlog.md", "# Backlog\n"),
                            ("changelog.md", "# Changelog\n"),
                            ("decisions.md", "# Decisions\n"),
                        ):
                            fd = os.open(
                                filename,
                                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                0o600,
                                dir_fd=memory_fd,
                            )
                            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                                stream.write(heading)
                                stream.flush()
                                os.fsync(stream.fileno())
                        os.fsync(memory_fd)
                    finally:
                        os.close(memory_fd)
                    if memory_profile is not None:
                        self._activate_entry_memory_locked(
                            directory_fd, project.project_id, memory_profile
                        )
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
                try:
                    self._publish_directory(root_fd, staging, project.project_id)
                except FileExistsError:
                    try:
                        cleanup_fd = os.open(
                            staging,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=root_fd,
                        )
                        try:
                            os.unlink("project.json", dir_fd=cleanup_fd)
                        finally:
                            os.close(cleanup_fd)
                    except OSError:
                        pass
                    try:
                        os.rmdir(staging, dir_fd=root_fd)
                    except OSError:
                        pass
                    continue
                return project
            raise ProjectRegistryError("could not allocate a unique project ID")

    def _list_locked(self, root_fd: int) -> list[Project]:
        project_names = [
            name for name in os.listdir(root_fd) if _PROJECT_ID.fullmatch(name)
        ]
        if len(project_names) > MAX_PROJECTS:
            raise ProjectRegistryError("project limit exceeded")
        projects = []
        for name in project_names:
            directory_fd = self._project_dir(root_fd, name)
            try:
                try:
                    record = self._read_fd(directory_fd, "project.json")
                except ProjectRegistryError as exc:
                    if isinstance(exc.__cause__, FileNotFoundError):
                        # A directory visible after a crash is not a published record.
                        continue
                    raise
                projects.append(self._decode(record, name))
            finally:
                os.close(directory_fd)
        return sorted(projects, key=lambda project: (project.name, project.project_id))

    def list_projects(self) -> list[Project]:
        try:
            return self._identity_read(self._list_locked)
        except ProjectNotFoundError:
            return []

    def show_project(
        self, project_id: str | None = None, *, name: str | None = None
    ) -> Project:
        def read(root_fd: int) -> Project:
            projects = self._list_locked(root_fd)
            matches = [
                p
                for p in projects
                if (project_id is not None and p.project_id == project_id)
                or (name is not None and p.name == name)
            ]
            if len(matches) != 1:
                raise ProjectNotFoundError("project not found or ambiguous")
            return matches[0]

        return self._identity_read(read)

    def find_or_create_for_directory(
        self, directory: str | Path, *, name: str | None = None, scope: str = "git"
    ) -> Project:
        """Find the project for a repository root, creating it safely if absent."""
        return self.ensure_project_for_directory(directory, name=name, scope=scope)[0]

    def ensure_project_for_directory(
        self, directory: str | Path, *, name: str | None = None, scope: str = "git"
    ) -> tuple[Project, bool]:
        """Return the project containing directory and whether this call created it.

        Creation races are resolved by re-reading the registry after another
        process publishes the same canonical root. A busy registry lock raises
        ``ProjectRegistryBusyError`` instead of trying another name.
        """
        path = Path(directory).expanduser().resolve()
        existing = self.find_for_directory(path)
        if existing is not None:
            return existing, False
        base_name = name or path.name
        try:
            return self.create_project(base_name, scope, path, memory_profile="zeta"), True
        except ProjectRegistryBusyError:
            raise
        except ProjectRegistryError:
            existing = self.find_for_directory(path)
            if existing is not None:
                return existing, False
            # Name allocation is retried under create_project's registry lock;
            # the canonical root check still makes concurrent callers converge.
            parent_name = path.parent.name or "repo"
            candidates = [
                f"{base_name}-{parent_name}",
                f"{base_name}-{hashlib.sha256(str(path).encode()).hexdigest()[:8]}",
            ]
            for candidate in candidates:
                try:
                    return self.create_project(
                        candidate, scope, path, memory_profile="zeta"
                    ), True
                except ProjectRegistryBusyError:
                    raise
                except ProjectRegistryError:
                    existing = self.find_for_directory(path)
                    if existing is not None:
                        return existing, False
            raise

    def find_for_directory(self, directory: str | Path) -> Project | None:
        """Return the most-specific project whose canonical root contains directory."""
        return most_specific_containing(
            self.list_projects(), Path(directory).expanduser().resolve()
        )

    def _memory_fd(self, directory_fd: int) -> int:
        try:
            memory_fd = os.open(
                "memory",
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
        except OSError as exc:
            raise ProjectRegistryError(
                "project memory directory is unavailable"
            ) from exc
        info = os.fstat(memory_fd)
        if stat.S_IMODE(info.st_mode) & 0o077 or info.st_nlink < 1:
            os.close(memory_fd)
            raise ProjectRegistryError("project memory directory is unsafe")
        return memory_fd

    @staticmethod
    def _read_memory_file(memory_fd: int, name: str) -> str:
        try:
            fd = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=memory_fd
            )
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ProjectRegistryError(
                f"project memory file {name} is unreadable"
            ) from exc
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) & 0o077
            ):
                raise ProjectRegistryError(f"project memory file {name} is unsafe")
            if info.st_size > MAX_MEMORY_FILE_SIZE:
                raise ProjectRegistryError(f"project memory file {name} is too large")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, min(16 * 1024, MAX_MEMORY_FILE_SIZE - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_MEMORY_FILE_SIZE:
                    raise ProjectRegistryError(
                        f"project memory file {name} is too large"
                    )
                chunks.append(chunk)
            try:
                return decode_legacy_memory(b"".join(chunks), name)
            except ValueError as exc:
                raise ProjectRegistryError(str(exc)) from exc
        except OSError as exc:
            raise ProjectRegistryError(
                f"project memory file {name} is unreadable"
            ) from exc
        finally:
            os.close(fd)

    def load_memory(
        self, project_id: str, *, byte_cap: int = 64 * 1024
    ) -> list[tuple[str, str]]:
        """Load bounded project memory; malformed legacy files are rejected."""
        if type(byte_cap) is not int or byte_cap < 0 or byte_cap > MAX_RECORD_SIZE:
            raise ProjectRegistryError("invalid memory byte cap")
        return self._load_memory_view(project_id, byte_cap)

    def update_memory(
        self, project_id: str, updates: dict[str, str]
    ) -> list[tuple[str, str]]:
        """Replace exactly one standard memory file under the registry lock."""
        allowed = {"brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md"}
        if len(updates) != 1 or set(updates) - allowed:
            raise ProjectRegistryError(
                "each memory update must replace exactly one standard memory file"
            )
        for name, content in updates.items():
            if (
                not isinstance(content, str)
                or len(content.encode("utf-8")) > MAX_MEMORY_FILE_SIZE
            ):
                raise ProjectRegistryError(
                    f"memory file {name} is too large or not text"
                )
            if "\x00" in content:
                raise ProjectRegistryError(
                    f"memory file {name} contains a NUL character"
                )
        return self._replace_memory(project_id, updates)

    @staticmethod
    def _decode_session_link(value: object) -> dict[str, object]:
        if not isinstance(value, dict):
            raise ProjectRegistryError("malformed project session reference")
        try:
            reject_unknown_keys(value, "project_session_reference")
        except ValueError as exc:
            raise ProjectRegistryError("malformed project session reference") from exc
        _validate_text(value["session_id"], "session_id", 128, allow_surrogates=True)
        path = _validate_text(
            value["transcript_path"], "transcript_path", MAX_SCOPE_LENGTH
        )
        if len(path.encode("utf-8")) > MAX_SESSION_REFERENCE_SIZE:
            raise ProjectRegistryError("project session reference is too large")
        role = _validate_text(value["role"], "role", 64)
        try:
            require_closed_variant("project.session_role", role)
        except ValueError as exc:
            raise ProjectRegistryError("invalid project session role") from exc
        parent = value["parent_session_id"]
        if parent is not None:
            _validate_text(parent, "parent_session_id", 128, allow_surrogates=True)
        recorded = _validate_timestamp(value["recorded_at"], "recorded_at")
        return {
            "session_id": value["session_id"],
            "transcript_path": path,
            "role": role,
            "parent_session_id": parent,
            "recorded_at": recorded,
        }

    @staticmethod
    @contextmanager
    def _open_session_records(
        directory_fd: int, *, repair_torn_final: bool
    ) -> Iterator[int | None]:
        """Open and validate the bounded JSONL reference file."""
        maximum = MAX_SESSION_REFERENCES * MAX_SESSION_REFERENCE_SIZE
        try:
            fd = os.open(
                "sessions.jsonl",
                (os.O_RDWR if repair_torn_final else os.O_RDONLY)
                | os.O_NOFOLLOW
                | os.O_NONBLOCK,
                dir_fd=directory_fd,
            )
        except FileNotFoundError:
            yield None
            return
        except OSError as exc:
            # O_NOFOLLOW turns a symlinked reference into ELOOP; keep the
            # public contract that unsafe references raise a registry error
            # rather than leaking a raw OSError to callers.
            raise ProjectRegistryError(
                "project session references are unreadable"
            ) from exc
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) & 0o077
            ):
                raise ProjectRegistryError("project session references are unsafe")
            if info.st_size > maximum:
                raise ProjectRegistryError(
                    "project session references exceed the limit"
                )
            yield fd
        except OSError as exc:
            raise ProjectRegistryError(
                "project session references are unreadable"
            ) from exc
        finally:
            os.close(fd)

    @staticmethod
    def _iter_session_record_lines(
        fd: int, *, repair_torn_final: bool, allow_overflow: bool = False
    ) -> Iterator[bytes]:
        """Yield bounded complete JSONL records and optionally remove a torn tail."""
        maximum = MAX_SESSION_REFERENCES * MAX_SESSION_REFERENCE_SIZE
        line_limit = None if allow_overflow else MAX_SESSION_REFERENCES
        pending = bytearray()
        total = 0
        line_count = 0
        try:
            while total <= maximum:
                data = os.read(fd, min(64 * 1024, maximum + 1 - total))
                if not data:
                    break
                total += len(data)
                pending.extend(data)
                while True:
                    try:
                        position = pending.index(10)
                    except ValueError:
                        if len(pending) > MAX_SESSION_REFERENCE_SIZE:
                            raise ProjectRegistryError(
                                "project session reference is too large"
                            )
                        break
                    if position > MAX_SESSION_REFERENCE_SIZE:
                        raise ProjectRegistryError(
                            "project session reference is too large"
                        )
                    line_count += 1
                    if line_limit is not None and line_count > line_limit:
                        raise ProjectRegistryError(
                            "project session references exceed the limit"
                        )
                    yield bytes(pending[:position])
                    del pending[: position + 1]
            if total > maximum:
                raise ProjectRegistryError(
                    "project session references exceed the limit"
                )
            if pending and repair_torn_final:
                os.ftruncate(fd, total - len(pending))
        except OSError as exc:
            raise ProjectRegistryError(
                "project session references are unreadable"
            ) from exc

    @classmethod
    def _decode_session_record_line(cls, line: bytes) -> dict[str, object]:
        if len(line) > MAX_SESSION_REFERENCE_SIZE:
            raise ProjectRegistryError("project session reference is too large")
        try:
            return cls._decode_session_link(json.loads(line.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, KeyError) as exc:
            raise ProjectRegistryError("malformed project session reference") from exc

    @classmethod
    def _session_record_matches(
        cls, fd: int, expected: Mapping[str, object]
    ) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        session_id = str(expected["session_id"])
        session_id_field = b'"session_id": ' + json.dumps(session_id).encode("utf-8")
        business = {
            key: value
            for key, value in expected.items()
            if key not in {"project_id", "recorded_at"}
        }
        matched = False
        for line in cls._iter_session_record_lines(
            fd, repair_torn_final=True, allow_overflow=True
        ):
            if session_id_field not in line:
                continue
            candidate = cls._decode_session_record_line(line)
            candidate_business = {
                key: value for key, value in candidate.items() if key != "recorded_at"
            }
            matched = matched or candidate_business == business
        return matched

    @classmethod
    def _read_session_records(
        cls,
        directory_fd: int,
        *,
        repair_torn_final: bool,
        allow_overflow: bool = False,
    ) -> list[dict[str, object]]:
        """Read the bounded JSONL reference file from one pinned regular fd."""
        with cls._open_session_records(
            directory_fd, repair_torn_final=repair_torn_final
        ) as fd:
            if fd is None:
                return []
            return [
                cls._decode_session_record_line(line)
                for line in cls._iter_session_record_lines(
                    fd,
                    repair_torn_final=repair_torn_final,
                    allow_overflow=allow_overflow,
                )
            ]

    def list_session_links(
        self, project_id: str, *, limit: int = 100
    ) -> list[dict[str, object]]:
        """Return recent bounded session references without reading transcripts."""
        if type(limit) is not int or limit < 1 or limit > MAX_SESSION_REFERENCES:
            raise ProjectRegistryError("invalid session link limit")

        def read(project_fd: int) -> list[dict[str, object]]:
            directory_fd = os.dup(project_fd)
            try:
                return self._read_session_records(
                    directory_fd, repair_torn_final=False
                )[-limit:]
            finally:
                os.close(directory_fd)

        with self._project_lock(
            project_id, "sessions", exclusive=False
        ) as project_fd:
            return read(project_fd)

    def remove_session_links(
        self,
        project_ids: tuple[str, ...],
        session_ids: tuple[str, ...],
        *,
        charge: Callable[[], None],
    ) -> None:
        """Durably remove links under already-enumerated project authority."""
        remove_ids = set(session_ids)
        if not remove_ids:
            return
        for session_id in remove_ids:
            _validate_text(session_id, "session_id", 128)
        for project_id in project_ids:
            charge()
            _validate_id(project_id, _PROJECT_ID, "project_id")
            with self._project_lock(
                project_id, "sessions", exclusive=True
            ) as project_fd:
                directory_fd = os.dup(project_fd)
                try:
                    existing = self._read_session_records(
                        directory_fd, repair_torn_final=False
                    )
                finally:
                    os.close(directory_fd)
                retained = _retained_session_links(existing, remove_ids, charge)
                if len(retained) != len(existing):
                    self._update_sessions_locked(
                        project_fd,
                        {str(record["session_id"]) for record in existing},
                        retained,
                    )

    def record_session(
        self,
        project_id: str,
        *,
        session_id: str,
        transcript_path: str,
        role: str = "session",
        parent_session_id: str | None = None,
    ) -> None:
        self.record_sessions(
            project_id,
            [
                {
                    "session_id": session_id,
                    "transcript_path": transcript_path,
                    "role": role,
                    "parent_session_id": parent_session_id,
                }
            ],
        )

    def record_sessions(
        self, project_id: str, records: list[Mapping[str, object]]
    ) -> None:
        prepared = self._prepare_session_records(project_id, records)
        if not prepared:
            return
        ids = tuple(
            session_id
            for record in prepared
            for session_id in (record["session_id"], record.get("parent_session_id"))
            if isinstance(session_id, str)
        )
        with reference_publication(
            self.root.parent,
            self._storage_lease,
            referenced_ids=ids,
        ), self._project_lock(project_id, "sessions", exclusive=True) as project_fd:
            self._update_sessions_locked(project_fd, set(), prepared)

    @staticmethod
    def _prepare_session_records(
        project_id: str, records: list[Mapping[str, object]]
    ) -> list[dict[str, object]]:
        _validate_id(project_id, _PROJECT_ID, "project_id")
        prepared: list[dict[str, object]] = []
        batch_ids: set[str] = set()
        for record in records:
            session_id = record["session_id"]
            transcript_path = record["transcript_path"]
            role = record.get("role", "session")
            parent_session_id = record.get("parent_session_id")
            _validate_text(session_id, "session_id", 128)
            _validate_text(transcript_path, "transcript_path", MAX_SCOPE_LENGTH)
            _validate_text(role, "role", 64)
            try:
                require_closed_variant("project.session_role", role)
            except ValueError as exc:
                raise ProjectRegistryError("invalid project session role") from exc
            if parent_session_id is not None:
                _validate_text(parent_session_id, "parent_session_id", 128)
            if session_id in batch_ids:
                continue
            batch_ids.add(session_id)
            prepared.append(
                {
                    "session_id": session_id,
                    "transcript_path": transcript_path,
                    "role": role,
                    "parent_session_id": parent_session_id,
                    "recorded_at": _now(),
                }
            )
        return prepared

    def _record_child_lineage_batch(
        self,
        project_fd: int,
        remove_ids: set[str],
        records: list[dict[str, object]],
    ) -> None:
        """Apply one child-lineage project group under held sessions authority."""
        self._update_sessions_locked(project_fd, remove_ids, records)

    @staticmethod
    def _filter_represented_session_records(
        existing: list[dict[str, object]],
        remove_ids: set[str],
        records: list[dict[str, object]],
    ) -> tuple[list[dict[str, object]], set[str], bool]:
        retained = [
            record
            for record in existing
            if str(record["session_id"]) not in remove_ids
        ]
        root_ids = {
            str(record["session_id"])
            for record in retained
            if _SESSION_ID.fullmatch(str(record["session_id"]))
        }
        root_ids.update(
            str(record["session_id"])
            for record in records
            if _SESSION_ID.fullmatch(str(record["session_id"]))
        )
        filtered = [
            record
            for record in retained
            if not _is_represented_child_record(record, root_ids)
        ]
        return filtered, root_ids, filtered != retained

    @staticmethod
    def _apply_session_upserts(
        retained: list[dict[str, object]],
        root_ids: set[str],
        records: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        positions = {
            str(record["session_id"]): index
            for index, record in enumerate(retained)
        }
        for record in records:
            if _is_represented_child_record(record, root_ids):
                continue
            session_id = str(record["session_id"])
            position = positions.get(session_id)
            if position is None:
                if len(retained) >= MAX_SESSION_REFERENCES:
                    raise ProjectRegistryError("project session reference limit exceeded")
                positions[session_id] = len(retained)
                retained.append(record)
                continue
            current = retained[position]
            business = {
                key: value for key, value in record.items() if key != "recorded_at"
            }
            current_business = {
                key: value for key, value in current.items() if key != "recorded_at"
            }
            if current_business != business:
                retained[position] = record
        return retained

    @classmethod
    def _coalesce_session_records(
        cls,
        existing: list[dict[str, object]],
        remove_ids: set[str],
        records: list[dict[str, object]],
    ) -> tuple[list[dict[str, object]], bool, bool]:
        """Return retained rows, whether compaction occurred, and whether changed."""
        retained, root_ids, compacted = cls._filter_represented_session_records(
            existing, remove_ids, records
        )
        retained = cls._apply_session_upserts(retained, root_ids, records)
        return retained, compacted, retained != existing

    def _update_sessions_locked(
        self,
        project_fd: int,
        remove_ids: set[str],
        records: list[dict[str, object]],
    ) -> None:
        """Apply removals and exact upserts with one bounded project rewrite."""
        directory_fd = os.dup(project_fd)
        try:
            if (
                not remove_ids
                and len(records) == 1
                and _CHILD_SESSION_ID.fullmatch(str(records[0]["session_id"])) is None
            ):
                with self._open_session_records(
                    directory_fd, repair_torn_final=True
                ) as fd:
                    if fd is not None and self._session_record_matches(fd, records[0]):
                        return
            existing = self._read_session_records(
                directory_fd, repair_torn_final=True, allow_overflow=True
            )
            retained, compacted, changed = self._coalesce_session_records(
                existing, remove_ids, records
            )
            if not changed:
                return
            payload = b"".join(
                (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
                for record in retained
            )
            if any(
                len((json.dumps(record, sort_keys=True) + "\n").encode("utf-8"))
                > MAX_SESSION_REFERENCE_SIZE
                for record in retained
            ):
                raise ProjectRegistryError("project session reference is too large")
            def publish() -> None:
                if compacted and existing:
                    self._backup_session_records(directory_fd, existing)
                atomic_publish_file(
                    directory_fd,
                    "sessions.jsonl",
                    payload,
                    sync_directory=True,
                )

            self._writer_lease().publish_append(
                "project.session_role",
                (record["role"] for record in retained),
                publish,
            )
        finally:
            os.close(directory_fd)

    @staticmethod
    def _backup_session_records(
        directory_fd: int, records: list[dict[str, object]]
    ) -> None:
        names = os.listdir(directory_fd)
        if any(name.startswith("sessions.jsonl.pre-compact-") for name in names):
            return
        payload = b"".join(
            (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
            for record in records
        )
        timestamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"sessions.jsonl.pre-compact-{timestamp}"
        write_session_file_if_absent(directory_fd, name, payload)

    def initialize_memory(self, project_id: str) -> None:
        """Create the standard memory files without overwriting human edits."""
        with self._project_lock(
            project_id, "memory", exclusive=True
        ) as project_fd:
            directory_fd = os.dup(project_fd)
            try:
                self._require_format_one(directory_fd)
                try:
                    os.mkdir("memory", 0o700, dir_fd=directory_fd)
                except FileExistsError:
                    pass
                memory_fd = os.open(
                    "memory",
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
                try:
                    for name, heading in (
                        ("brief.md", "# Brief\n"),
                        ("state.md", "# Current state\n"),
                        ("backlog.md", "# Backlog\n"),
                        ("changelog.md", "# Changelog\n"),
                        ("decisions.md", "# Decisions\n"),
                    ):
                        try:
                            fd = os.open(
                                name,
                                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                0o600,
                                dir_fd=memory_fd,
                            )
                        except FileExistsError:
                            continue
                        with os.fdopen(fd, "w", encoding="utf-8") as stream:
                            stream.write(heading)
                            stream.flush()
                            os.fsync(stream.fileno())
                    os.fsync(memory_fd)
                finally:
                    os.close(memory_fd)
            finally:
                os.close(directory_fd)
