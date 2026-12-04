"""Prepare and publish authenticated project snapshots.

The sender filesystem is trusted. The transfer format ensures that publication uses
exactly the regular-file payload that passed semantic validation, and rejects
corruption or archive bugs before publication.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from .. import project_schema
from ..memory_migration_plan import (
    LEGACY_MEMORY_FILES,
    build_migration_plan,
    legacy_memory_digest,
    reachable_version_pruning_plan,
)
from ..project_registry import ProjectRegistry
from ..storage_format import reject_unknown_keys

MEMORY_FILES = ("brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md")
_MEMORY_FILES_SET = frozenset(MEMORY_FILES)
_MEMORY_CONFLICT_PREFIXES = tuple(f"{standard}.conflict-" for standard in MEMORY_FILES)
_ROOT_PAYLOAD_FILES = frozenset(("project.json", "memory-current.json"))
_TOP_PAYLOAD_DIRS = frozenset(("memory-versions", "history"))
# Atomic mirror temporaries written by _publish_mirror_file for any schema kind:
# ".<kind>.md.<uuid4 hex>.tmp" (kind keys: project_schema.KIND_KEY_PATTERN).
_MIRROR_TEMPORARY = re.compile(
    rf"\.{project_schema.KIND_KEY_PATTERN}\.md\.[0-9a-f]{{32}}\.tmp"
)
_ATOMIC_TEMPORARY = re.compile(r"^\..+\.zeta-atomic-[0-9a-f]{32}\.tmp$")
_LEGACY_SYNC_TEMPORARY = re.compile(r"^\..+\.json\.[0-9]+\.tmp$")
_MISSING = "missing"
_MAX_HISTORY = 128
_MAX_FORMAT_TWO_STATE_SIZE = 8 * 1024 * 1024
_MAX_MIGRATED_ENTRY_BYTES = 4 * 1024
_PROJECT_DIGEST_PREFIX = "tree-v3:"
_TREE_DIGEST_DOMAIN = b"zeta-project-tree-v3\0"
MAX_SYNC_STATE_SIZE = 512 * 1024
_MAX_MEMORY_MIRROR_SIZE = project_schema.MAX_MEMORY_FILE_SIZE + 1024
_MAX_SIDE_FILE_COUNT = 1024
_MAX_SIDE_FILE_TOTAL_SIZE = project_schema.MAX_RECORD_SIZE
_SNAPSHOT_PATH_CHARACTERS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)


class ProjectPublicationError(Exception):
    """The staged project cannot be published without losing concurrent work."""


class PreparedTransfer(NamedTuple):
    archive_bytes: bytes
    transfer_digest: str


def prepare_project_transfer(project: Path) -> PreparedTransfer:
    """Pack regular files, then validate and digest that exact archive payload."""

    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for path in sorted(project.rglob("*")):
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ProjectPublicationError(
                    "project snapshot contains a non-regular file"
                )
            relative = _canonical_snapshot_path(path.relative_to(project).parts)
            member = tarfile.TarInfo(f"payload/{relative}")
            member.size = info.st_size
            member.mode = 0o600
            with path.open("rb") as stream:
                archive.addfile(member, stream)
    archive_bytes = output.getvalue()
    with _unpacked_transfer(archive_bytes, project.name) as (snapshot, digest):
        _validate_transfer(snapshot, project.name)
    return PreparedTransfer(archive_bytes, digest)


@contextmanager
def materialize_project_transfer(
    prepared: PreparedTransfer, project_id: str
) -> Iterator[Path]:
    """Extract and validate one immutable prepared payload in a private directory."""

    with _unpacked_transfer(prepared.archive_bytes, project_id) as (snapshot, digest):
        if digest != prepared.transfer_digest:
            raise ProjectPublicationError("project transfer digest does not match")
        _validate_transfer(snapshot, project_id)
        yield snapshot


@contextmanager
def _unpacked_transfer(
    archive_bytes: bytes, project_id: str
) -> Iterator[tuple[Path, str]]:
    """Extract a payload and digest it before validation can add lock files.

    The snapshot sits under its own ``projects`` directory so validation opens a
    private zeta home, never the system temp directory.
    """

    with tempfile.TemporaryDirectory(prefix="zeta-project-transfer-") as temporary:
        if __package__:
            from ..storage_format import open_writer

            # Bootstrap the private home while it is still empty.
            with open_writer(temporary):
                pass
        snapshot = Path(temporary) / "projects" / project_id
        snapshot.parent.mkdir(mode=0o700)
        snapshot.mkdir(mode=0o700)
        _extract_archive(archive_bytes, snapshot)
        yield snapshot, transfer_digest(snapshot)


def _validate_transfer(snapshot: Path, project_id: str) -> None:
    _validate_snapshot(snapshot, project_id)
    if __package__:
        from .memory import _validate_project_snapshot

        _validate_project_snapshot(snapshot, project_id)


def _extract_archive(archive_bytes: bytes, destination: Path) -> None:
    seen: set[str] = set()
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
            for member in archive:
                parts = tuple(member.name.split("/"))
                if not member.isfile() or len(parts) < 2 or parts[0] != "payload":
                    raise ProjectPublicationError(
                        "project archive contains a non-regular or unsafe member"
                    )
                relative = _canonical_snapshot_path(parts[1:])
                if relative in seen:
                    raise ProjectPublicationError(
                        "project archive contains a non-regular or unsafe member"
                    )
                seen.add(relative)
                target = destination.joinpath(*parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                source = archive.extractfile(member)
                if source is None:
                    raise ProjectPublicationError(
                        "project archive member is unreadable"
                    )
                with target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o600)
        for directory in destination.rglob("*"):
            if directory.is_dir():
                directory.chmod(0o700)
    except (OSError, tarfile.TarError) as exc:
        raise ProjectPublicationError("project archive is invalid") from exc


def publish_local_project(
    home: Path, project_id: str, snapshot: Path, *, expected_digest: str
) -> None:
    """Validate and CAS-publish a staged project without replacing an existing one."""

    _validate_snapshot(snapshot, project_id)
    side_file_payloads = validated_side_file_payloads(snapshot)
    projects = home / "projects"
    registry = ProjectRegistry(projects)
    projects.mkdir(parents=True, exist_ok=True, mode=0o700)
    project = projects / project_id
    authority = (
        registry._identity_write(operation="remote_publish")
        if expected_digest == _MISSING
        else registry._project_lock(project_id, "memory", exclusive=True)
    )
    with authority:
        _remove_incoming(projects, project_id)
        if project_digest(project) != expected_digest:
            raise ProjectPublicationError(
                "remote changed during transfer; retry after inspection"
            )
        if expected_digest == _MISSING:
            incoming = projects / f".{project_id}.incoming-{os.getpid()}"
            try:
                shutil.copytree(snapshot, incoming, copy_function=_copy_file)
                os.rename(incoming, project)
                _fsync_directory(projects)
            finally:
                if incoming.exists():
                    shutil.rmtree(incoming)
            return
        if not project.is_dir() or project.is_symlink():
            raise ProjectPublicationError(f"project {project_id} was not found")
        publish_version(project, snapshot)
        _publish_side_files(project, snapshot, side_file_payloads)


def publish_version(project: Path, snapshot: Path) -> None:
    """Publish the staged current memory state through one atomic pointer swap."""

    source_pointer = _read_pointer(snapshot)
    destination_pointer = _read_pointer(project)
    source_manifest = _read_manifest(snapshot, source_pointer["current"])
    destination_manifest = _read_manifest(project, destination_pointer["current"])
    source_payloads, scalar = _manifest_payloads(snapshot, source_manifest, "snapshot")
    before_payloads, destination_scalar = _manifest_payloads(
        project, destination_manifest, "snapshot"
    )
    if scalar != destination_scalar:
        raise ProjectPublicationError("project memory format changed during transfer")

    version = uuid.uuid4().hex
    old_history = list(destination_pointer["history"])
    retained = [*old_history, version][-_MAX_HISTORY:]
    root = project / "memory-versions"
    blobs = root / "blobs"
    versions = root / "versions"
    blobs.mkdir(parents=True, exist_ok=True, mode=0o700)
    versions.mkdir(parents=True, exist_ok=True, mode=0o700)
    snapshot_value = _publish_payloads(blobs, source_payloads, scalar)
    before_value = _publish_payloads(blobs, before_payloads, scalar)
    _fsync_directory(blobs)
    transaction_step("snapshot")

    fields = {
        key: value
        for key, value in source_manifest.items()
        if key not in {"version", "snapshot", "before_snapshot"}
    }
    if not scalar:
        fields["before_automatic_files"] = destination_manifest.get(
            "automatic_files", []
        )
    manifest = {
        "version": version,
        **fields,
        "snapshot": snapshot_value,
        "before_snapshot": before_value,
    }
    atomic_publish_file(
        versions, f"{version}.json", json.dumps(manifest, sort_keys=True).encode()
    )
    _fsync_directory(versions)
    transaction_step("manifest")
    atomic_publish_file(
        project,
        "memory-current.json",
        json.dumps({"current": version, "history": retained}, sort_keys=True).encode(),
        sync_directory=True,
    )
    transaction_step("publish")
    _prune_versions(root, set(retained))


def transaction_step(step: str) -> None:
    """Expose durable publication boundaries for crash testing."""


def atomic_publish_file(
    directory: Path, name: str, data: bytes, *, sync_directory: bool = False
) -> None:
    temporary = directory / f".{name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, directory / name)
        if sync_directory:
            _fsync_directory(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _canonical_snapshot_path(parts: tuple[str, ...]) -> str:
    if not parts or any(
        part in {"", ".", ".."}
        or any(character not in _SNAPSHOT_PATH_CHARACTERS for character in part)
        for part in parts
    ):
        raise ProjectPublicationError(
            "project snapshot path contains unsupported characters"
        )
    return "/".join(parts)


def _tree_digest(root: Path, paths: Iterator[Path]) -> str:
    """Hash a canonical file tree with unambiguous path/content framing."""

    digest = hashlib.sha256(_TREE_DIGEST_DOMAIN)
    canonical_paths = (
        (_canonical_snapshot_path(path.relative_to(root).parts), path) for path in paths
    )
    for relative_text, path in sorted(canonical_paths):
        relative = relative_text.encode("ascii")
        content = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                content.update(chunk)
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(content.digest())
    return digest.hexdigest()


def transfer_digest(root: Path) -> str:
    """Hash every file in one exact transfer tree."""

    entries: list[tuple[str, str]] = []
    stack: list[tuple[str, tuple[str, ...]]] = [(os.fspath(root), ())]
    while stack:
        current_dir, prefix = stack.pop()
        with os.scandir(current_dir) as it:
            for entry in it:
                if entry.is_symlink():
                    raise ProjectPublicationError("project snapshot contains a symlink")
                parts = (*prefix, entry.name)
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, parts))
                elif entry.is_file(follow_symlinks=False):
                    entries.append((_canonical_snapshot_path(parts), entry.path))
    digest = hashlib.sha256(_TREE_DIGEST_DOMAIN)
    entries.sort()
    for relative_text, full_path in entries:
        relative = relative_text.encode("ascii")
        with open(full_path, "rb") as stream:
            content = hashlib.file_digest(stream, "sha256")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(content.digest())
    return digest.hexdigest()


def _is_memory_mirror_temporary(root: Path, path: Path) -> bool:
    return path.parent == root / "memory" and bool(
        _MIRROR_TEMPORARY.fullmatch(path.name)
    )


def _is_atomic_temporary(root: Path, path: Path) -> bool:
    return bool(_ATOMIC_TEMPORARY.fullmatch(path.name)) or (
        path.parent == root / "sync"
        and bool(_LEGACY_SYNC_TEMPORARY.fullmatch(path.name))
    )


def synchronized_payload_paths(root: Path) -> tuple[Path, ...]:
    """Return the one canonical regular-file payload carried by project sync."""

    root_str = os.fspath(root)
    for name in ("memory", "memory-versions", "history", "sync"):
        try:
            info = os.lstat(os.path.join(root_str, name))
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise ProjectPublicationError(f"project snapshot member is unsafe: {name}")
    has_version_store = os.path.isfile(os.path.join(root_str, "memory-current.json"))
    found: list[tuple[tuple[str, ...], str]] = []
    stack: list[tuple[str, tuple[str, ...]]] = [(root_str, ())]
    while stack:
        current_dir, prefix = stack.pop()
        with os.scandir(current_dir) as it:
            for entry in it:
                name = entry.name
                parts = (*prefix, name)
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, parts))
                    continue
                if _ATOMIC_TEMPORARY.fullmatch(name):
                    continue
                if (
                    len(parts) == 2
                    and parts[0] == "sync"
                    and _LEGACY_SYNC_TEMPORARY.fullmatch(name)
                ):
                    continue
                if (
                    len(parts) == 2
                    and parts[0] == "memory"
                    and _MIRROR_TEMPORARY.fullmatch(name)
                ):
                    continue
                if not _is_synchronized_payload_path(parts, has_version_store):
                    continue
                if entry.is_symlink():
                    if os.path.isfile(entry.path):
                        raise ProjectPublicationError(
                            f"project snapshot member is unsafe: {'/'.join(parts)}"
                        )
                    continue
                info = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    continue
                found.append((parts, entry.path))
    found.sort(key=lambda item: item[0])
    return tuple(Path(full_path) for _, full_path in found)


def _is_synchronized_payload_path(
    parts: tuple[str, ...], has_version_store: bool
) -> bool:
    if not parts:
        return False
    n = len(parts)
    first = parts[0]
    if n == 1:
        return first in _ROOT_PAYLOAD_FILES
    if first in _TOP_PAYLOAD_DIRS:
        return True
    if first == "sync":
        return n == 2 and parts[1].endswith(".json")
    if first != "memory":
        return False
    second = parts[1]
    if second == "history" and n > 2:
        return True
    if n != 2:
        return False
    return second.startswith(_MEMORY_CONFLICT_PREFIXES) or (
        not has_version_store and second in _MEMORY_FILES_SET
    )


def validated_side_file_payloads(snapshot: Path) -> tuple[tuple[Path, bytes], ...]:
    """Read bounded conflict and sync payloads before a publication lock is taken."""

    payload_paths = list(synchronized_payload_paths(snapshot))
    memory = snapshot / "memory"
    if (snapshot / "memory-current.json").is_file() and memory.is_dir():
        payload_paths.extend(
            path for path in sorted(memory.iterdir()) if path.name in _MEMORY_FILES_SET
        )
    selected: list[tuple[Path, int]] = []
    total = 0
    for path in payload_paths:
        relative = path.relative_to(snapshot)
        parts = relative.parts
        is_memory = len(parts) == 2 and parts[0] == "memory"
        is_sync = len(parts) == 2 and parts[0] == "sync"
        if not is_memory and not is_sync:
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ProjectPublicationError(
                f"project snapshot member is unsafe: {relative.as_posix()}"
            )
        size = info.st_size
        if is_sync:
            limit = MAX_SYNC_STATE_SIZE
        elif relative.name in MEMORY_FILES:
            limit = _MAX_MEMORY_MIRROR_SIZE
        else:
            limit = project_schema.MAX_MEMORY_FILE_SIZE
        if size > limit:
            raise ProjectPublicationError(
                f"project side file is too large: {relative.as_posix()}"
            )
        selected.append((relative, limit))
        total += size
        if len(selected) > _MAX_SIDE_FILE_COUNT:
            raise ProjectPublicationError("project snapshot has too many side files")
        if total > _MAX_SIDE_FILE_TOTAL_SIZE:
            raise ProjectPublicationError(
                "project side files exceed the total size limit"
            )
    payloads: list[tuple[Path, bytes]] = []
    actual_total = 0
    for relative, limit in selected:
        path = snapshot / relative
        with path.open("rb") as stream:
            payload = stream.read(limit + 1)
        if len(payload) > limit:
            raise ProjectPublicationError(
                f"project side file is too large: {relative.as_posix()}"
            )
        actual_total += len(payload)
        if actual_total > _MAX_SIDE_FILE_TOTAL_SIZE:
            raise ProjectPublicationError(
                "project side files exceed the total size limit"
            )
        payloads.append((relative, payload))
    return tuple(payloads)


def project_digest(root: Path) -> str:
    if not root.exists():
        return _MISSING
    return _PROJECT_DIGEST_PREFIX + _tree_digest(
        root, iter(synchronized_payload_paths(root))
    )


def normalize_project_digest(reported: str, snapshot: Path) -> str:
    """Upgrade a legacy fetch baseline to the digest of the fetched bytes."""

    if reported == _MISSING or reported.startswith(_PROJECT_DIGEST_PREFIX):
        return reported
    return project_digest(snapshot)


def _validate_snapshot(snapshot: Path, project_id: str) -> None:
    if snapshot.name != project_id or not snapshot.is_dir() or snapshot.is_symlink():
        raise ProjectPublicationError(
            "project snapshot path does not match its project ID"
        )
    synchronized_payload_paths(snapshot)
    try:
        project_schema.validate_project_record(
            _read_record(snapshot / "project.json"), project_id
        )
    except ValueError as exc:
        raise ProjectPublicationError(str(exc)) from exc
    pointer_path = snapshot / "memory-current.json"
    if pointer_path.exists():
        pointer = _read_pointer(snapshot)
        for version in pointer["history"]:
            manifest = _read_manifest(snapshot, version)
            current_payloads, _ = _manifest_payloads(snapshot, manifest, "snapshot")
            before_payloads, _ = _manifest_payloads(
                snapshot, manifest, "before_snapshot"
            )
            if manifest.get("format") == 2 and manifest.get("kind") == "migrate":
                _validate_migration_manifest(
                    snapshot,
                    project_id,
                    manifest,
                    current_payloads,
                    before_payloads,
                )
    else:
        if (snapshot / "memory-versions").exists():
            raise ProjectPublicationError("project memory pointer is missing")
        _validate_legacy_memory(snapshot)
    for path in snapshot.rglob("*"):
        if path.is_symlink():
            raise ProjectPublicationError("project snapshot contains a symlink")


def _read_record(path: Path) -> dict[str, object]:
    try:
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) & 0o077
            or info.st_size > project_schema.MAX_RECORD_SIZE
        ):
            raise ProjectPublicationError("invalid project snapshot file: project.json")
        payload = path.read_bytes()
        if len(payload) > project_schema.MAX_RECORD_SIZE:
            raise ProjectPublicationError("invalid project snapshot file: project.json")
        value = json.loads(payload, object_pairs_hook=_unique_object)
    except ProjectPublicationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ProjectPublicationError(
            "invalid project snapshot file: project.json"
        ) from exc
    if not isinstance(value, dict):
        raise ProjectPublicationError("invalid project snapshot file: project.json")
    return value


def _read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ProjectPublicationError(
            f"invalid project snapshot file: {path.name}"
        ) from exc
    if not isinstance(value, dict):
        raise ProjectPublicationError(f"invalid project snapshot file: {path.name}")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ProjectPublicationError("duplicate JSON object key")
        value[key] = item
    return value


def _validate_legacy_memory(snapshot: Path) -> None:
    memory = snapshot / "memory"
    try:
        info = memory.lstat()
    except OSError as exc:
        raise ProjectPublicationError(
            "project memory directory is unavailable"
        ) from exc
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
        raise ProjectPublicationError("project memory directory is unsafe")
    for name in MEMORY_FILES:
        path = memory / name
        try:
            info = path.lstat()
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) & 0o077
            ):
                raise ProjectPublicationError(f"project memory file {name} is unsafe")
            payload = path.read_bytes()
            project_schema.decode_legacy_memory(payload, name)
        except ProjectPublicationError:
            raise
        except (OSError, ValueError) as exc:
            raise ProjectPublicationError(str(exc)) from exc


def _read_pointer(root: Path) -> dict[str, object]:
    pointer = _read_json(root / "memory-current.json")
    current, history = pointer.get("current"), pointer.get("history")
    if (
        not isinstance(current, str)
        or len(current) != 32
        or not isinstance(history, list)
        or not history
        or history[-1] != current
        or any(not isinstance(item, str) or len(item) != 32 for item in history)
    ):
        raise ProjectPublicationError("invalid project memory pointer")
    return pointer


def _read_manifest(root: Path, version: object) -> dict[str, object]:
    if (
        not isinstance(version, str)
        or len(version) != 32
        or any(character not in "0123456789abcdef" for character in version)
    ):
        raise ProjectPublicationError("invalid project memory version")
    manifest = _read_json(root / "memory-versions" / "versions" / f"{version}.json")
    if manifest.get("version") != version:
        raise ProjectPublicationError("invalid project memory manifest")
    return manifest


def _manifest_payloads(
    root: Path, manifest: dict[str, object], key: str
) -> tuple[dict[str, bytes], bool]:
    value = manifest.get(key)
    memory_format = manifest.get("format", 1)
    migration_source = (
        memory_format == 2
        and manifest.get("kind") == "migrate"
        and key == "before_snapshot"
    )
    if memory_format == 2 and isinstance(value, str):
        values = {"state": value}
        scalar = True
    elif isinstance(value, dict):
        try:
            if memory_format == 1 or migration_source:
                reject_unknown_keys(value, "legacy_memory_snapshot")
                required = set(MEMORY_FILES)
            elif memory_format == 2:
                reject_unknown_keys(value, "entry_memory_snapshot_reference")
                required = {"state"}
            else:
                raise ProjectPublicationError(
                    "invalid project memory manifest payload"
                )
        except ValueError as exc:
            raise ProjectPublicationError(
                "invalid project memory manifest payload"
            ) from exc
        if set(value) != required:
            raise ProjectPublicationError("invalid project memory manifest payload")
        values = value
        scalar = False
    else:
        raise ProjectPublicationError("invalid project memory manifest payload")
    if not all(isinstance(digest, str) for digest in values.values()):
        raise ProjectPublicationError("invalid project memory manifest payload")
    payloads: dict[str, bytes] = {}
    for name, digest in values.items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ProjectPublicationError("invalid project memory blob digest")
        path = root / "memory-versions" / "blobs" / digest
        try:
            info = path.lstat()
            payload = path.read_bytes()
        except OSError as exc:
            raise ProjectPublicationError("project memory blob is missing") from exc
        if (
            not stat.S_ISREG(info.st_mode)
            or hashlib.sha256(payload).hexdigest() != digest
        ):
            raise ProjectPublicationError("project memory blob is invalid")
        if memory_format == 1 or migration_source:
            try:
                project_schema.decode_legacy_memory(payload, name)
            except ValueError as exc:
                raise ProjectPublicationError(str(exc)) from exc
        else:
            _validate_format_two_payload(payload)
        payloads[name] = payload
    return payloads, scalar


def _validate_migration_manifest(
    root: Path,
    project_id: str,
    manifest: dict[str, object],
    current_payloads: dict[str, bytes],
    before_payloads: dict[str, bytes],
) -> None:
    try:
        contents = {
            name: project_schema.decode_legacy_memory(before_payloads[name], name)
            for name in LEGACY_MEMORY_FILES
        }
    except (KeyError, ValueError) as exc:
        raise ProjectPublicationError("migration source snapshot is invalid") from exc
    source_digest = manifest.get("source_digest")
    source_version = manifest.get("source_version")
    migrated_at = manifest.get("created_at")
    automatic_raw = manifest.get("source_automatic_files")
    if (
        not isinstance(source_digest, str)
        or legacy_memory_digest(contents) != source_digest
        or (source_version is not None and not isinstance(source_version, str))
        or not isinstance(migrated_at, str)
        or not isinstance(automatic_raw, list)
        or any(
            not isinstance(name, str) or name not in LEGACY_MEMORY_FILES
            for name in automatic_raw
        )
        or len(set(automatic_raw)) != len(automatic_raw)
    ):
        raise ProjectPublicationError("migration source integrity check failed")
    if source_version is not None:
        source_manifest = _read_manifest(root, source_version)
        source_payloads, scalar = _manifest_payloads(root, source_manifest, "snapshot")
        if scalar or source_payloads != before_payloads:
            raise ProjectPublicationError("migration source version does not match")
    try:
        expected = build_migration_plan(
            project_id=project_id,
            contents=contents,
            source_digest=source_digest,
            source_version=source_version,
            migrated_at=migrated_at,
            automatic_files=frozenset(automatic_raw),
            max_entry_bytes=_MAX_MIGRATED_ENTRY_BYTES,
        )
    except ValueError as exc:
        raise ProjectPublicationError("migration state is invalid") from exc
    if current_payloads.get("state") != expected.canonical_state:
        raise ProjectPublicationError("migration state does not match its source")


def _validate_format_two_payload(payload: bytes) -> None:
    if len(payload) > _MAX_FORMAT_TWO_STATE_SIZE:
        raise ProjectPublicationError("format-2 memory state is too large")
    try:
        value = json.loads(payload, object_pairs_hook=_unique_object)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ProjectPublicationError("format-2 memory state is malformed") from exc
    fields = {
        "format",
        "project_id",
        "generation",
        "schema",
        "entries",
        "compacted_through_version",
    }
    if not isinstance(value, dict):
        raise ProjectPublicationError("invalid format-2 memory state")
    try:
        reject_unknown_keys(value, "memory_state_root")
    except ValueError as exc:
        raise ProjectPublicationError("invalid format-2 memory state") from exc
    if set(value) != fields or value.get("format") != 2:
        raise ProjectPublicationError("invalid format-2 memory state")
    if not isinstance(value.get("schema"), dict) or not isinstance(
        value.get("entries"), dict
    ):
        raise ProjectPublicationError("invalid format-2 memory state")


def _publish_payloads(blobs: Path, payloads: dict[str, bytes], scalar: bool) -> object:
    digests: dict[str, str] = {}
    for name, payload in payloads.items():
        digest = hashlib.sha256(payload).hexdigest()
        digests[name] = digest
        destination = blobs / digest
        if not destination.exists():
            atomic_publish_file(blobs, digest, payload)
    return next(iter(digests.values())) if scalar else digests


def _copy_file(source: str, destination: str) -> str:
    shutil.copyfile(source, destination)
    os.chmod(destination, 0o600)
    return destination


def _publish_side_files(
    project: Path,
    snapshot: Path,
    side_file_payloads: tuple[tuple[Path, bytes], ...],
) -> None:
    atomic_publish_file(
        project, "project.json", (snapshot / "project.json").read_bytes()
    )
    for relative, payload in side_file_payloads:
        destination = project / relative.parent
        destination.mkdir(mode=0o700, exist_ok=True)
        atomic_publish_file(destination, relative.name, payload)


def _prune_versions(root: Path, retained: set[str]) -> None:
    versions, blobs = root / "versions", root / "blobs"
    plan = reachable_version_pruning_plan(
        retained, lambda version: _read_manifest(root.parent, version)
    )
    for path in versions.glob("*.json"):
        if path.stem not in plan.versions:
            path.unlink()
    for path in blobs.iterdir():
        if path.name not in plan.blobs:
            path.unlink()


def _remove_incoming(projects: Path, project_id: str) -> None:
    for path in projects.glob(f".{project_id}.incoming-*"):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
