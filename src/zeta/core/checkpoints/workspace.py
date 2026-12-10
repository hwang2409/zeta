"""Shadow-git workspace snapshots for /checkpoint, /fork, /undo, /redo.

Snapshots capture the tracked + non-ignored-untracked working-tree contents
as loose git objects pinned by refs inside a private bare shadow repo under
the session directory. The user's ``.git`` — index, HEAD, branches, reflog,
object DB — is never touched, so ``git log --all``, ``git for-each-ref``,
``git push --mirror``, and ``git fsck`` all stay quiet.

Limits: snapshots respect ``.gitignore``, so ignored files are never captured,
and a restore that would overwrite or delete content no snapshot holds
(ignored or excluded files, nested repos) refuses before it changes anything.
Repositories without a ``.git`` directory degrade to conversation-only
checkpoints. Very large working sets trigger a size notice on the caller. The store keeps at most ``DEFAULT_SNAPSHOT_CAP``
snapshots per session (settings-overridable) and drops the oldest past the
cap. Restores are atomic: a safety commit saves the current files first,
stale files from that same list are pruned next, the target files are
written last, and any interruption leaves both the partial state and the
pre-restore blobs recoverable from shadow refs.
"""

from __future__ import annotations

import fcntl
import os
import stat
import subprocess
import tempfile
import uuid
import weakref
from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ...locking import shape_lock
from ...storage_format import (
    WriterLease,
    mapping_mutations,
    open_writer,
    release_later,
    release_now,
)
from ..process_env import subprocess_env
from ..session_files import (
    child_directory,
    copy_session_tree,
    open_session_file,
    read_session_file,
    session_directory,
    session_root,
    write_session_file,
)
from . import ConversationIntegrityError, load_session_json

SNAPSHOT_STATE_FILE = "workspace_snapshots.json"
SNAPSHOT_REF_NAMESPACE = "refs/zeta/checkpoints"
SNAPSHOT_SAFETY_REF_NAMESPACE = "refs/zeta/safety"
SHADOW_REPO_DIRNAME = "workspace_shadow.git"
SNAPSHOT_MODE_GIT = "git-shadow"
SNAPSHOT_MODE_UNAVAILABLE = "unavailable"
SIZE_NOTICE_THRESHOLD_BYTES = 100 * 1024 * 1024
DEFAULT_SNAPSHOT_CAP = 50
SNAPSHOT_CORRUPTION_MESSAGE = (
    "workspace snapshot state is corrupt; use --force to recover a valid snapshot "
    "or /checkpoint --reset to archive the corrupt manifest and reset snapshot state"
)


class WorkspaceSnapshotError(RuntimeError):
    """Raised when git shadow snapshot machinery fails."""


class WorkspaceRestoreRefused(WorkspaceSnapshotError):
    """Raised before any change when a restore would destroy unsaved paths."""


@dataclass(frozen=True, slots=True)
class WorkspaceSnapshot:
    """One captured working-tree snapshot."""

    id: str
    created_at: str
    mode: str
    commit_sha: str | None
    tree_sha: str | None
    size_bytes: int
    file_count: int
    repo_root: str | None
    label: str | None = None
    checkpoint_entry_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "mode": self.mode,
            "commit_sha": self.commit_sha,
            "tree_sha": self.tree_sha,
            "size_bytes": self.size_bytes,
            "file_count": self.file_count,
            "repo_root": self.repo_root,
            "label": self.label,
            "checkpoint_entry_id": self.checkpoint_entry_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> WorkspaceSnapshot:
        for field in ("id", "created_at", "mode"):
            if not isinstance(value.get(field), str) or not value[field]:
                raise ConversationIntegrityError(
                    f"snapshot {field} must be a nonempty string"
                )
        if value["mode"] not in {SNAPSHOT_MODE_GIT, SNAPSHOT_MODE_UNAVAILABLE}:
            raise ConversationIntegrityError("unsupported snapshot mode")
        for field in ("size_bytes", "file_count"):
            number = value.get(field, 0)
            if type(number) is not int or number < 0:
                raise ConversationIntegrityError(
                    f"snapshot {field} must be a nonnegative integer"
                )
        for field in ("commit_sha", "tree_sha", "repo_root", "label", "checkpoint_entry_id"):
            if value.get(field) is not None and not isinstance(value[field], str):
                raise ConversationIntegrityError(
                    f"snapshot {field} must be a string or null"
                )
        if value["mode"] == SNAPSHOT_MODE_GIT:
            for field in ("commit_sha", "tree_sha", "repo_root"):
                if not value.get(field):
                    raise ConversationIntegrityError(
                        f"git snapshot {field} must be a nonempty string"
                    )
        return cls(
            id=value["id"],
            created_at=value["created_at"],
            mode=value["mode"],
            commit_sha=value.get("commit_sha"),
            tree_sha=value.get("tree_sha"),
            size_bytes=value.get("size_bytes", 0),
            file_count=value.get("file_count", 0),
            repo_root=value.get("repo_root"),
            label=value.get("label"),
            checkpoint_entry_id=value.get("checkpoint_entry_id"),
        )


@dataclass(frozen=True, slots=True)
class WorkspaceRestoreResolution:
    """Read-only resolution of a snapshot's workspace restore inputs."""

    status: Literal["restorable", "unavailable-by-design", "damaged"]
    repo_root: str | None = None
    tree_sha: str | None = None
    reason: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _shadow_dir(scratch_dir: Path) -> Path:
    return scratch_dir / SHADOW_REPO_DIRNAME


def _ensure_shadow_repo(scratch_dir: Path) -> Path:
    """Initialise the per-session bare repo that pins shadow objects and refs."""

    shadow = _shadow_dir(scratch_dir)
    if not (shadow / "HEAD").exists():
        try:
            subprocess.run(
                ["git", "init", "--bare", "--quiet", str(shadow)],
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                env=subprocess_env(),
            )
        except subprocess.CalledProcessError as exc:
            raise WorkspaceSnapshotError(
                f"git init failed for shadow repo: {_git_error_detail(exc)}"
            ) from exc
        except (FileNotFoundError, OSError) as exc:
            raise WorkspaceSnapshotError(
                f"git init failed for shadow repo: {exc}"
            ) from exc
    return shadow


def _shadow_env(scratch_dir: Path, repo_root: str | Path) -> dict[str, str]:
    """Env that routes objects, refs, and work-tree lookups to the shadow repo."""

    shadow = _ensure_shadow_repo(scratch_dir)
    return {
        "GIT_DIR": str(shadow),
        "GIT_WORK_TREE": str(repo_root),
    }


def _shadow_ref_env(scratch_dir: Path) -> dict[str, str]:
    """Env for ref-only operations against the shadow bare repo."""

    shadow = _ensure_shadow_repo(scratch_dir)
    return {"GIT_DIR": str(shadow)}


def _reserve_shadow_index_path(scratch_dir: Path) -> Path:
    """Reserve a unique path for a shadow git index, without creating the file.

    git refuses an empty index file, so we create-and-delete atomically to
    hold a name in the session dir without leaving a zero-byte index behind.
    """

    handle, name = tempfile.mkstemp(
        dir=str(scratch_dir), prefix=".shadow-index.", suffix=".idx"
    )
    os.close(handle)
    path = Path(name)
    path.unlink(missing_ok=True)
    return path


def _git_error_detail(exc: subprocess.CalledProcessError) -> str:
    stderr = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
    reason = stderr or f"exit {exc.returncode}"
    return reason.splitlines()[0] if reason else f"exit {exc.returncode}"


def _run_git(
    args: list[str],
    *,
    cwd: str | Path,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = subprocess_env()
    merged_env["GIT_AUTHOR_NAME"] = merged_env.get("GIT_AUTHOR_NAME", "zeta")
    merged_env["GIT_AUTHOR_EMAIL"] = merged_env.get("GIT_AUTHOR_EMAIL", "zeta@localhost")
    merged_env["GIT_COMMITTER_NAME"] = merged_env.get("GIT_COMMITTER_NAME", "zeta")
    merged_env["GIT_COMMITTER_EMAIL"] = merged_env.get(
        "GIT_COMMITTER_EMAIL", "zeta@localhost"
    )
    if env is not None:
        merged_env.update(env)
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=merged_env,
            stdin=subprocess.DEVNULL if input_text is None else None,
            input=input_text,
            capture_output=True,
            text=True,
            check=check,
        )
    except subprocess.CalledProcessError as exc:
        raise WorkspaceSnapshotError(
            f"git {args[0] if args else ''} failed: {_git_error_detail(exc)}"
        ) from exc
    except (FileNotFoundError, OSError) as exc:
        if not check:
            raise
        raise WorkspaceSnapshotError(f"git invocation failed: {exc}") from exc


def git_repo_root(cwd: str | Path) -> str | None:
    """Return the working tree root git manages, or None outside a repo."""

    try:
        result = _run_git(
            ["rev-parse", "--show-toplevel"], cwd=cwd, check=False
        )
    except (FileNotFoundError, OSError):
        return None
    if result.returncode != 0:
        return None
    root = result.stdout.strip()
    return root or None


def _tracked_and_untracked(repo_root: str) -> list[str]:
    result = _run_git(
        ["ls-files", "-co", "--exclude-standard", "-z"],
        cwd=repo_root,
    )
    if not result.stdout:
        return []
    return [entry for entry in result.stdout.split("\x00") if entry]


def _tree_files(scratch_dir: Path, repo_root: str, tree_sha: str) -> list[str]:
    result = _run_git(
        ["ls-tree", "-r", "--name-only", "-z", tree_sha],
        cwd=repo_root,
        env=_shadow_ref_env(scratch_dir),
    )
    if not result.stdout:
        return []
    return [entry for entry in result.stdout.split("\x00") if entry]


def _write_shadow_commit(
    scratch_dir: Path,
    repo_root: str,
    label: str,
) -> tuple[str, str, int, int]:
    """Build a shadow commit that captures the current worktree.

    Returns ``(commit_sha, tree_sha, size_bytes, file_count)``. The commit
    lives in the shadow bare repo; the caller pins it with a ref there so
    the shadow repo's own gc will not reap it.
    """

    _ensure_shadow_repo(scratch_dir)
    commit_sha, tree_sha, entries = _write_current_shadow_commit(
        scratch_dir, repo_root, message=f"zeta shadow checkpoint: {label}"
    )
    total_size = 0
    for entry in entries:
        path = Path(repo_root) / entry
        try:
            total_size += path.stat().st_size
        except (FileNotFoundError, OSError):
            continue
    return commit_sha, tree_sha, total_size, len(entries)


def _stage_workspace(env: dict[str, str], repo_root: str) -> list[str]:
    """Stage exactly the files the user's repo lists into the shadow index.

    The list comes from the user's repo (`ls-files -co --exclude-standard`),
    so tracked files that `.gitignore` matches are captured and files hidden
    by `.git/info/exclude` are not.
    """

    root = Path(repo_root)
    entries = [
        entry
        for entry in _tracked_and_untracked(repo_root)
        if _workspace_path_kind(root, entry) == "file"
    ]
    _run_git(
        ["update-index", "--add", "--remove", "-z", "--stdin"],
        cwd=repo_root,
        env=env,
        input_text="".join(f"{entry}\x00" for entry in entries),
    )
    return entries


def _workspace_path_kind(
    root: Path, entry: str
) -> Literal["file", "behind_symlink", "directory", "absent"]:
    """Classify a repo-relative path with lstat on every component.

    Only a ``"file"`` (a regular file or a symlink) can be staged, saved, and
    pruned. A path under a symlinked parent is not a file at that path (git
    rejects it as "beyond a symbolic link"). A directory (an untracked nested
    repo, a deinited submodule, a tracked file replaced by a directory) holds
    no content of its own; its files are listed separately.
    """

    parts = Path(entry).parts
    path = root
    for part in parts[:-1]:
        path = path / part
        try:
            mode = os.lstat(path).st_mode
        except (FileNotFoundError, NotADirectoryError):
            return "absent"
        if stat.S_ISLNK(mode):
            return "behind_symlink"
        if not stat.S_ISDIR(mode):
            return "absent"
    try:
        mode = os.lstat(root / entry).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "absent"
    return "directory" if stat.S_ISDIR(mode) else "file"


def _write_current_shadow_commit(
    scratch_dir: Path,
    repo_root: str,
    *,
    message: str,
) -> tuple[str, str, list[str]]:
    """Snapshot the working tree into a shadow commit; return (commit, tree, files)."""

    index_path = _reserve_shadow_index_path(scratch_dir)
    try:
        env = {**_shadow_env(scratch_dir, repo_root), "GIT_INDEX_FILE": str(index_path)}
        entries = _stage_workspace(env, repo_root)
        tree_result = _run_git(["write-tree"], cwd=repo_root, env=env)
        tree_sha = tree_result.stdout.strip()
        commit_result = _run_git(
            ["commit-tree", tree_sha, "-m", message],
            cwd=repo_root,
            env=env,
        )
        commit_sha = commit_result.stdout.strip()
    finally:
        index_path.unlink(missing_ok=True)
    if not tree_sha or not commit_sha:
        raise WorkspaceSnapshotError("git produced empty tree or commit sha")
    return commit_sha, tree_sha, entries


def _update_shadow_ref(scratch_dir: Path, ref: str, commit_sha: str) -> None:
    _run_git(
        ["update-ref", ref, commit_sha],
        cwd=scratch_dir,
        env=_shadow_ref_env(scratch_dir),
    )


def _delete_shadow_ref(scratch_dir: Path, ref: str) -> None:
    _run_git(
        ["update-ref", "-d", ref],
        cwd=scratch_dir,
        env=_shadow_ref_env(scratch_dir),
        check=False,
    )


def _pin_ref(scratch_dir: Path, snapshot_id: str, commit_sha: str) -> None:
    _update_shadow_ref(
        scratch_dir, f"{SNAPSHOT_REF_NAMESPACE}/{snapshot_id}", commit_sha
    )


def _restore_from_tree(
    scratch_dir: Path,
    repo_root: str,
    tree_sha: str,
    persist_safety: Callable[[], None],
) -> None:
    """Restore the working tree to ``tree_sha`` without losing pre-restore blobs.

    Ordering guarantees atomicity: first we refuse if checkout would replace
    content the listing does not hold, since no ref could bring it back.
    Before any mutation we pin the current tree under a safety ref. Then we
    prune stale files while the tree is
    still the one git just listed (a listed path has no symlinked parent and
    aliases no file checkout will write), and only then materialise the
    target files. Any interruption leaves the pre-restore blobs pinned in the
    shadow repo, so nothing is permanently lost.
    """

    safety_ref = f"{SNAPSHOT_SAFETY_REF_NAMESPACE}/{uuid.uuid4().hex}"
    target_entries = _check_restore(scratch_dir, repo_root, tree_sha)
    safety_commit, _safety_tree, saved_entries = _write_current_shadow_commit(
        scratch_dir, repo_root, message="zeta pre-restore safety"
    )
    _update_shadow_ref(scratch_dir, safety_ref, safety_commit)
    persist_safety()
    committed = False
    try:
        _prune_stale_entries(repo_root, saved_entries, target_entries)
        _materialise_tree(scratch_dir, repo_root, tree_sha)
        committed = True
    except (WorkspaceSnapshotError, OSError) as exc:
        raise WorkspaceSnapshotError(
            f"{exc}; the files from before this restore are saved in shadow ref "
            f"{safety_ref}; re-run the command with --force to retry"
        ) from exc
    finally:
        if committed:
            _delete_shadow_ref(scratch_dir, safety_ref)


def _check_restore(scratch_dir: Path, repo_root: str, tree_sha: str) -> list[str]:
    """Refuse a restore that would destroy unsaved paths; return the target files.

    Read-only: it writes no file, ref, or cursor, so callers run it before any
    other change. A path it cannot inspect is a refusal, not a crash.
    """

    target_entries = _tree_files(scratch_dir, repo_root, tree_sha)
    try:
        at_risk = _unsnapshotted_paths(
            Path(repo_root), _tracked_and_untracked(repo_root), target_entries
        )
    except OSError as exc:
        raise WorkspaceRestoreRefused(
            f"restore cannot inspect {exc.filename or repo_root}: "
            f"{exc.strerror or exc}; fix its access"
        ) from exc
    if at_risk:
        shown = ", ".join(at_risk[:5]) + (
            f" and {len(at_risk) - 5} more" if len(at_risk) > 5 else ""
        )
        one = len(at_risk) == 1
        raise WorkspaceRestoreRefused(
            f"restore would overwrite or delete {len(at_risk)} "
            f"{'path' if one else 'paths'} that no snapshot holds (ignored, excluded, "
            f"or in a nested repo): {shown}; move {'it' if one else 'them'} out of the way"
        )
    return target_entries


def _unsnapshotted_paths(
    root: Path, listed: Iterable[str], target_entries: Iterable[str]
) -> list[str]:
    """Return paths `checkout-index --force` would destroy that are not listed.

    Checkout replaces a non-directory where a target needs a directory,
    removes a directory (with everything in it) where a target needs a file,
    and overwrites a file at a target path. Only listed files are saved, so
    anything else there (ignored, excluded, nested repo) would be lost.
    """

    names = set(listed)
    inodes: set[tuple[int, int]] | None = None

    def saved(rel: str) -> bool:
        nonlocal inodes
        if rel in names:
            return True
        # A case or Unicode alias of a listed file is that file.
        if inodes is None:
            inodes = set()
            for name in names:
                try:
                    st = os.lstat(root / name)
                except OSError:
                    continue
                inodes.add((st.st_dev, st.st_ino))
        st = os.lstat(root / rel)
        return (st.st_dev, st.st_ino) in inodes

    at_risk: set[str] = set()
    seen_dirs: set[str] = set()
    for entry in target_entries:
        parts = entry.split("/")
        for depth in range(1, len(parts) + 1):
            rel = "/".join(parts[:depth])
            if rel in seen_dirs:
                continue
            try:
                mode = os.lstat(root / rel).st_mode
            except (FileNotFoundError, NotADirectoryError):
                break
            if not stat.S_ISDIR(mode):
                if not saved(rel):
                    at_risk.add(rel)
                break
            if depth < len(parts):
                seen_dirs.add(rel)
                continue
            for dirpath, dirnames, filenames in os.walk(
                root / rel,
                onerror=lambda exc: at_risk.add(os.path.relpath(exc.filename, root)),
            ):
                links = [d for d in dirnames if os.path.islink(Path(dirpath, d))]
                for name in [*filenames, *links]:
                    inner = Path(dirpath, name).relative_to(root).as_posix()
                    if not saved(inner):
                        at_risk.add(inner)
    return sorted(at_risk)


def _materialise_tree(scratch_dir: Path, repo_root: str, tree_sha: str) -> None:
    index_path = _reserve_shadow_index_path(scratch_dir)
    try:
        env = {**_shadow_env(scratch_dir, repo_root), "GIT_INDEX_FILE": str(index_path)}
        _run_git(["read-tree", tree_sha], cwd=repo_root, env=env)
        _run_git(
            ["checkout-index", "--all", "--force", f"--prefix={repo_root}/"],
            cwd=repo_root,
            env=env,
        )
    finally:
        index_path.unlink(missing_ok=True)


def _prune_stale_entries(
    repo_root: str, saved_entries: Iterable[str], target_entries: Iterable[str]
) -> None:
    # Delete only files the safety commit saved, before checkout changes the
    # tree. The kind is checked again so a path that changed since staging
    # (for example a parent that became a symlink) is never reached through.
    root = Path(repo_root)
    pruned = [
        entry
        for entry in set(saved_entries) - set(target_entries)
        if _workspace_path_kind(root, entry) == "file"
    ]
    for entry in pruned:
        (root / entry).unlink(missing_ok=True)
    _prune_empty_parents(root, pruned)


def _prune_empty_parents(repo_root: Path, entries: Iterable[str]) -> None:
    seen: set[Path] = set()
    for entry in entries:
        parent = (repo_root / entry).parent
        while parent != repo_root and parent not in seen:
            seen.add(parent)
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent


def _current_tree_sha(scratch_dir: Path, repo_root: str) -> str:
    index_path = _reserve_shadow_index_path(scratch_dir)
    try:
        env = {**_shadow_env(scratch_dir, repo_root), "GIT_INDEX_FILE": str(index_path)}
        _stage_workspace(env, repo_root)
        tree_result = _run_git(["write-tree"], cwd=repo_root, env=env)
    finally:
        index_path.unlink(missing_ok=True)
    return tree_result.stdout.strip()


class WorkspaceSnapshotStore:
    """Persistent shadow-git snapshots with undo/redo linear history."""

    def __init__(
        self,
        session_dir: str | Path,
        session_id: str,
        *,
        cap: int | None = None,
        storage_lease: WriterLease | None = None,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.session_id = session_id
        self.state_path = self.session_dir / SNAPSHOT_STATE_FILE
        home = self.session_dir.parent
        while home.name != "sessions" and home != home.parent:
            home = home.parent
        home = home.parent if home.name == "sessions" else self.session_dir.parent
        with ExitStack() as storage_ownership:
            self._storage_lease = storage_ownership.enter_context(
                storage_lease.retain() if storage_lease is not None else open_writer(home)
            )
            resolved_cap = DEFAULT_SNAPSHOT_CAP if cap is None else int(cap)
            if resolved_cap < 1:
                raise ValueError("workspace snapshot cap must be >= 1")
            self._cap = resolved_cap
            self._snapshots: list[WorkspaceSnapshot] = []
            self._current_id: str | None = None
            self._is_corrupt = False
            with session_root(self.session_dir.parent, create=True) as root_fd, child_directory(root_fd, self.session_dir.name, create=True):
                pass
            with ExitStack() as lease:
                _, self.directory_fd = lease.enter_context(
                    session_directory(
                        self.session_dir.parent,
                        self.session_dir.name,
                        lifetime=True,
                    )
                )
                self._load()
                self._release_lease = weakref.finalize(
                    self, release_later, self._close_leases, lease.pop_all(), self._storage_lease
                )
            storage_ownership.pop_all()

    def _load(self) -> None:
        try:
            raw = load_session_json(read_session_file(self.directory_fd, SNAPSHOT_STATE_FILE))
        except FileNotFoundError:
            return
        except ConversationIntegrityError:
            self._is_corrupt = True
            return
        if not isinstance(raw, dict):
            self._is_corrupt = True
            return
        snapshots = raw.get("snapshots", [])
        if not isinstance(snapshots, list):
            self._is_corrupt = True
            return
        for entry in snapshots:
            if not isinstance(entry, dict):
                self._is_corrupt = True
                continue
            try:
                snapshot = WorkspaceSnapshot.from_dict(entry)
            except ConversationIntegrityError:
                self._is_corrupt = True
                continue
            self._snapshots.append(snapshot)
        current_id = raw.get("current_id")
        if isinstance(current_id, str) and any(
            snap.id == current_id for snap in self._snapshots
        ):
            self._current_id = current_id
        elif current_id is not None:
            self._is_corrupt = True

    def _persist(self) -> None:
        # Forced navigation may update the in-memory cursor, but only explicit
        # reset may replace a corrupt manifest or discard its invalid rows.
        if self._is_corrupt:
            return
        payload = {
            "snapshots": [snapshot.to_dict() for snapshot in self._snapshots],
            "current_id": self._current_id,
        }
        self._storage_lease.publish_json(
            self.directory_fd,
            SNAPSHOT_STATE_FILE,
            mapping_mutations(payload, broad=("snapshots",)),
            write_session_file,
        )

    @staticmethod
    def _close_leases(directory_lease: ExitStack, storage_lease: WriterLease) -> None:
        directory_lease.close()
        storage_lease.close()

    def close(self) -> None:
        release_now(self._release_lease)

    @contextmanager
    def _shadow_workspace(self, *, write: bool = False):
        """Keep Git's path-based IO outside sessions; import/export via safe FDs."""
        lock_fd = open_session_file(self.directory_fd, ".workspace.lock", os.O_RDWR | os.O_CREAT)
        rank = shape_lock()
        rank.__enter__()
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            with tempfile.TemporaryDirectory(prefix="zeta-shadow-") as temporary:
                scratch = Path(temporary)
                with session_root(scratch) as scratch_fd:
                    if SHADOW_REPO_DIRNAME in os.listdir(self.directory_fd):
                        with child_directory(self.directory_fd, SHADOW_REPO_DIRNAME) as source_fd, child_directory(scratch_fd, SHADOW_REPO_DIRNAME, create=True) as destination_fd:
                            copy_session_tree(source_fd, destination_fd)
                    try:
                        yield scratch
                    finally:
                        if write and SHADOW_REPO_DIRNAME in os.listdir(scratch_fd):
                            self._publish_shadow(scratch)
        finally:
            os.close(lock_fd)
            rank.__exit__(None, None, None)

    def _publish_shadow(self, scratch: Path) -> None:
        with session_root(scratch) as scratch_fd, child_directory(scratch_fd, SHADOW_REPO_DIRNAME) as source_fd, child_directory(self.directory_fd, SHADOW_REPO_DIRNAME, create=True) as destination_fd:
            copy_session_tree(source_fd, destination_fd)

    @property
    def is_corrupt(self) -> bool:
        return self._is_corrupt

    @property
    def corruption_message(self) -> str:
        target = self.undo_target()
        target_note = ""
        if target is not None:
            resolution = self.resolve_restore_target(target)
            if resolution.status == "restorable":
                return SNAPSHOT_CORRUPTION_MESSAGE
            target_note = f"undo target {target.id} is {resolution.status}; "
        return (
            f"workspace snapshot state is corrupt; {target_note}"
            "no valid workspace snapshot is available for undo; "
            "use /checkpoint --reset to archive the corrupt "
            "manifest and reset snapshot state"
        )

    def resolve_restore_target(
        self, snapshot: WorkspaceSnapshot
    ) -> WorkspaceRestoreResolution:
        """Resolve restore inputs without writing refs, files, or the cursor.

        Row schema validation happens on load. A supported conversation-only
        row is valid even though workspace navigation cannot restore it.
        Restore, reset, and corruption advice all use this resolution.
        """

        if snapshot.mode == SNAPSHOT_MODE_UNAVAILABLE:
            return WorkspaceRestoreResolution("unavailable-by-design")
        try:
            repo_root = snapshot.repo_root
            actual_root = git_repo_root(repo_root) if repo_root else None
            if (
                actual_root is None
                or Path(actual_root).resolve() != Path(repo_root).resolve()
            ):
                raise WorkspaceSnapshotError(
                    "snapshot restore root is not a Git working tree"
                )
            with self._shadow_workspace() as scratch:
                env = {"GIT_DIR": str(_shadow_dir(scratch))}
                ref = f"{SNAPSHOT_REF_NAMESPACE}/{snapshot.id}"
                commit = _run_git(
                    ["rev-parse", "--verify", f"{ref}^{{commit}}"],
                    cwd=scratch,
                    env=env,
                ).stdout.strip()
                if commit != snapshot.commit_sha:
                    raise WorkspaceSnapshotError(
                        f"snapshot ref {ref} does not match its commit"
                    )
                tree = _run_git(
                    ["rev-parse", "--verify", f"{commit}^{{tree}}"],
                    cwd=scratch,
                    env=env,
                ).stdout.strip()
                if tree != snapshot.tree_sha:
                    raise WorkspaceSnapshotError(
                        f"snapshot ref {ref} does not match its tree"
                    )
                _run_git(
                    ["rev-list", "--objects", "--missing=error", commit],
                    cwd=scratch,
                    env=env,
                )
        except (WorkspaceSnapshotError, OSError, ValueError) as exc:
            return WorkspaceRestoreResolution("damaged", reason=str(exc))
        return WorkspaceRestoreResolution("restorable", repo_root=repo_root, tree_sha=tree)

    def reset_corruption(self) -> None:
        """Archive the original manifest, then persist only validated rows."""

        valid = [
            snapshot
            for snapshot in self._snapshots
            if self.resolve_restore_target(snapshot).status != "damaged"
        ]
        if not self._is_corrupt and valid == self._snapshots:
            return
        archive = f"workspace_snapshots.corrupt.{uuid.uuid4().hex}.json"
        write_session_file(self.directory_fd, archive, read_session_file(self.directory_fd, SNAPSHOT_STATE_FILE))
        self._snapshots = valid
        if not any(snapshot.id == self._current_id for snapshot in valid):
            self._current_id = None
        self._is_corrupt = False
        try:
            os.unlink(SNAPSHOT_STATE_FILE, dir_fd=self.directory_fd)
            self._persist()
        except OSError:
            self._is_corrupt = True
            raise

    @property
    def snapshots(self) -> tuple[WorkspaceSnapshot, ...]:
        return tuple(self._snapshots)

    @property
    def current_id(self) -> str | None:
        return self._current_id

    @property
    def cap(self) -> int:
        return self._cap

    def current(self) -> WorkspaceSnapshot | None:
        if self._current_id is None:
            return None
        return self.by_id(self._current_id)

    def by_id(self, snapshot_id: str) -> WorkspaceSnapshot | None:
        for snapshot in self._snapshots:
            if snapshot.id == snapshot_id:
                return snapshot
        return None

    def by_checkpoint(self, checkpoint_entry_id: str) -> WorkspaceSnapshot | None:
        for snapshot in self._snapshots:
            if snapshot.checkpoint_entry_id == checkpoint_entry_id:
                return snapshot
        return None

    def take(
        self,
        cwd: str | Path,
        *,
        label: str,
        checkpoint_entry_id: str | None = None,
    ) -> WorkspaceSnapshot:
        """Capture the current working tree as a shadow-git snapshot."""

        if self._is_corrupt:
            raise WorkspaceSnapshotError(self.corruption_message)
        repo_root = git_repo_root(cwd)
        snapshot_id = uuid.uuid4().hex
        if repo_root is None:
            snapshot = WorkspaceSnapshot(
                id=snapshot_id,
                created_at=_now(),
                mode=SNAPSHOT_MODE_UNAVAILABLE,
                commit_sha=None,
                tree_sha=None,
                size_bytes=0,
                file_count=0,
                repo_root=None,
                label=label,
                checkpoint_entry_id=checkpoint_entry_id,
            )
        else:
            with self._shadow_workspace(write=True) as scratch:
                commit_sha, tree_sha, size_bytes, file_count = _write_shadow_commit(
                    scratch, repo_root, label
                )
                _pin_ref(scratch, snapshot_id, commit_sha)
            snapshot = WorkspaceSnapshot(
                id=snapshot_id,
                created_at=_now(),
                mode=SNAPSHOT_MODE_GIT,
                commit_sha=commit_sha,
                tree_sha=tree_sha,
                size_bytes=size_bytes,
                file_count=file_count,
                repo_root=repo_root,
                label=label,
                checkpoint_entry_id=checkpoint_entry_id,
            )
        # Drop the redo tail only after the new snapshot is pinned, and its
        # refs only after the manifest stops naming it.
        dropped = self._truncate_tail_from_current()
        self._snapshots.append(snapshot)
        self._current_id = snapshot.id
        dropped += self._enforce_cap()
        self._persist()
        for old in dropped:
            self._delete_snapshot_ref(old)
        return snapshot

    def restore(
        self, snapshot_id: str, *, force: bool = False
    ) -> WorkspaceSnapshot:
        if self._is_corrupt and not force:
            raise WorkspaceSnapshotError(self.corruption_message)
        snapshot = self.by_id(snapshot_id)
        if snapshot is None:
            raise WorkspaceSnapshotError(f"snapshot not found: {snapshot_id}")
        resolution = self.resolve_restore_target(snapshot)
        if resolution.status == "damaged":
            raise WorkspaceSnapshotError(resolution.reason)
        if resolution.status == "restorable":
            assert resolution.repo_root is not None and resolution.tree_sha is not None
            with self._shadow_workspace(write=True) as scratch:
                _restore_from_tree(scratch, resolution.repo_root, resolution.tree_sha, lambda: self._publish_shadow(scratch))
        self._current_id = snapshot.id
        self._persist()
        return snapshot

    def check_restore(self, snapshot: WorkspaceSnapshot) -> None:
        """Raise WorkspaceRestoreRefused when restoring ``snapshot`` would be refused.

        Read-only, so a caller can refuse before it writes anything else.
        A target that is not restorable has nothing to refuse here.
        """

        resolution = self.resolve_restore_target(snapshot)
        if resolution.status != "restorable":
            return
        assert resolution.repo_root is not None and resolution.tree_sha is not None
        with self._shadow_workspace() as scratch:
            _check_restore(scratch, resolution.repo_root, resolution.tree_sha)

    def set_current(self, snapshot_id: str | None) -> None:
        if snapshot_id is not None and self.by_id(snapshot_id) is None:
            raise WorkspaceSnapshotError(f"snapshot not found: {snapshot_id}")
        self._current_id = snapshot_id
        self._persist()

    def is_dirty(self, cwd: str | Path) -> bool:
        """Return True when the working tree differs or cannot be verified clean."""

        return self.dirty_paths(cwd) is not None

    def dirty_paths(self, cwd: str | Path) -> tuple[str, ...] | None:
        """Return the paths changed since the reference snapshot, or None when clean.

        Falls back to the latest git snapshot when ``current_id`` is missing
        or stale. An absent reference or failed comparison must not bypass
        the dirty guard: it is dirty with no known paths (an empty tuple).
        """

        if self._is_corrupt:
            return ()
        reference = self.current()
        if reference is None or reference.mode != SNAPSHOT_MODE_GIT:
            reference = next(
                (
                    snap
                    for snap in reversed(self._snapshots)
                    if snap.mode == SNAPSHOT_MODE_GIT
                ),
                None,
            )
        if reference is None or reference.tree_sha is None:
            return ()
        repo_root = reference.repo_root or git_repo_root(cwd)
        if repo_root is None:
            return ()
        try:
            with self._shadow_workspace(write=True) as scratch:
                current_tree = _current_tree_sha(scratch, repo_root)
                if current_tree == reference.tree_sha:
                    return None
                changed = _run_git(
                    ["diff-tree", "-r", "--name-only", "-z", reference.tree_sha, current_tree],
                    cwd=repo_root,
                    env=_shadow_ref_env(scratch),
                )
        except WorkspaceSnapshotError:
            return ()
        return tuple(entry for entry in changed.stdout.split("\x00") if entry)

    def undo_target(self) -> WorkspaceSnapshot | None:
        if self._current_id is None:
            if self._snapshots:
                return self._snapshots[-1]
            return None
        try:
            index = next(
                i
                for i, snap in enumerate(self._snapshots)
                if snap.id == self._current_id
            )
        except StopIteration:
            return None
        if index == 0:
            return None
        return self._snapshots[index - 1]

    def redo_target(self) -> WorkspaceSnapshot | None:
        if self._current_id is None:
            return None
        try:
            index = next(
                i
                for i, snap in enumerate(self._snapshots)
                if snap.id == self._current_id
            )
        except StopIteration:
            return None
        if index + 1 >= len(self._snapshots):
            return None
        return self._snapshots[index + 1]

    def _truncate_tail_from_current(self) -> list[WorkspaceSnapshot]:
        """Drop any snapshots after ``_current_id`` so /undo can't jump to them."""

        if self._current_id is None or not self._snapshots:
            return []
        try:
            index = next(
                i
                for i, snap in enumerate(self._snapshots)
                if snap.id == self._current_id
            )
        except StopIteration:
            return []
        tail = self._snapshots[index + 1 :]
        self._snapshots = self._snapshots[: index + 1]
        return tail

    def _enforce_cap(self) -> list[WorkspaceSnapshot]:
        if len(self._snapshots) <= self._cap:
            return []
        overflow = len(self._snapshots) - self._cap
        dropped = self._snapshots[:overflow]
        self._snapshots = self._snapshots[overflow:]
        if self._current_id is not None and not any(
            snap.id == self._current_id for snap in self._snapshots
        ):
            # The current snapshot was the one we dropped; anchor to the
            # oldest survivor so undo/redo remain coherent.
            self._current_id = self._snapshots[0].id if self._snapshots else None
        return dropped

    def _delete_snapshot_ref(self, snapshot: WorkspaceSnapshot) -> None:
        if snapshot.mode != SNAPSHOT_MODE_GIT:
            return
        with self._shadow_workspace(write=True) as scratch:
            _delete_shadow_ref(scratch, f"{SNAPSHOT_REF_NAMESPACE}/{snapshot.id}")
