"""Owned git worktrees at `<repo>/.worktrees/<name>`, one receipt per worktree.

A receipt (`<git common dir>/worktree-receipts/<name>.json`) records path, owner,
branch, base, head, created_at, and owner_pid. `create` adds the worktree on a
new branch and writes the receipt; `remove` deletes an owned worktree only when
every safety check passes and never forces. The branch always stays. A per-name
flock makes a concurrent create or remove of the same name fail at once.

A deferred removal moves the checked worktree to `.worktrees/.trash-<name>-<hex>`
(a rename: the name is free at once) and deletes it in a separate process, so the
caller does not wait for every file to be unlinked. `.trash-*` is never a valid name.

Depends only on the stdlib and `zeta.locking`: `scripts/worktree.py` imports it from
the checkout's `src/`, so it runs without the zeta install. `child` holds the agent tool's side (create for a child, release at its end).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import secrets
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal, NamedTuple

from ..locking import open_created

REFUSED, USAGE = 1, 2
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RECEIPT_KEYS = ("path", "owner", "branch")
GIT_TIMEOUT = 120
_HEX_CHARS = frozenset("0123456789abcdef")
_MAX_RECEIPT_BYTES = 65_536
_CONFIG_LOCK_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.23, 0.25)
_LOGGER = logging.getLogger(__name__)
TRASH_PREFIX = ".trash-"


class Refused(Exception):
    def __init__(self, message: str, code: int = REFUSED) -> None:
        super().__init__(message)
        self.code = code


class WorktreeRecoveryError(Refused):
    """Typed classification refusal for reserved worktree recovery; never mutates."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message, REFUSED)
        self.reason_code = reason_code


class ResolvedRepository(NamedTuple):
    root: Path
    common_dir: Path
    device: int
    inode: int


class ReservedTarget(NamedTuple):
    repository: ResolvedRepository
    name: str
    path: Path
    branch: str
    base_sha: str
    base: str | None = None


class RegisteredWorktree(NamedTuple):
    path: Path
    head: str | None
    branch: str | None
    detached: bool
    bare: bool
    prunable: bool


class ReservedCreateResult(NamedTuple):
    outcome: Literal["created", "adopted_without_receipt", "adopted_with_receipt"]
    receipt: dict[str, Any]


def _is_hex_sha(value: object) -> bool:
    return type(value) is str and len(value) in (40, 64) and all(ch in _HEX_CHARS for ch in value)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _verify_safe_directory(
    path: Path, *, expected_identity: tuple[int, int] | None = None, label: str
) -> os.stat_result:
    text = str(path)
    if not path.is_absolute() or os.path.normpath(text) != text:
        raise WorktreeRecoveryError("repository_unavailable", f"{label} is not a normalized absolute path")
    if os.path.realpath(text) != text:
        raise WorktreeRecoveryError("repository_unavailable", f"{label} traverses a symbolic link")
    try:
        fd = os.open(
            text,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
        )
    except OSError as exc:
        raise WorktreeRecoveryError("repository_unavailable", f"{label} is unavailable: {exc}") from None
    try:
        info = os.fstat(fd)
    finally:
        os.close(fd)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or (info.st_mode & 0o002) != 0:
        raise WorktreeRecoveryError("repository_unavailable", f"{label} has unsafe ownership or permissions")
    if expected_identity is not None and (info.st_dev, info.st_ino) != expected_identity:
        raise WorktreeRecoveryError("repository_unavailable", f"{label} identity changed")
    return info


def _write_receipt_atomic(repo: Repo, name: str, receipt: dict[str, Any]) -> None:
    """Atomically publish and fsync one receipt file inside `<common_dir>/worktree-receipts`."""
    try:
        os.mkdir(repo.receipts, mode=0o755)
    except FileExistsError:
        pass
    dir_fd = os.open(
        repo.receipts,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
    )
    tmp_name = f".{name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    target_name = f"{name}.json"
    data = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
    try:
        os.set_inheritable(dir_fd, False)
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            0o644,
            dir_fd=dir_fd,
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                fd = -1
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        os.replace(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
    finally:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        os.close(dir_fd)


def git(cwd: Path, *args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise Refused(f"git {' '.join(args)} timed out after {GIT_TIMEOUT}s") from None
    if proc.returncode:
        raise Refused(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _git_optional(cwd: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise Refused(f"git {' '.join(args)} timed out after {GIT_TIMEOUT}s") from None
    return proc.stdout if proc.returncode == 0 else None


def _base_remote(repo: Repo, base: str | None) -> str | None:
    """Resolve the remote for `base`: remote-tracking or tracked local ref's remote, sole remote, or None."""
    remotes = [line.strip() for line in git(repo.root, "remote").splitlines() if line.strip()]
    if not remotes:
        return None
    if base:
        full_ref = (_git_optional(repo.root, "rev-parse", "--symbolic-full-name", base) or "").strip()
        if full_ref.startswith("refs/remotes/"):
            rest = full_ref.removeprefix("refs/remotes/")
            for remote in sorted(remotes, key=len, reverse=True):
                if rest.startswith(f"{remote}/"):
                    return remote
        elif full_ref.startswith("refs/heads/"):
            local_branch = full_ref.removeprefix("refs/heads/")
            tracked = (_git_optional(repo.root, "config", "--get", f"branch.{local_branch}.remote") or "").strip()
            if tracked in remotes:
                return tracked
    return remotes[0] if len(remotes) == 1 else None


def _is_config_lock_error(message: str) -> bool:
    lower = message.lower()
    return "could not lock config file" in lower or "config.lock" in lower


def _git_config_set(repo: Repo, key: str, value: str) -> bool:
    for attempt in range(len(_CONFIG_LOCK_RETRY_DELAYS) + 1):
        try:
            git(repo.root, "config", key, value)
            return True
        except (Refused, OSError) as exc:
            if attempt < len(_CONFIG_LOCK_RETRY_DELAYS) and _is_config_lock_error(str(exc)):
                jitter = 0.8 + 0.4 * (secrets.randbelow(1000) / 1000)
                time.sleep(_CONFIG_LOCK_RETRY_DELAYS[attempt] * jitter)
                continue
            _LOGGER.warning("failed to set git config %s=%s in %s: %s", key, value, repo.root, exc)
            return False
    return False


def _set_branch_upstream(repo: Repo, branch: str, base: str | None) -> None:
    """Best-effort: configure branch.<b>.remote and branch.<b>.merge so plain `git push` works without `-u`."""
    try:
        remote = _base_remote(repo, base)
    except (Refused, OSError) as exc:
        _LOGGER.warning("failed to resolve base remote for %s in %s: %s", branch, repo.root, exc)
        return
    if remote is None:
        return
    if not _git_config_set(repo, f"branch.{branch}.remote", remote):
        return
    _git_config_set(repo, f"branch.{branch}.merge", f"refs/heads/{branch}")


class Repo:
    """The repository that contains `cwd`: its main checkout and its git common dir."""

    def __init__(self, cwd: Path) -> None:
        try:
            common = git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
        except (Refused, OSError):
            raise Refused(f"{cwd} is not inside a checkout of a git repository", USAGE) from None
        self.common = Path(common).resolve()
        if self.common.name != ".git":
            raise Refused(f"{self.common} is not a .git directory of a checkout", USAGE)
        self.root = self.common.parent
        self.receipts = self.common / "worktree-receipts"

    @classmethod
    def from_verified(
        cls, root: Path, common_dir: Path, *, device: int, inode: int
    ) -> Repo:
        """Reopen a reserved repository without following links or consulting bash cwd."""
        if common_dir.name != ".git" or common_dir.parent != root:
            raise WorktreeRecoveryError(
                "repository_unavailable", f"{common_dir} is not {root}/.git"
            )
        _verify_safe_directory(
            common_dir, expected_identity=(device, inode), label="repository common_dir"
        )
        _verify_safe_directory(root, label="repository root")
        try:
            resolved_common = Path(
                git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
            ).resolve()
            common_stat = os.stat(resolved_common, follow_symlinks=False)
        except (Refused, OSError):
            raise WorktreeRecoveryError(
                "repository_unavailable", f"{root} is not a valid git checkout"
            ) from None
        if resolved_common != common_dir or (common_stat.st_dev, common_stat.st_ino) != (device, inode):
            raise WorktreeRecoveryError(
                "repository_unavailable", f"{root} resolved to a different git common directory"
            )
        repo = object.__new__(cls)
        repo.common = common_dir
        repo.root = root
        repo.receipts = common_dir / "worktree-receipts"
        return repo

    def identity(self) -> ResolvedRepository:
        """Capture verified `(root, common_dir, device, inode)` without mutating the repository."""
        common_info = _verify_safe_directory(self.common, label="repository common_dir")
        _verify_safe_directory(self.root, label="repository root")
        return ResolvedRepository(
            root=self.root,
            common_dir=self.common,
            device=common_info.st_dev,
            inode=common_info.st_ino,
        )

    def path(self, name: str) -> Path:
        if not NAME.fullmatch(name):
            raise Refused(f"bad worktree name {name!r}: use letters, digits, '.', '_', '-'", USAGE)
        return self.root / ".worktrees" / name

    def receipt(self, name: str) -> Path:
        return self.receipts / f"{name}.json"

    def read_receipt(self, name: str) -> dict | None:
        """The receipt, None when absent; Refused when it is not a JSON object with string path, owner, branch."""
        try:
            receipt = json.loads(self.receipt(name).read_text())
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeDecodeError) as error:
            raise Refused(f"receipt {self.receipt(name)} is invalid ({error}); fix or delete it by hand") from None
        if not isinstance(receipt, dict) or not all(isinstance(receipt.get(k), str) for k in RECEIPT_KEYS):
            keys = ", ".join(RECEIPT_KEYS)
            raise Refused(f"receipt {self.receipt(name)} is invalid (needs string {keys}); fix or delete it by hand")
        return receipt

    def read_receipt_strict(self, name: str) -> tuple[bool, dict[str, Any] | None]:
        """Strict no-follow receipt read for recovery; raises WorktreeRecoveryError on unsafe/corrupt receipts."""
        try:
            dir_fd = os.open(
                self.receipts,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            )
        except FileNotFoundError:
            return False, None
        except OSError as exc:
            raise WorktreeRecoveryError("receipt_mismatch", f"receipt directory is unsafe: {exc}") from None
        try:
            try:
                fd = os.open(
                    f"{name}.json",
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=dir_fd,
                )
            except FileNotFoundError:
                return False, None
            except OSError as exc:
                raise WorktreeRecoveryError("receipt_mismatch", f"receipt {name} is unsafe: {exc}") from None
            try:
                info = os.fstat(fd)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or (info.st_mode & 0o002) != 0
                    or info.st_size > _MAX_RECEIPT_BYTES
                ):
                    raise WorktreeRecoveryError("receipt_mismatch", f"receipt {name} failed file safety checks")
                with os.fdopen(fd, "rb") as stream:
                    fd = -1
                    raw = stream.read(_MAX_RECEIPT_BYTES + 1)
                if len(raw) > _MAX_RECEIPT_BYTES:
                    raise WorktreeRecoveryError("receipt_mismatch", f"receipt {name} exceeds size bound")
                try:
                    receipt = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
                except (UnicodeError, ValueError) as exc:
                    raise WorktreeRecoveryError("receipt_mismatch", f"receipt {name} is invalid JSON: {exc}") from None
                if type(receipt) is not dict or not all(type(receipt.get(k)) is str for k in RECEIPT_KEYS):
                    raise WorktreeRecoveryError("receipt_mismatch", f"receipt {name} is missing required string fields")
                return True, receipt
            finally:
                if fd >= 0:
                    os.close(fd)
        finally:
            os.close(dir_fd)

    @contextlib.contextmanager
    def locked(self, name: str) -> Iterator[None]:
        """Hold the per-name flock; a second holder fails at once. A killed holder frees it."""
        self.receipts.mkdir(exist_ok=True)
        dir_fd = os.open(
            self.receipts,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            fd = open_created(
                f"{name}.lock",
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0),
                0o644,
                dir_fd=dir_fd,
            )
            os.set_inheritable(fd, False)
        finally:
            os.close(dir_fd)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise Refused(f"lock file for {name} is not a regular unshared file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Refused(f"another prepare or cleanup of {name} is running") from None
            yield
        finally:
            os.close(fd)

    def registered_details(self) -> dict[Path, RegisteredWorktree]:
        """Detailed registered worktrees parsed from `git worktree list --porcelain -z`."""
        raw = git(self.root, "worktree", "list", "--porcelain", "-z")
        out: dict[Path, RegisteredWorktree] = {}
        for block in raw.split("\x00\x00"):
            lines = [line for line in block.split("\x00") if line]
            if not lines:
                continue
            path_str: str | None = None
            head: str | None = None
            branch: str | None = None
            detached = False
            bare = False
            prunable = False
            for line in lines:
                key, _, value = line.partition(" ")
                if key == "worktree":
                    path_str = value
                elif key == "HEAD":
                    head = value
                elif key == "branch":
                    branch = value
                elif key == "detached":
                    detached = True
                elif key == "bare":
                    bare = True
                elif key == "prunable":
                    prunable = True
            if path_str is not None:
                resolved = Path(path_str).resolve()
                out[resolved] = RegisteredWorktree(
                    path=resolved,
                    head=head,
                    branch=branch,
                    detached=detached,
                    bare=bare,
                    prunable=prunable,
                )
        return out

    def registered(self) -> dict[Path, str | None]:
        """Registered worktree paths and their branch ref (None when detached)."""
        return {path: entry.branch for path, entry in self.registered_details().items()}

    def state(self, receipt: dict) -> str:
        """gone: not registered and nothing at the path; missing: registered without its directory, or
        something unregistered at the path."""
        path = Path(receipt["path"]).resolve()
        registered = self.registered()
        if path not in registered:
            return "missing" if path.exists() else "gone"
        if not path.is_dir():
            return "missing"
        if registered[path] != f"refs/heads/{receipt['branch']}":
            return "mismatched"
        return "dirty" if git(path, "status", "--porcelain", "--untracked-files=all") else "present"


def exclude_from_spotlight(directory: Path, *, create: bool = False) -> None:
    """On Darwin, mark a managed directory without following links or changing an existing marker."""
    if sys.platform != "darwin":
        return
    marker = ".metadata_never_index"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent = directory.parent
        if parent.resolve() != parent:
            raise OSError("parent traverses a symbolic link")
        parent_fd = os.open(parent, flags)
        try:
            if create:
                try:
                    os.mkdir(directory.name, dir_fd=parent_fd)
                except FileExistsError:
                    pass
            fd = os.open(directory.name, flags, dir_fd=parent_fd)
            try:
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or info.st_dev != os.fstat(parent_fd).st_dev:
                    raise OSError("directory is not owned by this user or is on a different device")
                try:
                    os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=fd))
                except FileExistsError:
                    existing = os.stat(marker, dir_fd=fd, follow_symlinks=False)
                    if not stat.S_ISREG(existing.st_mode) or existing.st_size != 0:
                        raise OSError(f"{marker} is not an empty regular file") from None
            finally:
                os.close(fd)
        finally:
            os.close(parent_fd)
    except OSError as exc:
        logging.getLogger(__name__).warning("could not mark %s for Spotlight exclusion: %s", directory, exc)


def create(
    repo: Repo, name: str, *, branch: str, base: str, owner: str, owner_pid: int,
    verify: Callable[[Path], dict] | None = None,
) -> dict:
    """Add `<repo>/.worktrees/<name>` on a new branch from base and write its receipt.

    A refusal before `git worktree add` creates nothing. verify(path) runs after the add and
    returns extra receipt fields; when it raises, the worktree stays without a receipt (an orphan).
    """
    path = repo.path(name)
    with repo.locked(name):
        if repo.read_receipt(name) is not None:
            raise Refused(f"{name} already has a receipt; clean it up first")
        if path.parent.is_symlink():
            raise Refused(f"{path.parent} is a symbolic link")
        if path.exists() or path.is_symlink():
            raise Refused(f"{path} already exists without a receipt; this command does not touch it")
        base_sha = git(repo.root, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
        exclude_from_spotlight(path.parent, create=True)
        git(repo.root, "worktree", "add", "-b", branch, str(path), base_sha)
        _set_branch_upstream(repo, branch, base)
        extra = verify(path) if verify is not None else {}
        receipt = {
            "name": name,
            "path": str(path),
            "owner": owner,
            "branch": branch,
            "base": base_sha,
            "head": git(path, "rev-parse", "HEAD").strip(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **extra,
            "owner_pid": owner_pid,
        }
        _write_receipt_atomic(repo, name, receipt)
    return receipt


def resolve_repository_root(value: str) -> Repo:
    """The repository whose main checkout root is exactly `value`; Refused for any other path. Blocks on git."""
    refused = Refused(f"{value} is not the root of a git checkout", USAGE)
    try:
        if not os.path.isabs(value) or os.path.normpath(value) != value or os.path.realpath(value) != value:
            raise refused
        if not os.path.isdir(value):
            raise refused
    except ValueError:
        raise refused from None
    root = Path(value)
    repo = Repo(root)
    # Subdirectories and linked worktrees map to another root; a bare repository named `.git` has no toplevel.
    if repo.root != root:
        raise refused
    try:
        toplevel = git(root, "rev-parse", "--show-toplevel").strip()
    except (Refused, OSError):
        raise refused from None
    if toplevel != value:
        raise refused
    try:
        repo.identity()
    except WorktreeRecoveryError:
        raise refused from None
    return repo


def resolve_worktree_target(repo: Repo, *, name: str, base: str, branch: str) -> ReservedTarget:
    """Resolve immutable repository identity, exact path, branch, and base SHA without mutation."""
    target_path = repo.path(name)
    git(repo.root, "check-ref-format", "--branch", branch)
    base_sha = git(repo.root, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
    if not _is_hex_sha(base_sha):
        raise Refused(f"resolved base {base_sha!r} is not a valid commit SHA")
    identity = repo.identity()
    return ReservedTarget(
        repository=identity,
        name=name,
        path=target_path,
        branch=branch,
        base_sha=base_sha,
        base=base,
    )


def _branch_exists(repo: Repo, branch: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
            cwd=repo.root,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise Refused(f"git show-ref timed out after {GIT_TIMEOUT}s") from None
    return proc.returncode == 0


def _verify_registered_worktree(
    repo: Repo,
    target: ReservedTarget,
    registered: dict[Path, RegisteredWorktree],
    *,
    require_head_at_base: bool,
) -> str:
    entry = registered.get(target.path)
    expected_ref = f"refs/heads/{target.branch}"
    if entry is None or entry.prunable or entry.bare or entry.detached or entry.branch != expected_ref:
        raise WorktreeRecoveryError(
            "worktree_mismatch",
            f"worktree registration at {target.path} does not match branch {target.branch!r}",
        )
    try:
        path_stat = os.lstat(target.path)
    except FileNotFoundError:
        raise WorktreeRecoveryError("worktree_mismatch", f"worktree directory {target.path} is missing") from None
    if not stat.S_ISDIR(path_stat.st_mode):
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path} is not a real directory")
    if os.path.realpath(str(target.path)) != str(target.path):
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path} traverses a symbolic link")
    try:
        git_file_stat = os.lstat(target.path / ".git")
    except FileNotFoundError:
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path} has no linked .git file") from None
    if not stat.S_ISREG(git_file_stat.st_mode):
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path}/.git is not a linked worktree file")
    try:
        wt_common = Path(
            git(target.path, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
        ).resolve()
        wt_common_stat = os.stat(wt_common, follow_symlinks=False)
        current_ref = git(target.path, "symbolic-ref", "--quiet", "HEAD").strip()
        head = git(target.path, "rev-parse", "--verify", "HEAD").strip()
    except (Refused, OSError) as exc:
        raise WorktreeRecoveryError("worktree_mismatch", f"cannot verify worktree {target.path}: {exc}") from None
    if wt_common != repo.common or (wt_common_stat.st_dev, wt_common_stat.st_ino) != (
        target.repository.device,
        target.repository.inode,
    ):
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path} belongs to a different repository")
    if current_ref != expected_ref:
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path} is on {current_ref!r}, not {expected_ref!r}")
    if not _is_hex_sha(head):
        raise WorktreeRecoveryError("worktree_mismatch", f"{target.path} HEAD {head!r} is invalid")
    if require_head_at_base and head != target.base_sha:
        raise WorktreeRecoveryError(
            "worktree_mismatch",
            f"{target.path} HEAD {head} does not match reserved base {target.base_sha}",
        )
    return head


def _receipt_matches_reservation(
    receipt: dict[str, Any], target: ReservedTarget, owner: str
) -> bool:
    if "name" in receipt and receipt["name"] != target.name:
        return False
    return (
        receipt.get("owner") == owner
        and receipt.get("path") == str(target.path)
        and receipt.get("branch") == target.branch
        and receipt.get("base") == target.base_sha
    )


def reserve_or_recover_worktree(
    target: ReservedTarget,
    *,
    owner: str,
    owner_pid: int,
    require_head_at_base: bool = True,
    after_worktree_add: Callable[[Path], None] | None = None,
) -> ReservedCreateResult:
    """Create or recover one reserved worktree using only the persisted reservation.

    Classifies strictly into:
    1. No side effect -> `git worktree add`, verify, publish receipt (`created`).
    2. Matching registered worktree without receipt -> publish receipt and adopt (`adopted_without_receipt`).
    3. Matching receipt and worktree -> adopt (`adopted_with_receipt`).
    4. Mismatch or ambiguous evidence -> raise `WorktreeRecoveryError` and touch/delete nothing.
    """
    expected_path = target.repository.root / ".worktrees" / target.name
    if target.path != expected_path:
        raise WorktreeRecoveryError(
            "worktree_mismatch",
            f"reserved path {target.path} does not match {expected_path}",
        )
    repo = Repo.from_verified(
        target.repository.root,
        target.repository.common_dir,
        device=target.repository.device,
        inode=target.repository.inode,
    )
    with repo.locked(target.name):
        worktrees_dir = repo.root / ".worktrees"
        try:
            wt_dir_stat = os.lstat(worktrees_dir)
        except FileNotFoundError:
            wt_dir_stat = None
        if wt_dir_stat is not None and not stat.S_ISDIR(wt_dir_stat.st_mode):
            raise WorktreeRecoveryError(
                "worktree_mismatch", f"{worktrees_dir} is not a real directory"
            )

        has_receipt, receipt = repo.read_receipt_strict(target.name)
        registered = repo.registered_details()
        try:
            path_stat = os.lstat(target.path)
        except FileNotFoundError:
            path_stat = None

        # Case 3: receipt exists -> verify receipt fields and registered worktree.
        if has_receipt:
            assert receipt is not None
            if not _receipt_matches_reservation(receipt, target, owner):
                raise WorktreeRecoveryError(
                    "receipt_mismatch",
                    f"receipt for {target.name} does not match reserved owner/path/branch/base",
                )
            _verify_registered_worktree(
                repo, target, registered, require_head_at_base=require_head_at_base
            )
            return ReservedCreateResult(outcome="adopted_with_receipt", receipt=receipt)

        # Case 1: no receipt, not registered, and no path on disk -> create from reserved SHA.
        if target.path not in registered and path_stat is None:
            if _branch_exists(repo, target.branch):
                raise WorktreeRecoveryError(
                    "worktree_mismatch",
                    f"branch {target.branch!r} already exists without reserved worktree",
                )
            exclude_from_spotlight(worktrees_dir, create=True)
            git(repo.root, "worktree", "add", "-b", target.branch, str(target.path), target.base_sha)
            _set_branch_upstream(repo, target.branch, target.base)
            if after_worktree_add is not None:
                after_worktree_add(target.path)
            after_registered = repo.registered_details()
            head = _verify_registered_worktree(
                repo, target, after_registered, require_head_at_base=True
            )
            created_receipt: dict[str, Any] = {
                "name": target.name,
                "path": str(target.path),
                "owner": owner,
                "branch": target.branch,
                "base": target.base_sha,
                "head": head,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "owner_pid": owner_pid,
            }
            _write_receipt_atomic(repo, target.name, created_receipt)
            return ReservedCreateResult(outcome="created", receipt=created_receipt)

        # Case 2: registered at target path without receipt -> adopt iff every fact matches.
        if target.path in registered:
            head = _verify_registered_worktree(
                repo, target, registered, require_head_at_base=True
            )
            if not (_git_optional(repo.root, "config", "--get", f"branch.{target.branch}.remote") or "").strip():
                _set_branch_upstream(repo, target.branch, target.base)
            adopted_receipt: dict[str, Any] = {
                "name": target.name,
                "path": str(target.path),
                "owner": owner,
                "branch": target.branch,
                "base": target.base_sha,
                "head": head,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "owner_pid": owner_pid,
            }
            _write_receipt_atomic(repo, target.name, adopted_receipt)
            return ReservedCreateResult(
                outcome="adopted_without_receipt", receipt=adopted_receipt
            )

        # Case 4: unregistered path on disk without receipt -> mismatch, never delete.
        raise WorktreeRecoveryError(
            "worktree_mismatch",
            f"{target.path} exists without git registration or receipt",
        )


def verify_existing_worktree(
    target: ReservedTarget,
    *,
    owner: str,
    require_head_at_base: bool = False,
) -> dict[str, Any]:
    """Verify an already-adopted worktree and receipt without ever creating or mutating."""
    expected_path = target.repository.root / ".worktrees" / target.name
    if target.path != expected_path:
        raise WorktreeRecoveryError(
            "worktree_mismatch",
            f"reserved path {target.path} does not match {expected_path}",
        )
    repo = Repo.from_verified(
        target.repository.root,
        target.repository.common_dir,
        device=target.repository.device,
        inode=target.repository.inode,
    )
    with repo.locked(target.name):
        has_receipt, receipt = repo.read_receipt_strict(target.name)
        if not has_receipt or receipt is None:
            raise WorktreeRecoveryError(
                "receipt_mismatch",
                f"expected receipt for adopted worktree {target.name} is missing",
            )
        if not _receipt_matches_reservation(receipt, target, owner):
            raise WorktreeRecoveryError(
                "receipt_mismatch",
                f"receipt for {target.name} does not match reserved owner/path/branch/base",
            )
        registered = repo.registered_details()
        _verify_registered_worktree(
            repo, target, registered, require_head_at_base=require_head_at_base
        )
        return receipt


def is_trash(repo: Repo, path: Path) -> bool:
    """A worktree moved aside by a deferred removal; it passed the removal checks and is not live."""
    return path.parent == repo.root / ".worktrees" and path.name.startswith(TRASH_PREFIX)


def _check_release_path(path: Path) -> None:
    """Allow a directory or true absence beneath the canonical repo root, without following links."""
    try:
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise Refused(f"refusing: cannot safely open {path.parent}: {exc.strerror or exc}") from exc
    try:
        info = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    finally:
        os.close(parent_fd)
    if not stat.S_ISDIR(info.st_mode):
        raise Refused(f"refusing: {path} is not a real directory")


def remove(
    repo: Repo,
    name: str,
    apply: bool,
    allowed: Callable[[dict, str], None],
    *,
    automatic_release: bool = False,
    defer_delete: bool = False,
) -> str:
    """The checks every removal shares; allowed(receipt, state) raises Refused for the caller's own refusals.

    Automatic release also refuses ambiguous paths and ignored data. defer_delete moves the checked
    worktree to trash and deletes it in a background process; when the move fails, it removes
    synchronously as without it. Returns what was (or would be) done.
    """
    path = repo.path(name)
    no_receipt = f"{name} has no receipt; this command does not touch worktrees it did not prepare"
    # check before the lock so a receipt-less name gets no lock file (list reads lock files as prepare attempts)
    if repo.read_receipt(name) is None:
        raise Refused(no_receipt)
    trash: Path | None = None
    with repo.locked(name):
        receipt = repo.read_receipt(name)
        if receipt is None:
            raise Refused(no_receipt)
        if Path(receipt.get("path", "")) != path:
            raise Refused(f"receipt path {receipt.get('path')!r} is not {path}")
        if automatic_release:
            # state() resolves paths, so a dangling link could otherwise look genuinely gone.
            _check_release_path(path)
        state = repo.state(receipt)
        allowed(receipt, state)
        if state == "gone":
            # e.g. a removal killed between `git worktree remove` and the receipt delete
            if not apply:
                return f"dry run: {path} is gone and not registered; would delete only its receipt; add --apply"
            repo.receipt(name).unlink()
            return f"{path} is gone and not registered; deleted its receipt"
        if state != "present":
            details = {
                "missing": f"{path} is not a registered worktree directory (moved, deleted, or prunable)",
                "mismatched": f"{path} is not on branch {receipt['branch']}",
                "dirty": f"{path} has tracked changes or untracked files",
            }
            raise Refused(f"refusing: {details[state]}")
        # .worktrees/ is gitignored, so `git status` does not see a worktree nested inside this one
        registered = repo.registered()
        nested = sorted(str(p) for p in registered if p != path.resolve() and p.is_relative_to(path.resolve()))
        if nested:
            raise Refused(f"refusing: {path} contains other worktrees: {', '.join(nested)}")
        if automatic_release and git(path, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory"):
            raise Refused(f"refusing: {path} contains ignored paths; explicit cleanup required")
        if not apply:
            return f"dry run: would remove {path} (branch {receipt['branch']} stays) and its receipt; add --apply"
        trash = _move_to_trash(repo, path, name) if defer_delete else None
        if trash is None:
            git(repo.root, "worktree", "remove", str(path))
        repo.receipt(name).unlink()
    if trash is not None:
        # leftovers of a crash between move and delete go with it (they passed the same checks)
        _delete_trash_later(repo, [trash, *sorted(p for p in registered if is_trash(repo, p))])
    return f"removed {path} and its receipt; branch {receipt['branch']} stays"


def _move_to_trash(repo: Repo, path: Path, name: str) -> Path | None:
    """Rename the checked worktree aside and detach its HEAD so its branch is free; None when git refuses the move."""
    trash = path.with_name(f"{TRASH_PREFIX}{name}-{secrets.token_hex(4)}")
    try:
        # refuses a locked worktree or one with submodules, as `git worktree remove` does
        git(repo.root, "worktree", "move", str(path), str(trash))
    except (Refused, OSError) as error:
        _LOGGER.info("deferred removal of %s falls back to a direct remove: %s", path, error)
        return None
    try:
        git(trash, "update-ref", "--no-deref", "HEAD", git(trash, "rev-parse", "HEAD").strip())
    except (Refused, OSError) as error:
        _LOGGER.warning("could not detach %s; its branch stays checked out until the delete ends: %s", trash, error)
    return trash


# The deferred delete process: <src> <repo root> <new trash> <leftover trash>... It imports this
# package from the parent's own checkout (-I ignores PYTHONPATH and the cwd; zeta/__init__ is lazy).
_SRC = Path(__file__).resolve().parents[2]
_DELETE_TRASH_CHILD = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from zeta.worktrees import _delete_trash_main; sys.exit(_delete_trash_main(sys.argv[2:]))"
)


def _delete_trash_later(repo: Repo, paths: list[Path]) -> None:
    """Delete trash worktrees in a process of its own session; a thread logs its failure.

    The process outlives this one when it exits first; a trash worktree it leaves is retried by the next deferred removal.
    """
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _DELETE_TRASH_CHILD, str(_SRC), str(repo.root), *map(str, paths)],
            cwd=repo.root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as error:
        _LOGGER.warning("could not start the delete of %s: %s", ", ".join(map(str, paths)), error)
        return

    def watch() -> None:
        _, err = proc.communicate()
        if proc.returncode:
            _LOGGER.warning("deferred worktree delete failed (exit %s): %s", proc.returncode, err.decode(errors="replace").strip())

    threading.Thread(target=watch, name="zeta-worktree-delete", daemon=True).start()


def _delete_trash(root: Path, trash: Path, *, sweep: bool) -> None:
    """Remove one trash worktree unless another process holds it; Refused when git keeps it.

    A sweep (a leftover of an earlier removal) keeps a trash git refuses without an error: it was
    reported when it was new, and `worktree.py list` still shows it.
    """
    if not (trash.parent == root / ".worktrees" and trash.name.startswith(TRASH_PREFIX)):
        raise Refused(f"{trash} is not a trash worktree of {root}")
    try:
        fd = os.open(trash, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return  # another delete owns it
        try:
            git(root, "worktree", "remove", str(trash))
        except Refused:
            # a killed delete can unlink trash/.git; git would then read the repository above it
            top = _git_optional(trash, "rev-parse", "--show-toplevel")
            if top is None or Path(top.strip()).resolve() != trash.resolve():
                raise Refused(f"{trash} has no git metadata of its own; kept") from None
            # a delete killed part way leaves only deleted tracked files: nothing is lost by finishing it
            changes = git(trash, "status", "--porcelain", "--untracked-files=all").splitlines()
            if changes and all(line.startswith(" D ") for line in changes):
                git(root, "worktree", "remove", "--force", str(trash))
            elif not sweep:
                raise
    finally:
        os.close(fd)


def _delete_trash_main(argv: list[str]) -> int:
    root, *paths = argv
    failed = 0
    for index, path in enumerate(paths):
        try:
            _delete_trash(Path(root), Path(path), sweep=index > 0)
        except (Refused, OSError) as error:
            failed = 1
            try:
                print(f"{path} kept: {error}", file=sys.stderr)
            except OSError:
                pass  # the owner exited and closed the pipe; the next deferred removal retries
    return failed


def remove_finished(repo: Repo, name: str, owner: str) -> None:
    """Release a clean owned worktree without ignored data, at its base or with pushed HEAD.

    Refused names the reason the worktree stays.
    """
    path = repo.path(name)

    def finished(receipt: dict, state: str) -> None:
        if receipt.get("owner") != owner:
            raise Refused(f"owned by {receipt.get('owner')!r}, not {owner!r}")
        if state != "present":
            return  # remove refuses every state but present and gone
        if path.resolve() != path:
            raise Refused(f"refusing: {path} traverses a symbolic link")
        head = git(path, "rev-parse", "HEAD").strip()
        if head == receipt.get("base"):
            return
        unpushed = int(git(path, "rev-list", "--count", "HEAD", "--not", "--remotes").strip() or "0")
        if unpushed:
            noun = "commit" if unpushed == 1 else "commits"
            raise Refused(f"{unpushed} unpushed {noun} on {receipt['branch']}")

    remove(repo, name, True, finished, automatic_release=True, defer_delete=True)

