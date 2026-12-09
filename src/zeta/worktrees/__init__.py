"""Owned git worktrees at `<repo>/.worktrees/<name>`, one receipt per worktree.

A receipt (`<git common dir>/worktree-receipts/<name>.json`) records path, owner,
branch, base, head, created_at, and owner_pid. `create` adds the worktree on a
new branch and writes the receipt; `remove` deletes an owned worktree only when
every safety check passes and never forces. The branch always stays. A per-name
flock makes a concurrent create or remove of the same name fail at once.

Standard library only: `scripts/worktree.py` loads this file by path, so it runs
without the zeta install. `child` holds the agent tool's side (create for a child, release at its end).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

REFUSED, USAGE = 1, 2
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RECEIPT_KEYS = ("path", "owner", "branch")
GIT_TIMEOUT = 120


class Refused(Exception):
    def __init__(self, message: str, code: int = REFUSED) -> None:
        super().__init__(message)
        self.code = code


def git(cwd: Path, *args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise Refused(f"git {' '.join(args)} timed out after {GIT_TIMEOUT}s") from None
    if proc.returncode:
        raise Refused(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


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

    @contextlib.contextmanager
    def locked(self, name: str) -> Iterator[None]:
        """Hold the per-name flock; a second holder fails at once. A killed holder frees it."""
        self.receipts.mkdir(exist_ok=True)
        fd = os.open(self.receipts / f"{name}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Refused(f"another prepare or cleanup of {name} is running") from None
            yield
        finally:
            os.close(fd)

    def registered(self) -> dict[Path, str | None]:
        """Registered worktree paths and their branch ref (None when detached)."""
        out: dict[Path, str | None] = {}
        for block in git(self.root, "worktree", "list", "--porcelain").split("\n\n"):
            fields = dict(line.partition(" ")[::2] for line in block.splitlines())
            if "worktree" in fields:
                out[Path(fields["worktree"]).resolve()] = fields.get("branch")
        return out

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
        if path.exists():
            raise Refused(f"{path} already exists without a receipt; this command does not touch it")
        base_sha = git(repo.root, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
        git(repo.root, "worktree", "add", "-b", branch, str(path), base_sha)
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
        tmp = repo.receipt(name).with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        os.replace(tmp, repo.receipt(name))
    return receipt


def remove(repo: Repo, name: str, apply: bool, allowed: Callable[[dict, str], None]) -> str:
    """The checks every removal shares; allowed(receipt, state) raises Refused for the caller's own refusals.

    Returns what was done (or, without apply, what would be done).
    """
    path = repo.path(name)
    no_receipt = f"{name} has no receipt; this command does not touch worktrees it did not prepare"
    # check before the lock so a receipt-less name gets no lock file (list reads lock files as prepare attempts)
    if repo.read_receipt(name) is None:
        raise Refused(no_receipt)
    with repo.locked(name):
        receipt = repo.read_receipt(name)
        if receipt is None:
            raise Refused(no_receipt)
        if Path(receipt.get("path", "")) != path:
            raise Refused(f"receipt path {receipt.get('path')!r} is not {path}")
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
        nested = sorted(str(p) for p in repo.registered() if p != path.resolve() and p.is_relative_to(path.resolve()))
        if nested:
            raise Refused(f"refusing: {path} contains other worktrees: {', '.join(nested)}")
        if not apply:
            return f"dry run: would remove {path} (branch {receipt['branch']} stays) and its receipt; add --apply"
        git(repo.root, "worktree", "remove", str(path))
        repo.receipt(name).unlink()
    return f"removed {path} and its receipt; branch {receipt['branch']} stays"


def remove_finished(repo: Repo, name: str, owner: str) -> None:
    """Remove an owner's worktree whose work is safe: clean, and HEAD equal to its base or pushed.

    Refused names the reason the worktree stays.
    """
    path = repo.path(name).resolve()

    def finished(receipt: dict, state: str) -> None:
        if receipt.get("owner") != owner:
            raise Refused(f"owned by {receipt.get('owner')!r}, not {owner!r}")
        if state != "present":
            return  # remove refuses every state but present and gone
        head = git(path, "rev-parse", "HEAD").strip()
        if head == receipt.get("base"):
            return
        unpushed = int(git(path, "rev-list", "--count", "HEAD", "--not", "--remotes").strip() or "0")
        if unpushed:
            noun = "commit" if unpushed == 1 else "commits"
            raise Refused(f"{unpushed} unpushed {noun} on {receipt['branch']}")

    remove(repo, name, True, finished)
