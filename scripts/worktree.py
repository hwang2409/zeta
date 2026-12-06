#!/usr/bin/env python3
"""Prepare and clean up repository worktrees, one owned receipt per worktree.

usage:
  worktree.py prepare <name> --branch <b> --base <rev> --owner <id>
  worktree.py cleanup <name> --owner <id> [--apply]
  worktree.py list

`prepare` creates `<repo>/.worktrees/<name>` on a new branch from <base>, runs
`uv sync --locked` in it (its own .venv, never a shared editable install),
checks that `zeta` imports from the new worktree's src/, and only then writes
a receipt (path, owner, branch, base, head, created_at, uv.lock sha256,
python path) under `<git common dir>/worktree-receipts/`. It never deletes: a
failed or cancelled prepare leaves no worktree or a worktree without a receipt,
which `list` reports as an orphan.

`cleanup` is a dry run unless --apply. It removes a worktree only when its
receipt exists, the owner matches, the worktree is still registered at the
receipt path on the receipt branch, and it has no tracked changes and no
untracked non-ignored files. It runs `git worktree remove` without --force,
then deletes the receipt. The branch stays. Worktrees without a receipt are
never touched.

`list` prints each receipt with its state (present, dirty, mismatched,
missing, gone, invalid) and each orphan. cleanup refuses every state but
present, except gone (path absent and not registered), where it deletes only
the receipt. It also refuses when another registered worktree is nested inside
the target, since `.worktrees/` is ignored and `git status` cannot see it.

A per-name flock makes a concurrent prepare or cleanup of the same name fail
at once. exit codes: 0 done, 1 refused or failed, 2 usage or environment.
Standard library only, so it runs without the zeta install.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REFUSED, USAGE = 1, 2
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SYNC_COMMAND = ("uv", "sync", "--locked")
RECEIPT_KEYS = ("path", "owner", "branch")
GIT_TIMEOUT = 120


class Refused(Exception):
    def __init__(self, message: str, code: int = REFUSED) -> None:
        super().__init__(message)
        self.code = code


def git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False)
    if proc.returncode:
        raise Refused(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


class Repo:
    """The repository of the current directory: its main checkout and its git common dir."""

    def __init__(self) -> None:
        try:
            common = git(Path.cwd(), "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
        except Refused:
            raise Refused("run worktree.py inside a checkout of the repository", USAGE) from None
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
    def locked(self, name: str):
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo: Repo, name: str, branch: str, base: str, owner: str) -> None:
    path = repo.path(name)
    with repo.locked(name):
        if repo.read_receipt(name) is not None:
            raise Refused(f"{name} already has a receipt; clean it up first")
        if path.exists():
            raise Refused(f"{path} already exists without a receipt; this command does not touch it")
        base_sha = git(repo.root, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
        git(repo.root, "worktree", "add", "-b", branch, str(path), base_sha)
        orphan = f"{path} stays without a receipt (list shows it as an orphan)"
        lockfile = path / "uv.lock"
        if not lockfile.is_file():
            raise Refused(f"{lockfile} is missing; {orphan}")
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
        sync = " ".join(SYNC_COMMAND)
        try:
            synced = subprocess.run(SYNC_COMMAND, cwd=path, env=env, check=False).returncode == 0
        except FileNotFoundError:
            raise Refused(f"`{sync}` cannot run: uv is not on PATH; {orphan}") from None
        if not synced:
            raise Refused(f"`{sync}` failed (is uv.lock out of date with pyproject.toml?); {orphan}")
        python = path / ".venv" / "bin" / "python"
        probe = subprocess.run(
            [str(python), "-I", "-B", "-c", "import zeta; print(zeta.__file__)"],
            cwd=path, env=env, capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False,
        )
        imported = probe.stdout.strip()
        if probe.returncode or not Path(imported).resolve().is_relative_to((path / "src").resolve()):
            found = imported or (probe.stderr.strip().splitlines() or ["no output"])[-1]
            raise Refused(f"zeta does not import from {path / 'src'} with {python}: {found}; {orphan}")
        receipt = {
            "name": name,
            "path": str(path),
            "owner": owner,
            "branch": branch,
            "base": base_sha,
            "head": git(path, "rev-parse", "HEAD").strip(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "lockfile_sha256": sha256(lockfile),
            "python": str(python),
        }
        tmp = repo.receipt(name).with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        os.replace(tmp, repo.receipt(name))
    print(f"prepared {path} on {branch} from {base_sha[:12]} for {owner}; zeta imports from {imported}")


def cleanup(repo: Repo, name: str, owner: str, apply: bool) -> None:
    path = repo.path(name)
    no_receipt = f"{name} has no receipt; this command does not touch worktrees it did not prepare"
    # check before the lock so a receipt-less name gets no lock file (list reads lock files as prepare attempts)
    if repo.read_receipt(name) is None:
        raise Refused(no_receipt)
    with repo.locked(name):
        receipt = repo.read_receipt(name)
        if receipt is None:
            raise Refused(no_receipt)
        if receipt.get("owner") != owner:
            raise Refused(f"{name} is owned by {receipt.get('owner')!r}, not {owner!r}")
        if Path(receipt.get("path", "")) != path:
            raise Refused(f"receipt path {receipt.get('path')!r} is not {path}")
        state = repo.state(receipt)
        if state == "gone":
            # e.g. a cleanup killed between `git worktree remove` and the receipt delete
            if not apply:
                print(f"dry run: {path} is gone and not registered; would delete only its receipt; add --apply")
                return
            repo.receipt(name).unlink()
            print(f"{path} is gone and not registered; deleted its receipt")
            return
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
            print(f"dry run: would remove {path} (branch {receipt['branch']} stays) and its receipt; add --apply")
            return
        git(repo.root, "worktree", "remove", str(path))
        repo.receipt(name).unlink()
    print(f"removed {path} and its receipt; branch {receipt['branch']} stays")


def list_worktrees(repo: Repo) -> None:
    names = sorted(p.stem for p in repo.receipts.glob("*.json")) if repo.receipts.is_dir() else []
    for name in names:
        try:
            receipt = repo.read_receipt(name)
        except Refused:
            print(f"{'invalid':<10} {name}  {repo.receipt(name)}")
            continue
        print(f"{repo.state(receipt):<10} {name}  owner={receipt['owner']} branch={receipt['branch']} {receipt['path']}")
    # an orphan: a prepare took this name's lock and the worktree exists, but no receipt was written
    tried = {p.stem for p in repo.receipts.glob("*.lock")} if repo.receipts.is_dir() else set()
    for name in sorted(tried - set(names)):
        if repo.path(name).exists():
            print(f"{'orphan':<10} {name}  no receipt {repo.path(name)}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="worktree.py", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="create, sync, verify, and record one worktree")
    prep.add_argument("name")
    for flag in ("--branch", "--base", "--owner"):
        prep.add_argument(flag, required=True)
    clean = commands.add_parser("cleanup", help="remove one clean owned worktree (dry run without --apply)")
    clean.add_argument("name")
    clean.add_argument("--owner", required=True)
    clean.add_argument("--apply", action="store_true")
    commands.add_parser("list", help="show receipts with their state, and orphans")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        repo = Repo()
        if args.command == "prepare":
            prepare(repo, args.name, args.branch, args.base, args.owner)
        elif args.command == "cleanup":
            cleanup(repo, args.name, args.owner, args.apply)
        else:
            list_worktrees(repo)
    except Refused as error:
        print(f"worktree: {error}", file=sys.stderr)
        return error.code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
