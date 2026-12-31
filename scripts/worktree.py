#!/usr/bin/env python3
"""Prepare and clean up repository worktrees, one owned receipt per worktree.

usage:
  worktree.py prepare <name> --branch <b> --base <rev> --owner <id>
  worktree.py cleanup <name> --owner <id> [--apply]
  worktree.py stale [--apply]
  worktree.py sweep [<name>] [--owner <id>] [--apply]
  worktree.py list

`prepare` creates `<repo>/.worktrees/<name>` on a new branch from <base>, runs
`uv sync --locked` in it (its own .venv, never a shared editable install),
checks that `zeta` imports from the new worktree's src/, and only then writes
a receipt (path, owner, branch, base, head, created_at, uv.lock sha256,
python path, owner_pid) under `<git common dir>/worktree-receipts/`. owner_pid
is the nearest ancestor process that is not a shell or uv: the agent runtime
(or terminal) that asked for the worktree. It never deletes: a
failed or cancelled prepare leaves no worktree or a worktree without a receipt,
which `list` reports as an orphan.

`cleanup` is a dry run unless --apply. It removes a worktree only when its
receipt exists, the owner matches, the worktree is still registered at the
receipt path on the receipt branch, and it has no tracked changes and no
untracked non-ignored files. It then moves the worktree to
`.worktrees/.trash-<name>-<hex>` (the name is free at once), deletes the
receipt, and returns while a background process runs `git worktree remove`
without --force on the trash path. If git refuses the move, it runs
`git worktree remove` on the worktree itself, as before. The branch stays.
Worktrees without a receipt are never touched.

`stale` is a dry run unless --apply. It runs the cleanup checks for every
receipt whose owner_pid has no live process, with three more checks: HEAD is
contained in a remote-tracking ref, no running process has its cwd inside the
worktree, and the receipt is older than GRACE_HOURS (6h; a receipt without
created_at counts as young). A receipt without owner_pid (written before
owner_pid existed) has an unknown owner and is refused. owner_pid is the
top-level zeta process, so when it exits (for example a TUI restart), the
clean, pushed worktrees of all its children older than 6h become removable,
even if the session is resumed later. Ignored files (.env, .venv) are deleted
with the worktree. Run it from a checkout outside the worktrees it cleans.

`sweep` reports clean worktrees whose current HEAD is an ancestor of the
local origin/main ref. Refresh that ref before planning. --apply requires one
exact name and its receipt owner. It rechecks under the per-name lock but
never removes worktrees: the original receipt PID does not tell us whether
the lane has resumed.

`list` prints each receipt with its state (present, dirty, mismatched,
missing, gone, invalid), each orphan, and each trash worktree whose delete has
not finished (the next deferred removal retries it). cleanup refuses every state but
present, except gone (path absent and not registered), where it deletes only
the receipt. It also refuses when another registered worktree is nested inside
the target, since `.worktrees/` is ignored and `git status` cannot see it.

A per-name flock makes a concurrent prepare or cleanup of the same name fail
at once. exit codes: 0 done, 1 refused or failed, 2 usage or environment.
Standard library only, so it runs without the zeta install.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import importlib.util
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

# The generic core (receipts, flock, create, remove) is zeta's own worktree module, loaded by path
# so this script runs without the zeta install.
_CORE = Path(__file__).resolve().parents[1] / "src" / "zeta" / "worktrees" / "__init__.py"
_spec = importlib.util.spec_from_file_location("zeta_worktrees_core", _CORE)
assert _spec is not None and _spec.loader is not None
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
Refused, Repo, git, remove, GIT_TIMEOUT, USAGE = core.Refused, core.Repo, core.git, core.remove, core.GIT_TIMEOUT, core.USAGE

SYNC_COMMAND = ("uv", "sync", "--locked")
# launchers between the owner and this script; macOS ps prints login shells as "-zsh"
# and short-lived forking wrappers, whose pid dies as soon as prepare returns
LAUNCHERS = {"sh", "bash", "zsh", "dash", "fish", "uv", "env", "timeout", "gtimeout", "xargs", "time", "nohup", "caffeinate", "script", "make", "gmake"}
# stale keeps a receipt younger than this, so a wrong owner_pid (for example a python helper that ran prepare) cannot remove a fresh worktree
GRACE_HOURS = 6
SWEEP_UNCERTAIN = "cannot verify that the lane is inactive; sweep is report-only and does not remove worktrees"


def owner_pid() -> int:
    """The nearest ancestor that is not a launcher; pid 1 (always alive) when the walk finds none."""
    pid = os.getppid()
    while pid > 1:
        try:
            fields = subprocess.run(
                ["ps", "-o", "ppid=,comm=", "-p", str(pid)], capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False,
            ).stdout.split(None, 1)
        except (OSError, subprocess.TimeoutExpired):
            return 1
        if len(fields) < 2 or Path(fields[1].strip()).name.lstrip("-") not in LAUNCHERS:
            return pid
        pid = int(fields[0])
    return 1


def alive(pid: int) -> bool:
    """A reused pid reads as alive, so an error keeps the worktree, never removes it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OverflowError):
        return True
    return True


def process_cwds(worktrees: Path) -> list[Path]:
    """Find cwd paths in the worktrees tree without resolving any reported path."""
    failure = "cannot check which worktrees are in use"
    try:
        mode = worktrees.lstat().st_mode
    except FileNotFoundError:
        return []  # no worktree directories; stale may still find gone receipts
    except OSError as error:
        raise Refused(f"{failure}: {error}", USAGE) from None
    if not stat.S_ISDIR(mode):
        raise Refused(f"{failure}: {worktrees} is not a real directory", USAGE)
    try:
        # +D scans only this tree. Cross mount points, but do not follow symlinks.
        # Run from the tree root so even an otherwise idle tree has a known cwd match.
        # -w disables warning suppression so partial traversal is visible on stderr.
        probe = subprocess.run(
            ["lsof", "-w", "-a", "-d", "cwd", "-F0fn", "-x", "f", "+D", str(worktrees)],
            cwd=worktrees, capture_output=True, timeout=GIT_TIMEOUT, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Refused(f"{failure}: {error}", USAGE) from None
    # macOS lsof can exit 1 just because some +D entries have no matching cwd.
    # Warnings/errors, or no positive root match, make the check inconclusive.
    if probe.stderr or probe.returncode not in (0, 1):
        raise Refused(f"{failure}: lsof exited {probe.returncode}: {os.fsdecode(probe.stderr).strip()}", USAGE)
    fields = probe.stdout.split(b"\0")
    cwds = [Path(os.fsdecode(field[1:])) for field in fields if field.startswith(b"n")]
    if worktrees not in cwds or len(cwds) != fields.count(b"\nfcwd") or any(not c.is_relative_to(worktrees) for c in cwds):
        raise Refused(f"{failure}: lsof returned incomplete or unscoped cwd data", USAGE)
    return cwds


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo: Repo, name: str, branch: str, base: str, owner: str) -> None:
    imported = ""

    def synced(path: Path) -> dict:
        nonlocal imported
        orphan = f"{path} stays without a receipt (list shows it as an orphan)"
        lockfile = path / "uv.lock"
        if not lockfile.is_file():
            raise Refused(f"{lockfile} is missing; {orphan}")
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
        sync = " ".join(SYNC_COMMAND)
        try:
            ok = subprocess.run(SYNC_COMMAND, cwd=path, env=env, check=False).returncode == 0
        except FileNotFoundError:
            raise Refused(f"`{sync}` cannot run: uv is not on PATH; {orphan}") from None
        if not ok:
            raise Refused(f"`{sync}` failed (is uv.lock out of date with pyproject.toml?); {orphan}")
        core.exclude_from_spotlight(path / ".venv")
        python = path / ".venv" / "bin" / "python"
        probe = subprocess.run(
            [str(python), "-I", "-B", "-c", "import zeta; print(zeta.__file__)"],
            cwd=path, env=env, capture_output=True, text=True, timeout=GIT_TIMEOUT, check=False,
        )
        imported = probe.stdout.strip()
        if probe.returncode or not Path(imported).resolve().is_relative_to((path / "src").resolve()):
            found = imported or (probe.stderr.strip().splitlines() or ["no output"])[-1]
            raise Refused(f"zeta does not import from {path / 'src'} with {python}: {found}; {orphan}")
        return {"lockfile_sha256": sha256(lockfile), "python": str(python)}

    receipt = core.create(repo, name, branch=branch, base=base, owner=owner, owner_pid=owner_pid(), verify=synced)
    print(f"prepared {receipt['path']} on {branch} from {receipt['base'][:12]} for {owner}; zeta imports from {imported}")


def cleanup(repo: Repo, name: str, owner: str, apply: bool) -> None:
    def owned(receipt: dict, state: str) -> None:
        if receipt.get("owner") != owner:
            raise Refused(f"{name} is owned by {receipt.get('owner')!r}, not {owner!r}")

    print(remove(repo, name, apply, owned, defer_delete=True))


def stale_one(repo: Repo, name: str, apply: bool, cwds: list[Path]) -> None:
    path = repo.path(name).resolve()

    def abandoned(receipt: dict, state: str) -> None:
        if state == "present":
            if path == repo.root:
                raise Refused(f"refusing: {path} is the primary checkout")
            if not git(path, "for-each-ref", "--contains", "HEAD", "refs/remotes/"):
                raise Refused(f"refusing: HEAD of {path} is in no remote-tracking ref (unpushed commits)")
            users = [c for c in cwds if c.is_relative_to(path)]
            if users:
                raise Refused(f"refusing: {path} is the cwd of a running process ({users[0]})")
        if state not in ("present", "gone"):
            return  # remove refuses every other state
        pid = receipt.get("owner_pid")
        if not isinstance(pid, int) or pid < 1:
            raise Refused(f"refusing: {name} has no owner_pid, so its owner {receipt['owner']!r} may be alive")
        if not old(receipt.get("created_at")):
            raise Refused(f"refusing: {name} is younger than {GRACE_HOURS}h, so its owner_pid may be wrong")
        if alive(pid):
            raise Refused(f"refusing: {name} owner {receipt['owner']!r} is alive (pid {pid})")

    print(remove(repo, name, apply, abandoned))


def old(created_at: object) -> bool:
    """A missing or unreadable created_at counts as young."""
    try:
        created = calendar.timegm(time.strptime(str(created_at), "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return False
    return time.time() - created >= GRACE_HOURS * 3600


def stale(repo: Repo, apply: bool) -> None:
    """stale_one for every receipt; a kept worktree is reported, not an error."""
    names = sorted(p.stem for p in repo.receipts.glob("*.json")) if repo.receipts.is_dir() else []
    cwds = process_cwds(repo.root / ".worktrees") if names else []
    for name in names:
        try:
            stale_one(repo, name, apply, cwds)
        except Refused as error:
            print(f"kept {name}: {error}")


def sweep_candidate(repo: Repo, name: str, owner: str | None, receipt: dict, state: str) -> str:
    path = repo.path(name)
    if owner is not None and receipt['owner'] != owner:
        raise Refused(f"{name} is owned by {receipt['owner']!r}, not {owner!r}")
    if Path(receipt['path']) != path or path.resolve() != path:
        raise Refused(f"receipt does not identify the real worktree at {path}")
    if state != "present":
        raise Refused(f"{state} worktree")
    branch = receipt['branch']
    if branch in ("main", "master") or branch.startswith("feature/"):
        raise Refused(f"protected branch {branch}")
    for entry in git(repo.root, "worktree", "list", "--porcelain", "-z").split("\0\0"):
        location, *fields = entry.split("\0")
        if not location.startswith("worktree "):
            continue
        registered = Path(location.removeprefix("worktree ")).resolve()
        if registered == path:
            if any(field == "locked" or field.startswith("locked ") for field in fields):
                raise Refused("protected by git worktree lock")
        elif registered.is_relative_to(path):
            raise Refused(f"contains another worktree: {registered}")
    if Path.cwd().resolve().is_relative_to(path):
        raise Refused("active: current checkout")
    pid = receipt.get("owner_pid")
    if type(pid) is int and pid > 0 and alive(pid):
        raise Refused(f"active: receipt owner PID {pid} is alive")
    head = git(path, "rev-parse", "--verify", "HEAD^{commit}").strip()
    main = git(repo.root, "rev-parse", "--verify", "refs/remotes/origin/main^{commit}").strip()
    # A common ancestor equal to HEAD means this exact commit is in main, not just pushed.
    try:
        merged = git(repo.root, "--no-replace-objects", "merge-base", head, main).strip()
    except Refused as error:
        raise Refused(f"cannot confirm HEAD {head} is merged into origin/main: {error}") from None
    if merged != head:
        raise Refused(f"HEAD {head} is not merged into origin/main ({main})")
    return f"HEAD {head} merged into origin/main ({main}); owner={receipt['owner']!r}"


def sweep(repo: Repo, name: str | None, owner: str | None, apply: bool) -> None:
    if apply:
        assert name is not None and owner is not None  # validated by parse_args

        def allowed(receipt: dict, state: str) -> None:
            facts = sweep_candidate(repo, name, owner, receipt, state)
            raise Refused(f"{facts}; {SWEEP_UNCERTAIN}")

        try:
            remove(repo, name, False, allowed)
        except OSError as error:
            raise Refused(f"cannot check {name}: {error}") from None
        return

    if name is not None:
        names = [name]
    else:
        names = {p.stem for p in repo.receipts.glob("*.json")}
        names.update(p.name for p in repo.registered() if p.parent == repo.root / ".worktrees" and not core.is_trash(repo, p))
    for selected in sorted(names):
        try:
            path = repo.path(selected)
            receipt = repo.read_receipt(selected)
            if receipt is None:
                raise Refused("no receipt")
            if Path(receipt['path']) != path or path.resolve() != path:
                raise Refused(f"receipt does not identify the real worktree at {path}")
            facts = sweep_candidate(repo, selected, owner, receipt, repo.state(receipt))
            print(f"dry run: {selected}: {facts}; {SWEEP_UNCERTAIN}")
        except (Refused, OSError) as error:
            print(f"kept {selected}: {error}")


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
    for path in sorted(p for p in repo.registered() if core.is_trash(repo, p)):
        print(f"{'trash':<10} {path.name}  removed; delete not finished {path}")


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
    old = commands.add_parser("stale", help=(
        f"clean up every clean, pushed worktree older than {GRACE_HOURS}h whose owner process has ended (dry run"
        " without --apply); when a top-level zeta process exits (for example a TUI restart), its children's"
        f" clean, pushed worktrees older than {GRACE_HOURS}h become removable"
    ))
    old.add_argument("--apply", action="store_true")
    scan = commands.add_parser("sweep", help="report worktrees merged into origin/main without removing ambiguous lanes")
    scan.add_argument("name", nargs="?")
    scan.add_argument("--owner")
    scan.add_argument("--apply", action="store_true", help="recheck one owned worktree under lock; never removes it")
    commands.add_parser("list", help="show receipts with their state, and orphans")
    args = parser.parse_args(argv)
    if args.command == "sweep" and args.apply and (not args.name or not args.owner):
        scan.error("--apply requires an exact worktree name and --owner")
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        try:
            repo = Repo(Path.cwd())
        except Refused:
            raise Refused("run worktree.py inside a checkout of the repository", USAGE) from None
        if args.command == "prepare":
            prepare(repo, args.name, args.branch, args.base, args.owner)
        elif args.command == "cleanup":
            cleanup(repo, args.name, args.owner, args.apply)
        elif args.command == "stale":
            stale(repo, args.apply)
        elif args.command == "sweep":
            sweep(repo, args.name, args.owner, args.apply)
        else:
            list_worktrees(repo)
    except Refused as error:
        print(f"worktree: {error}", file=sys.stderr)
        return error.code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
