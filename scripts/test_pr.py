"""Plan and run worktree tests under one process and scratch owner."""

import argparse
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from test_pr_owner import Interrupted, Owner

USAGE = """usage: sh scripts/test-pr.sh [--plan] [--record PATH] [TEST_PATH[::NODE]...]

Sync this worktree's .venv (uv sync --locked), run focused tests with its
python after an import check, and write a record under
${ZETA_TEST_RECORD_DIR:-~/.zeta/scratch/test-runs}. With no TEST_PATH, select
each test file under tests/ or src/**/tests/ that the branch changed (since the
origin/main merge base, uncommitted, or untracked), run each alone, then all
together. Explicit TEST_PATHs replace that selection and must exist.

Every run writes a JSON plan next to the record (RECORD minus .txt plus
.plan.json): {"head", "dirty", "dirty_tree_digest", "status",
"targets": [{"path", "reason"}]}.

  --plan         print the plan JSON and exit; run no tests
  --record PATH  write the record to PATH

exit codes:
  0  tests passed, or nothing changed
  1  tests failed: pytest exited nonzero (the record keeps "pytest exit N")
  2  refused: run from the main checkout, uv sync failed, wrong zeta import,
     bad option, or a missing explicit path
  3  no behavioral target selected: non-test files changed, no test changed"""

TEST_TARGET = re.compile(r"^(src/.+/)?tests/.*test_[^/]*[.]py$")
COUNTS = re.compile(rb"[0-9]+ (?:passed|failed|skipped|xfailed|xpassed|errors?)\b")


class Refused(Exception):
    def __init__(self, text, *, prefix="refusing: "):
        super().__init__(prefix + text)


def isolated_env(scratch, venv):
    home = scratch / "home"
    zeta_home = home / ".zeta"
    tmux = home / "tmux"
    tmp = scratch / "tmp"
    login_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
    if scratch.resolve().is_relative_to(login_home):
        raise Refused("isolated test home resolves inside the login home")
    for directory in (scratch, home, zeta_home, tmux, tmp):
        directory.mkdir(mode=0o700)
    env = os.environ.copy()
    for name in ("TMUX", "TMUX_PANE"):
        env.pop(name, None)
    tests = venv.parent / "tests"
    if tests.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tests), env.get("PYTHONPATH"))))
    env.update(
        HOME=str(home), ZETA_HOME=str(zeta_home), TMUX_TMPDIR=str(tmux), TMPDIR=str(tmp),
        VIRTUAL_ENV=str(venv), ZETA_TEST_TCC_GUARD="1",
        PATH=os.pathsep.join(filter(None, (str(venv / "bin"), env.get("PATH")))),
    )
    return env


def remove_scratch(path):
    if not path.exists():
        return
    # Restore owner access top-down, without following links into the caller's files.
    def make_removable(directory):
        os.chmod(directory, stat.S_IRWXU)
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    make_removable(entry.path)

    make_removable(path)
    shutil.rmtree(path)


def git(owner, *args, check=True):
    status, out = owner.run(["git", "-C", os.getcwd(), *args], capture=True)
    if status and check:
        raise Refused(f"git {args[0]} failed (exit {status})")
    return status, out


def test_plan(owner, explicit):
    head = os.fsdecode(git(owner, "rev-parse", "HEAD")[1].strip())
    tracked = git(owner, "diff", "HEAD", "--name-only", "-z")[1]
    untracked = git(owner, "ls-files", "-z", "--others", "--exclude-standard", "--", "tests", "src")[1]
    paths = os.fsdecode(untracked).split("\0")[:-1]
    digest = hashlib.sha256(git(owner, "diff", "HEAD")[1])
    for path in paths:
        digest.update(os.fsencode(f"\n--- {path} ---\n"))
        digest.update(Path(path).read_bytes())
    non_test = False
    if explicit:
        targets = [(path, "explicit path") for path in explicit]
    else:
        rc, base = git(owner, "merge-base", "origin/main", "HEAD", check=False)
        if rc:
            raise Refused("no origin/main merge base", prefix="")
        base = os.fsdecode(base.strip())
        base_changes = os.fsdecode(git(owner, "diff", "--name-only", "-z", base)[1]).split("\0")[:-1]
        non_test = any(not TEST_TARGET.match(path) for path in base_changes)
        selected = {}
        diff_opts = ("diff", "--diff-filter=ACMRTUXB", "--name-only", "-z")
        for files, reason in (
            (git(owner, *diff_opts, base)[1], "changed since origin/main merge base"),
            (git(owner, *diff_opts)[1], "uncommitted change"),
            (untracked, "untracked test file"),
        ):
            for path in os.fsdecode(files).split("\0"):
                if TEST_TARGET.match(path):
                    selected.setdefault(path, reason)
        targets = sorted(selected.items())
    return {
        "head": head,
        "dirty": bool(tracked or untracked),
        "dirty_tree_digest": digest.hexdigest(),
        "status": "selected" if targets else "no_behavioral_target" if non_test else "no_changes",
        "targets": [{"path": path, "reason": reason} for path, reason in targets],
    }


def run_tests(owner, options):
    root = Path(os.fsdecode(git(owner, "rev-parse", "--show-toplevel")[1]).rstrip("\n"))
    os.chdir(root)
    for path in options.targets:
        if not Path(path.split("::", 1)[0]).exists():
            raise Refused(f"explicit path not found: {path}", prefix="")
    record = options.record
    if not record:
        branch = os.fsdecode(git(owner, "branch", "--show-current")[1].strip()).replace("/", "-")
        short_head = os.fsdecode(git(owner, "rev-parse", "--short", "HEAD")[1].strip())
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        parent = Path(os.environ.get("ZETA_TEST_RECORD_DIR") or Path.home() / ".zeta/scratch/test-runs")
        record = parent / f"{branch or root.name}-{short_head}-{timestamp}-{os.getpid()}.txt"
    record = Path(record)
    record.parent.mkdir(parents=True, exist_ok=True)
    common = os.fsdecode(git(owner, "rev-parse", "--git-common-dir")[1].rstrip(b"\n"))
    if Path(common).resolve() == root.resolve() / ".git":
        raise Refused(f"{root} is the main checkout; run from a worktree under .worktrees/ so uv sync cannot rewrite the shared venv")
    # Sync under the caller's HOME; isolation hides uv's cache and managed Pythons.
    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    if owner.run(["uv", "sync", "--locked", "--quiet"], env=env)[0]:
        raise Refused("uv sync --locked failed (is uv.lock out of date with pyproject.toml?)")

    # Allocate into a local before checking for a pending signal. No handler can
    # unwind between allocation and publication to this finally block.
    scratch = Path(tempfile.mkdtemp(prefix="zeta-test-pr.", dir="/tmp")).resolve()
    try:
        return run_isolated(owner, options, root, scratch, record)
    finally:
        owner.clean()
        remove_scratch(scratch)


def run_isolated(owner, options, root, scratch, record):
    venv = root / ".venv"
    python = str(venv / "bin/python")
    import_dir = scratch / "import"
    status, out = owner.run(
        [python, "-c", "import zeta; print(zeta.__file__)"],
        capture=True, env=isolated_env(import_dir, venv),
    )
    if status:
        raise Refused(f"cannot import zeta with {python}")
    remove_scratch(import_dir)
    imported = os.fsdecode(out).rstrip("\n")
    source = (root / "src").resolve()
    if source not in Path(imported).resolve().parents:
        raise Refused(f"zeta imports from {imported}, outside {source}")

    plan = test_plan(owner, options.targets)
    plan_path = Path(str(record).removesuffix(".txt") + ".plan.json")
    plan_text = json.dumps(plan, indent=2) + "\n"
    owner.check()
    plan_path.write_text(plan_text, encoding="utf-8")
    status = plan["status"]
    with record.open("wb", buffering=0) as log:
        def write(text):
            log.write(os.fsencode(text))

        write(f"head sha: {plan['head']}\ndirty-tree digest: {plan['dirty_tree_digest']}\n"
              f"zeta.__file__: {imported}\nrecord: {record}\nplan: {plan_path}\n")
        if options.plan:
            print(plan_text, end="")
            write(f"result: plan only ({status}); no tests run\n")
            return 3 if status == "no_behavioral_target" else 0
        if status == "no_changes":
            print("test-pr: no changed tests; no tests run")
            write("result: no changed tests; no tests run\n")
            return 0
        if status == "no_behavioral_target":
            print("test-pr: no behavioral target selected: non-test files changed but no test file changed; pass test paths explicitly", file=sys.stderr)
            write("result: no behavioral target selected; no tests run\n")
            return 3

        targets = [entry["path"] for entry in plan["targets"]]
        if len(targets) == 1:
            runs = [(f"file {targets[0]} (all changed tests)", targets)]
        else:
            runs = [(f"file {path}", [path]) for path in targets] + [("all changed tests", targets)]
        for index, (label, paths) in enumerate(runs):
            run_dir = scratch / f"r{index}"
            env = isolated_env(run_dir, venv)
            cmd = [python, "-m", "pytest", "-q", *paths]
            header = f"\ncommand: isolated {' '.join(cmd)}\n"
            write(header)
            print(header, end="", flush=True)
            output_start = log.tell()
            code, _ = owner.run(cmd, env=env, log=log)
            leaked = owner.leaked
            with record.open("rb") as output:
                output.seek(output_start)
                counts = "".join(f"{os.fsdecode(match)} " for line in output for match in COUNTS.findall(line))
            footer = f"\nrun: {label}\ncounts: {counts or 'not reported'}\npytest exit {code}\n"
            if leaked:
                pids = ", ".join(map(str, leaked))
                footer += f"leaked live descendants killed ({len(leaked)}): {pids}\n"
            write(footer)
            remove_scratch(run_dir)
            if code:
                print(f"test-pr: failed: {label} (pytest exit {code})", file=sys.stderr)
                return 1
            if leaked:
                print(
                    f"test-pr: failed: {label} (leaked {len(leaked)} live descendant(s) after pytest exit: {pids})",
                    file=sys.stderr,
                )
                return 1
    print("test-pr: passed")
    return 0


def main():
    parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, allow_abbrev=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--record")
    parser.add_argument("targets", nargs="*")
    options = parser.parse_intermixed_args()
    if options.help:
        print(USAGE)
        return 0
    try:
        owner = Owner()
    except (OSError, AttributeError) as exc:
        print(f"test-pr: refusing: cannot establish process ownership: {exc}", file=sys.stderr)
        return 2
    try:
        result = run_tests(owner, options)
    except Interrupted:
        result = 1
    except Refused as exc:
        print(f"test-pr: {exc}", file=sys.stderr)
        result = 2
    except OSError as exc:
        print(f"test-pr: {exc}", file=sys.stderr)
        result = 1
    finally:
        owner.clean()
    owner.finish_signal()
    return result


if __name__ == "__main__":
    sys.exit(main())
