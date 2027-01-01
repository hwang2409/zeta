"""Plan and run worktree tests under one process and scratch owner."""

import argparse
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from test_pr_owner import Interrupted, Owner
from test_slot import enter_group

USAGE = """usage: sh scripts/test-pr.sh [--plan] [--record PATH] [TEST_PATH[::NODE]...]

Sync this worktree's .venv (uv sync --locked), run focused tests with its
python after an import check, and write a record under
${ZETA_TEST_RECORD_DIR:-~/.zeta/scratch/test-runs}. With no TEST_PATH, select
each test file under tests/ or src/**/tests/ that the branch changed (since the
origin/main merge base, uncommitted, or untracked), run each alone, then all
together. Explicit TEST_PATHs replace that selection, must exist, and run once
together in a single pytest invocation (use separate invocations for standalone
diagnostics). When using the default destination, prune completed record/plan
pairs older than 14 days. Incomplete, unrecognized, live, and custom records
are kept.

Every run writes a JSON plan next to the record (RECORD minus .txt plus
.plan.json): {"head", "dirty", "dirty_tree_digest", "status",
"targets": [{"path", "reason"}]}.

  --plan         print the plan JSON and exit; skip uv sync, import check, and tests
  --record PATH  write the record to PATH

exit codes:
  0  tests passed, or nothing changed
  1  tests failed: pytest exited nonzero (the record keeps "pytest exit N")
  2  refused: run from the main checkout, uv sync failed, wrong zeta import,
     bad option, or a missing explicit path
  3  no behavioral target selected: non-test files changed, no test changed"""

TEST_TARGET = re.compile(r"^(src/.+/)?tests/.*test_[^/]*[.]py$")
COUNTS = re.compile(rb"[0-9]+ (?:passed|failed|skipped|xfailed|xpassed|errors?)\b")
AUTO_ARTIFACT = re.compile(r"(.+-[0-9a-f]{4,64}-[0-9]{8}T[0-9]{6}Z-([1-9][0-9]*))(?:\.txt|\.plan\.json)")
RETENTION_NS = 14 * 24 * 60 * 60 * 10**9
COMPLETION = b"test-pr complete v1: %s %020d\n"
MAX_PRUNABLE_PLAN = 1024 * 1024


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


def artifact_identity(info):
    # Ignore atime: proving completion may update it.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def open_artifact(fd, name, expected):
    artifact = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(artifact, "rb") as stream:
        if artifact_identity(os.fstat(stream.fileno())) != artifact_identity(expected):
            raise OSError("test artifact changed")
        yield stream


def completion_marker(plan_bytes, log_size):
    return COMPLETION % (hashlib.sha256(plan_bytes).hexdigest().encode("ascii"), log_size)


def completed_pair(fd, entries, record_name, plan_name):
    with open_artifact(fd, plan_name, entries[plan_name]) as plan_file:
        raw = plan_file.read(MAX_PRUNABLE_PLAN + 1)
    if len(raw) > MAX_PRUNABLE_PLAN:
        return False
    try:
        plan = json.loads(raw)
    except (ValueError, RecursionError):
        return False
    if not isinstance(plan, dict):
        return False
    head, digest = plan.get("head"), plan.get("dirty_tree_digest")
    if not (isinstance(head, str) and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", head)
            and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            and isinstance(plan.get("dirty"), bool) and isinstance(plan.get("targets"), list)
            and plan.get("status") in ("selected", "no_changes", "no_behavioral_target")):
        return False
    header = f"head sha: {head}\ndirty-tree digest: {digest}\nzeta.__file__: ".encode("ascii")
    size = entries[record_name].st_size
    footer_start = size - len(completion_marker(raw, 0))
    if footer_start <= len(header):
        return False
    with open_artifact(fd, record_name, entries[record_name]) as log:
        if log.read(len(header)) != header:
            return False
        log.seek(footer_start)
        return log.read(len(completion_marker(raw, 0))) == completion_marker(raw, footer_start)


def prune_test_records(directory):
    """Best effort; never follow links or remove either file of a live/recent run."""
    if not directory.is_absolute() or ".." in directory.parts:
        return
    cutoff = time.time_ns() - RETENTION_NS
    try:
        with ExitStack() as opened:
            # Pin each ancestor before opening the next; a symlink at any level stops pruning.
            fd = os.open(directory.anchor, os.O_RDONLY | os.O_DIRECTORY)
            opened.callback(os.close, fd)
            for part in directory.parts[1:]:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                opened.callback(os.close, fd)
            runs = {match.groups() for name in os.listdir(fd) if (match := AUTO_ARTIFACT.fullmatch(name))}
            for stem, pid in runs:
                try:
                    os.kill(int(pid), 0)
                except ProcessLookupError:
                    pass  # The producer PID is gone; PID reuse or permission errors keep the files.
                except (OSError, ValueError, OverflowError):
                    continue
                else:
                    continue
                try:
                    record_name, plan_name = stem + ".txt", stem + ".plan.json"
                    entries = {name: os.stat(name, dir_fd=fd, follow_symlinks=False)
                               for name in (record_name, plan_name)}
                    if any(not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_mtime_ns >= cutoff
                           for s in entries.values()):
                        continue
                    if not completed_pair(fd, entries, record_name, plan_name):
                        continue
                    if any(artifact_identity(os.stat(name, dir_fd=fd, follow_symlinks=False)) != artifact_identity(info)
                           for name, info in entries.items()):
                        continue
                    for name in entries:
                        os.unlink(name, dir_fd=fd)
                except OSError:
                    continue  # The record directory may be in use by another invocation.
    except OSError:
        pass  # Pruning must not prevent tests or writing their record.


def _git_subcommand(args):
    for arg in args:
        if not arg.startswith("-"):
            return arg
    return args[0] if args else ""


def git(owner, *args, check=True):
    status, out = owner.run(["git", "-C", os.getcwd(), *args], capture=True)
    if status and check:
        raise Refused(f"git {_git_subcommand(args)} failed (exit {status})")
    return status, out


def _parse_name_status_z(data):
    tokens = os.fsdecode(data).split("\0")
    i = 0
    n = len(tokens)
    all_paths = []
    non_deleted = []
    while i < n and tokens[i]:
        status = tokens[i]
        i += 1
        if status[0] in ("R", "C"):
            i += 1
        if i >= n:
            break
        path = tokens[i]
        i += 1
        all_paths.append(path)
        if status[0] != "D":
            non_deleted.append(path)
    return all_paths, non_deleted


def _plan_git_queries(owner, explicit):
    diff_opts = ("diff", "--diff-filter=ACMRTUXB", "--name-only", "-z")
    specs = [
        (["--no-optional-locks", "diff", "HEAD"], True),
        (["--no-optional-locks", "ls-files", "-z", "--others", "--exclude-standard", "--", "tests", "src"], True),
    ]
    if not explicit:
        specs.extend([
            (["--no-optional-locks", "merge-base", "origin/main", "HEAD"], False),
            (["--no-optional-locks", *diff_opts], True),
        ])
    if hasattr(owner, "run_git_many"):
        return owner.run_git_many(specs)
    return [git(owner, *args, check=check) for args, check in specs]


def test_plan(owner, explicit, *, head=None):
    if head is None:
        head = os.fsdecode(git(owner, "rev-parse", "HEAD")[1].strip())
    results = _plan_git_queries(owner, explicit)
    diff_head = results[0][1]
    untracked = results[1][1]
    paths = os.fsdecode(untracked).split("\0")[:-1]
    digest = hashlib.sha256(diff_head)
    for path in paths:
        digest.update(os.fsencode(f"\n--- {path} ---\n"))
        digest.update(Path(path).read_bytes())
    non_test = False
    if explicit:
        targets = [(path, "explicit path") for path in explicit]
    else:
        rc, base = results[2]
        uncommitted = results[3][1]
        if rc:
            raise Refused("no origin/main merge base", prefix="")
        base = os.fsdecode(base.strip())
        base_changes, base_non_deleted = _parse_name_status_z(
            git(owner, "--no-optional-locks", "diff", "--name-status", "-z", base)[1]
        )
        non_test = any(not TEST_TARGET.match(path) for path in base_changes)
        selected = {}
        for file_list, reason in (
            (base_non_deleted, "changed since origin/main merge base"),
            (os.fsdecode(uncommitted).split("\0"), "uncommitted change"),
            (paths, "untracked test file"),
        ):
            for path in file_list:
                if TEST_TARGET.match(path):
                    selected.setdefault(path, reason)
        targets = sorted(selected.items())
    return {
        "head": head,
        "dirty": bool(diff_head or untracked),
        "dirty_tree_digest": digest.hexdigest(),
        "status": "selected" if targets else "no_behavioral_target" if non_test else "no_changes",
        "targets": [{"path": path, "reason": reason} for path, reason in targets],
    }


_REAP_TIMEOUT_SECONDS = 5.0


def _reap_procs(procs):
    deadline = None
    for proc in procs:
        if proc.poll() is None:
            if deadline is None:
                deadline = time.monotonic() + _REAP_TIMEOUT_SECONDS
            try:
                proc.kill()
            except OSError:
                pass
    for proc in procs:
        try:
            if proc.poll() is None:
                remaining = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None
                    else _REAP_TIMEOUT_SECONDS
                )
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass


class DirectRunner:
    """Lightweight subprocess runner for --plan (git-only; no untrusted test jobs)."""

    def run(self, cmd, *, capture=False):
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE if capture else None,
                check=False,
            )
        except OSError as exc:
            print(f"test-pr: {cmd[0]}: {exc.strerror or exc}", file=sys.stderr)
            return (127 if isinstance(exc, FileNotFoundError) else 126), b""
        rc = proc.returncode
        return (rc if rc >= 0 else 128 - rc), (proc.stdout or b"")

    def run_git_many(self, specs):
        cwd = os.getcwd()
        launched = []
        procs = []
        try:
            for args, check in specs:
                try:
                    proc = subprocess.Popen(["git", "-C", cwd, *args], stdout=subprocess.PIPE)
                except OSError as exc:
                    print(f"test-pr: git: {exc.strerror or exc}", file=sys.stderr)
                    status = 127 if isinstance(exc, FileNotFoundError) else 126
                    if check:
                        raise Refused(f"git {_git_subcommand(args)} failed (exit {status})") from exc
                    launched.append((args, check, None, status))
                    continue
                procs.append(proc)
                launched.append((args, check, proc, 0))
            return [self._collect_git(args, check, proc, status) for args, check, proc, status in launched]
        finally:
            _reap_procs(procs)

    @staticmethod
    def _collect_git(args, check, proc, status):
        if proc is None:
            return status, b""
        out, _ = proc.communicate()
        rc = proc.returncode
        status = rc if rc >= 0 else 128 - rc
        if status and check:
            raise Refused(f"git {_git_subcommand(args)} failed (exit {status})")
        return status, out or b""


def _prepare_worktree_and_record(owner, options):
    rev_args = ["--show-toplevel", "--git-common-dir", "HEAD"]
    if not options.record:
        rev_args.extend(["--short", "HEAD"])
    lines = os.fsdecode(git(owner, "rev-parse", *rev_args)[1]).splitlines()
    root = Path(lines[0])
    common = Path(lines[1]).resolve()
    head = lines[2].strip()
    os.chdir(root)
    for path in options.targets:
        if not Path(path.split("::", 1)[0]).exists():
            raise Refused(f"explicit path not found: {path}", prefix="")
    if common == root.resolve() / ".git":
        raise Refused(f"{root} is the main checkout; run from a worktree under .worktrees/ so uv sync cannot rewrite the shared venv")
    record = options.record
    record_override = os.environ.get("ZETA_TEST_RECORD_DIR")
    prune = not record and not record_override
    if not record:
        branch = os.fsdecode(git(owner, "branch", "--show-current")[1].strip()).replace("/", "-")
        short_head = lines[3].strip()
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        parent = Path(record_override or Path.home() / ".zeta/scratch/test-runs")
        record = parent / f"{branch or root.name}-{short_head}-{timestamp}-{os.getpid()}.txt"
    record = Path(record)
    record.parent.mkdir(parents=True, exist_ok=True)
    return root, record, head, prune


def run_plan_only(options):
    runner = DirectRunner()
    try:
        _root, record, head, _prune = _prepare_worktree_and_record(runner, options)
        plan = test_plan(runner, options.targets, head=head)
        plan_path = Path(str(record).removesuffix(".txt") + ".plan.json")
        plan_text = json.dumps(plan, indent=2) + "\n"
        plan_path.write_text(plan_text, encoding="utf-8")
        status = plan["status"]
        with record.open("wb", buffering=0) as log:
            log.write(os.fsencode(
                f"head sha: {plan['head']}\ndirty-tree digest: {plan['dirty_tree_digest']}\n"
                f"record: {record}\nplan: {plan_path}\n"
                f"result: plan only ({status}); no tests run\n"
            ))
        print(plan_text, end="")
        return 3 if status == "no_behavioral_target" else 0
    except Refused as exc:
        print(f"test-pr: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"test-pr: {exc}", file=sys.stderr)
        return 1


def run_tests(owner, options):
    root, record, _head, prune = _prepare_worktree_and_record(owner, options)
    # Sync under the caller's HOME; isolation hides uv's cache and managed Pythons.
    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    if owner.run(["uv", "sync", "--locked", "--quiet"], env=env)[0]:
        raise Refused("uv sync --locked failed (is uv.lock out of date with pyproject.toml?)")
    if sys.platform == "darwin":
        # zeta.worktrees needs only the stdlib and zeta.locking; import it from this checkout's
        # src/ without writing bytecode there before the test plan.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            from zeta.worktrees import exclude_from_spotlight
        finally:
            sys.dont_write_bytecode = dont_write
            del sys.path[0]
        exclude_from_spotlight(root / ".venv")

    # Allocate into a local before checking for a pending signal. No handler can
    # unwind between allocation and publication to this finally block.
    scratch = Path(tempfile.mkdtemp(prefix="zeta-test-pr.", dir="/tmp")).resolve()
    try:
        return run_isolated(owner, options, root, scratch, record, prune)
    finally:
        owner.clean()
        remove_scratch(scratch)


@contextmanager
def publish_record(owner, record, plan_bytes):
    with record.open("wb", buffering=0) as log:
        yield log
        if plan_bytes is not None:
            # Write this only after the normal result path, never on an interrupted run.
            owner.check()
            log.write(completion_marker(plan_bytes, log.tell()))


def run_isolated(owner, options, root, scratch, record, prune):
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
    if prune:
        prune_test_records(record.parent)
        owner.check()
    plan_path.write_text(plan_text, encoding="utf-8")
    status = plan["status"]
    with publish_record(owner, record, plan_text.encode("utf-8") if prune else None) as log:
        def write(text):
            log.write(os.fsencode(text))

        write(f"head sha: {plan['head']}\ndirty-tree digest: {plan['dirty_tree_digest']}\n"
              f"zeta.__file__: {imported}\nrecord: {record}\nplan: {plan_path}\n")
        if status == "no_changes":
            print("test-pr: no changed tests; no tests run")
            write("result: no changed tests; no tests run\n")
            return 0
        if status == "no_behavioral_target":
            print("test-pr: no behavioral target selected: non-test files changed but no test file changed; pass test paths explicitly", file=sys.stderr)
            write("result: no behavioral target selected; no tests run\n")
            return 3

        targets = [entry["path"] for entry in plan["targets"]]
        if options.targets:
            runs = [("explicit tests", targets)]
        elif len(targets) == 1:
            runs = [(f"file {targets[0]} (all changed tests)", targets)]
        else:
            runs = [(f"file {path}", [path]) for path in targets] + [("all changed tests", targets)]
        for index, (label, paths) in enumerate(runs):
            run_dir = scratch / f"r{index}"
            env = isolated_env(run_dir, venv)
            cmd = [python, "-m", "pytest"]
            if os.environ.get("GITHUB_ACTIONS") != "true":
                cmd.extend(["-p", "scripts.test_pr_xdist"])
            cmd.extend(["-q", *paths])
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, allow_abbrev=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--record")
    parser.add_argument("targets", nargs="*")
    return parser.parse_intermixed_args(argv)


def main_plan_if_selected(argv):
    options = parse_args(argv)
    if options.help:
        print(USAGE)
        return 0
    if not options.plan:
        return None
    return run_plan_only(options)


def main():
    options = parse_args()
    if options.help:
        print(USAGE)
        return 0
    if options.plan:
        return run_plan_only(options)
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
    enter_group()
    sys.exit(main())
