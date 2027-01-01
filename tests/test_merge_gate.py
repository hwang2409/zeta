"""scripts/merge_gate.py against real git, real subprocesses, and a scripted fake gh."""

from __future__ import annotations

import ast
import fcntl
import importlib.util
import inspect
import itertools
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/merge_gate.py"
GUARD = 20
CEILING = 240  # a gate run that keeps making progress: under faulthandler_timeout, so the test fails, not its worker
# verify --deadline-min on the fake clock (FAKE_CLOCK), which verify polls in 20 s steps: WAITS stops a verify that
# must stop waiting after 2 polls, SETTLES leaves 30; every gh call keeps at least 10 s of its timeout either way
WAITS, SETTLES = "0.5", "10"
REQUIRED = ["pytest (ubuntu-latest, py3.14)", "ruff"]
MAC = "pytest (macos-latest)"
PY312 = "pytest (ubuntu-latest)"  # main only, not required
GH_AUTH_ENV = {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "GH_HOST", "GH_REPO",
               "https_proxy", "http_proxy", "all_proxy", "no_proxy"}

# run and verify can use a fake clock that moves only while the gate sleeps, and a gate second of sleep takes 1 ms:
# its deadline counts polls, so how fast a loaded runner answers the fake gh cannot change a verify's outcome
FAKE_CLOCK = """\
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("merge_gate", sys.argv[1])
gate = sys.modules["merge_gate"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class Clock:
    now = 0.0

    def __getattr__(self, name):
        return getattr(time, name)

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        time.sleep(seconds / 1000)


gate.time = Clock()
# Keep the same virtual clock for an exec'd verifier; it starts with the caller's remaining budget.
popen = gate.subprocess.Popen


def start(args, *pos, **kw):
    if args[:2] == [sys.executable, sys.argv[1]] and args[4] == "verify-worker":
        args = [args[0], "-c", sys.orig_argv[2], *args[1:]]
    return popen(args, *pos, **kw)


gate.subprocess.Popen = start
sys.exit(gate.main(sys.argv[2:]))
"""

FAKE_GH = """\
import fcntl, fnmatch, json, os, re, subprocess, sys, time
scenario_path, log_path = os.environ["GH_FAKE"], os.environ["GH_FAKE_LOG"]
args = sys.argv[1:]


def refuse(key, why):
    # loud: the gate fixture fails the test on this record, even when a re-run hides the exit
    with open(log_path, "a") as log:
        log.write(json.dumps({"t": time.time(), "key": key, "argv": args}) + "\\n")
    sys.stderr.write(f"fake gh: {why}: gh {' '.join(args)}\\n")
    sys.stderr.flush()
    os._exit(97)


sys.excepthook = lambda kind, error, tb: refuse("FAKE ERROR", f"{kind.__name__}: {error}")
if args[:2] == ["api", "--include"]:
    path = args[4].removeprefix("repos/{owner}/{repo}/")
    # a workflow-run listing is per commit only in its query; every other key drops the query
    key = args[3] + " " + (path if path.startswith("actions/runs?") else path.split("?")[0])
elif args[0] == "api":  # a raw read such as a job log; real gh refuses a log with escapes without the flag
    if args[1] != "--allow-escape-sequences":
        sys.exit("the response contains terminal escape sequences; pass --allow-escape-sequences")
    key = "LOG " + args[2].removeprefix("repos/{owner}/{repo}/")
elif args[:2] in (["pr", "merge"], ["run", "rerun"]):
    key = args[1] + " " + args[2]
else:
    refuse("UNSCRIPTED", "no fake for this command")
with open(scenario_path + ".lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    scenario = json.load(open(scenario_path))
    counts_path = scenario_path + ".counts"
    counts = json.load(open(counts_path)) if os.path.exists(counts_path) else {}
    pattern = key if key in scenario else next((p for p in scenario if fnmatch.fnmatchcase(key, p)), None)
    replies = scenario.get(pattern) or [{"status": 404, "body": {"message": "Not Found"}}]
    index = counts.get(pattern, 0)
    reply = replies[min(index, len(replies) - 1)]
    while "until" in reply and os.path.exists(reply["until"]):
        index += 1
        reply = replies[min(index, len(replies) - 1)]
    if "until" not in reply:
        index += 1
    counts[pattern] = index
    # a merge that succeeds merges the PR: later reads of it show merge_commit_sha
    if key.startswith("merge ") and not reply.get("exit") and "raw" not in reply:
        counts["merged " + args[2]] = merge_sha(int(args[2]))
    if "branch" in reply:  # like github, a PR's head is the tip of its branch
        tip = subprocess.run(["git", "--git-dir", os.environ["GH_FAKE_ORIGIN"], "rev-parse", "refs/heads/" + reply["branch"]],
                             capture_output=True, text=True, check=True).stdout.strip()
        reply = {**reply, "body": {**reply["body"], "head": {**reply["body"].get("head", {}), "sha": tip}}}
    number = key.removeprefix("GET pulls/")
    if number.isdigit() and "merged " + number in counts and isinstance(reply.get("body"), dict):
        reply = {**reply, "body": {**reply["body"], "merged": True, "merge_commit_sha": counts["merged " + number]}}
    # like github, an event= query lists only the runs of that event
    event = re.search(r"[?&]event=([a-z_]+)", key)
    if event and isinstance(reply.get("body"), dict) and "workflow_runs" in reply["body"]:
        kept = [run for run in reply["body"]["workflow_runs"] if run.get("event", "push") == event[1]]
        reply = {**reply, "body": {**reply["body"], "workflow_runs": kept}}
    # atomic: a gate stopped by a signal kills this process mid-call; a torn counts file breaks every later call
    with open(counts_path + ".tmp", "w") as tmp:
        json.dump(counts, tmp)
    os.replace(counts_path + ".tmp", counts_path)
    with open(log_path, "a") as log:
        log.write(json.dumps({"t": time.time(), "key": key, "argv": args}) + "\\n")
if "wait_for_file" in reply:
    until = time.monotonic() + 20
    while not os.path.exists(reply["wait_for_file"]):
        if time.monotonic() >= until:
            refuse("FAKE ERROR", "timed out waiting for test to release GH")
        time.sleep(0.02)
status = reply.get("status", 200)
sys.stderr.write(reply.get("stderr", ""))
if "text" in reply:
    print(reply["text"])
    sys.exit(reply.get("exit", 0))
if "raw" in reply:
    print(reply["raw"])
    sys.exit(1)
if args[0] == "api":
    headers = "".join(f"{k}: {v}\\n" for k, v in reply.get("headers", {}).items())
    print(f"HTTP/2.0 {status} X\\n{headers}\\n{json.dumps(reply.get('body', {}))}")
    sys.exit(1 if status >= 400 else 0)
sys.exit(reply.get("exit", 0))
"""


def merge_sha(pr: int) -> str:
    """The merge commit the fake gh reports for a merged PR."""
    return "%040x" % (0xABC000 + pr)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, timeout=GUARD, capture_output=True, text=True
    ).stdout.strip()


class Repo:
    """A bare origin with main and refs/pull/<n>/head, plus a clone the gate runs in."""

    def __init__(self, root: Path) -> None:
        self.origin = root / "origin.git"
        self.work = root / "work"
        git(root, "init", "-q", "--bare", "-b", "main", str(self.origin))
        git(root, "clone", "-q", str(self.origin), str(self.work))
        git(self.work, "config", "user.email", "test@example.com")
        git(self.work, "config", "user.name", "test")
        git(self.work, "checkout", "-qb", "main")
        self.main = self.commit("base", {"a.txt": "1\n2\n3\n4\n5\n"})
        git(self.work, "push", "-q", "origin", "main")

    def commit(self, message: str, files: dict[str, str]) -> str:
        for name, text in files.items():
            (self.work / name).write_text(text)
        git(self.work, "add", ".")
        git(self.work, "commit", "-qm", message)
        return git(self.work, "rev-parse", "HEAD")

    def pull(self, pr: int, files: dict[str, str], base: str | None = None) -> str:
        git(self.work, "checkout", "-q", "--detach", base or self.main)
        head = self.commit(f"pr {pr}", files)
        self.publish(pr, head)
        return head

    def publish(self, pr: int, head: str) -> None:
        git(self.work, "push", "-q", "-f", "origin", f"{head}:refs/pull/{pr}/head")

    def advance_main(self, files: dict[str, str]) -> str:
        git(self.work, "checkout", "-q", "main")
        self.main = self.commit("main moves", files)
        git(self.work, "push", "-q", "origin", "main")
        return self.main

    def merge_main_into(self, pr: int, head: str) -> str:
        git(self.work, "checkout", "-q", "--detach", head)
        git(self.work, "merge", "-q", "--no-ff", "-m", "merge main", "main")
        merged = git(self.work, "rev-parse", "HEAD")
        self.publish(pr, merged)
        return merged


def pr_reply(head: str, labels: tuple[str, ...] = ()) -> dict:
    return {"body": {"head": {"sha": head}, "state": "open", "draft": False, "merged": False,
                     "labels": [{"name": name} for name in labels]}}


def runs_reply(*runs: tuple[str, str, str | None]) -> dict:
    return {"body": {"check_runs": [
        {"id": index, "name": name, "status": status, "conclusion": conclusion,
         "details_url": f"https://github.com/o/r/actions/runs/{500 + index}/job/{900 + index}"}
        for index, (name, status, conclusion) in enumerate(runs, 1)
    ]}}


MAC_GREEN = [(f"pytest (macos-latest, shard {n}/2)", "completed", "success") for n in (1, 2)] + [
    (MAC, "completed", "success")]
GREEN = runs_reply(*[(name, "completed", "success") for name in [*REQUIRED, PY312, "merge resolution"]], *MAC_GREEN)
PENDING = runs_reply(*[(name, "in_progress", None) for name in REQUIRED])


class Run:
    """One gate process with its output read by a thread, so waits are bounded by GUARD."""

    def __init__(self, proc: subprocess.Popen, gh_log_size: Callable[[], int] = lambda: 0) -> None:
        self.proc = proc
        self.gh_log_size = gh_log_size
        self.read = 0  # lines the reader took from the gate; with gh_log_size, the gate's progress
        self.lines: list[str] = []
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.read += 1
            self.queue.put(line)
        self.queue.put(None)

    def wait_for(self, needle: str) -> None:
        while not any(needle in line for line in self.lines):
            line = self.queue.get(timeout=GUARD)
            assert line is not None, f"exited before {needle!r}:\n{self.output}"
            self.lines.append(line)

    def finish(self) -> int:
        # a real-clock run is dozens of sequential gh and git processes, and a loaded CI runner slows each one:
        # fail when a whole GUARD passes with no progress (no gate line, no gh call), or past CEILING for a gate that loops
        start, mark = time.monotonic(), (self.read, self.gh_log_size())
        while True:
            try:
                code = self.proc.wait(timeout=GUARD)
                break
            except subprocess.TimeoutExpired:
                seen = (self.read, self.gh_log_size())
                if seen != mark and time.monotonic() - start < CEILING:
                    mark = seen
                    continue
                self.proc.kill()
                self.proc.wait(timeout=GUARD)
                self.reader.join(timeout=GUARD)
                self._drain()
                pytest.fail(f"gate still running after {time.monotonic() - start:.0f}s, its last {GUARD}s without "
                            f"a gate line or gh call or past {CEILING}s:\n{self.output}")
        self.reader.join(timeout=GUARD)
        self._drain()
        return code

    def _drain(self) -> None:
        while not self.queue.empty():
            line = self.queue.get_nowait()
            if line is not None:
                self.lines.append(line)

    @property
    def output(self) -> str:
        return "".join(self.lines)


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = Repo(tmp_path)
        self.state = tmp_path / "state"
        self.scenario_path = tmp_path / "scenario.json"
        self.log_path = tmp_path / "gh.log"
        self.scenario: dict[str, list[dict]] = {
            "GET branches/main/protection/required_status_checks": [{"body": {"contexts": REQUIRED}}],
            "GET compare/*": [{"body": {"behind_by": 0}}],
            "GET commits/*/check-runs": [GREEN],
            "merge *": [{}],
        }
        self.tmp = tmp_path
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "gh").write_text(f"#!{sys.executable}\n{inspect.getsource(merge_sha)}{FAKE_GH}")
        (bin_dir / "gh").chmod(0o755)
        # fail closed past the fake: a real gh has no login and no route out
        gh_home = tmp_path / "gh-home"
        gh_home.mkdir()
        offline = "http://127.0.0.1:9"
        self.env = {**{k: v for k, v in os.environ.items() if k not in GH_AUTH_ENV},
                    "PATH": f"{bin_dir}:{os.environ['PATH']}", "GH_CONFIG_DIR": str(gh_home),
                    **{f"XDG_{kind}_HOME": str(gh_home) for kind in ("CONFIG", "STATE", "CACHE", "DATA")},
                    "HTTPS_PROXY": offline, "HTTP_PROXY": offline, "ALL_PROXY": offline, "NO_PROXY": "",
                    "GH_FAKE": str(self.scenario_path), "GH_FAKE_LOG": str(self.log_path),
                    "GH_FAKE_ORIGIN": str(self.repo.origin)}
        self.runs: list[Run] = []

    def set(self, key: str, *replies: dict) -> None:
        self.scenario[key] = list(replies)

    def start(self, *args: str, fake_clock: bool = False, **intervals: float) -> Run:
        # atomic: the fake gh of a live run may be reading it; a torn read is an HTTP 0 refusal
        tmp = self.scenario_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.scenario))
        os.replace(tmp, self.scenario_path)
        fake_clock = fake_clock or args[0] == "verify"
        github = 20 if fake_clock else 0.02  # 20 fake-clock seconds take 20 ms of real time
        flags = {"poll_seconds": 0.02, "github_poll_seconds": github, "rate_limit_seconds": github,
                 "queue_grace_seconds": 900, **intervals}
        clock = ["-c", FAKE_CLOCK] if fake_clock else []
        command = [sys.executable, *clock, str(SCRIPT), "--state-dir", str(self.state), *args]
        if args[0] in ("run", "verify"):
            command += [f"--{k.replace('_', '-')}={v}" for k, v in flags.items()
                        if args[0] == "run" or k in ("github_poll_seconds", "rate_limit_seconds")]
        if args[0] == "take":
            take_flags = {"poll_seconds": 0.02, "queue_grace_seconds": 900, "hold_seconds": 900, **intervals}
            command += [f"--{k.replace('_', '-')}={v}" for k, v in take_flags.items()]
        run = Run(subprocess.Popen(command, cwd=self.repo.work, env=self.env, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT), self.gh_log_size)
        self.runs.append(run)
        return run

    def run(self, *args: str, fake_clock: bool = False, **intervals: float) -> tuple[int, str]:
        run = self.start(*args, fake_clock=fake_clock, **intervals)
        return run.finish(), run.output

    def gh_log_size(self) -> int:
        return self.log_path.stat().st_size if self.log_path.exists() else 0

    def calls(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines()]

    def call_keys(self) -> list[str]:
        return [call["key"] for call in self.calls()]

    def merges(self) -> list[list[str]]:
        return [call["argv"] for call in self.calls() if call["key"].startswith("merge ")]

    def lock_free(self, name: str) -> bool:
        with open(self.state / name, "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def receipt(self, key: str) -> dict | None:
        path = self.state / "receipts" / f"{key}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def queue_prs(self) -> list[int]:
        return [entry["pr"] for entry in json.loads((self.state / "queue.json").read_text())]

    def hold_pid(self, pr: int) -> int:
        owner = json.loads((self.state / "owner.json").read_text())
        if owner["pr"] == pr and self.lock_free("merge.lock") is False and owner["kind"] == "hold":
            return owner["pid"]
        return next(e["hold_pid"] for e in json.loads((self.state / "queue.json").read_text()) if e["pr"] == pr)

    def until(self, *args: str, done, **intervals: float) -> str:
        """Re-run a polled command, as the old shell callers do, until done(output)."""
        end = time.monotonic() + GUARD
        while True:
            code, output = self.run(*args, **intervals)
            if done(output):
                return output
            if time.monotonic() > end:
                pytest.fail(f"{args} never finished; last exit {code}:\n{output}")


def harnessed(tmp_path: Path):
    """The gate fixture's body: a Harness, and every check on its runs and gh calls at teardown."""
    harness = Harness(tmp_path)
    try:
        yield harness
    finally:
        for run in harness.runs:
            if run.proc.poll() is None:
                run.proc.kill()
            run.proc.wait(timeout=GUARD)
            run.proc.stdout.close()
        # take starts detached holds; each has this test's state dir on its command line
        subprocess.run(["pkill", "-KILL", "-f", str(harness.state)], timeout=GUARD, check=False)
        # no row ever merges past protection, and every merge is pinned to a head
        for argv in harness.merges():
            assert "--admin" not in argv
            assert argv[3:5] == ["--merge", "--match-head-commit"] and len(argv[5]) == 40
        assert not any("--admin" in call["argv"] for call in harness.calls())
        # every gh call reached a scripted fake reply
        assert not [c for c in harness.calls() if c["key"] in ("UNSCRIPTED", "FAKE ERROR")], harness.calls()


@pytest.fixture
def gate(tmp_path: Path):
    yield from harnessed(tmp_path)


def hold_pending(gate: Harness, pr: int, head: str) -> Path:
    """PR checks stay pending until the returned file exists."""
    go = gate.tmp / f"go-{pr}"
    gate.set(f"GET commits/{head}/check-runs", {**PENDING, "until": str(go)}, GREEN)
    return go


def test_two_live_contenders_merge_one_at_a_time_in_queue_order(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/13", pr_reply(h13))
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b")
    b.wait_for("#13 is #1 in the queue; lock owner #12")
    go.touch()
    assert a.finish() == 0, a.output
    assert b.finish() == 0, b.output
    keys = gate.call_keys()
    assert [argv[2] for argv in gate.merges()] == ["12", "13"]
    assert keys.index(f"GET commits/{h13}/check-runs") > keys.index("merge 12")


def test_queue_entry_keeps_the_reviewed_head_and_the_receipt_times_queue_lock_and_merge(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    train_scenario(gate, {12: h12, 13: h13})
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b", "--head", h13)
    b.wait_for("#13 is #1 in the queue; lock owner #12")
    queued = json.loads((gate.state / "queue.json").read_text())
    go.touch()
    assert a.finish() == 0, a.output
    assert b.finish() == 0, b.output
    assert [(e["pr"], e.get("head")) for e in queued] == [(13, h13)]
    first, second = gate.receipt(merge_sha(12)), gate.receipt(merge_sha(TRAIN))  # #13 alone is a train of one
    assert second["queued_at"] <= first["merged_at"] <= second["lock_at"] <= second["merged_at"], (first, second)
    assert first["queued_at"] <= first["lock_at"] <= first["merged_at"], first
    assert second["queued_at"] == queued[0]["joined_at"]


TRAIN_GREEN = runs_reply(*[(name, "completed", "success") for name in [*REQUIRED, PY312, "merge resolution"]],
                         *MAC_GREEN)
TRAIN = 900  # the train PR the fake github opens


def train_prs(gate: Harness, count: int = 8) -> None:
    """The fake github opens train PRs TRAIN, TRAIN + 1, ... in order; train PR TRAIN + i follows train/gate-<i+1>."""
    gate.set("POST pulls", *({"status": 201, "body": {"number": TRAIN + i}} for i in range(count)))
    for i in range(count):
        gate.set(f"GET pulls/{TRAIN + i}", {**pr_reply(""), "branch": f"train/gate-{i + 1}"})
    gate.set("PATCH pulls/*", {})
    gate.set("POST issues/*/comments", {"status": 201, "body": {}})


def train_scenario(gate: Harness, heads: dict[int, str]) -> None:
    """PRs 11 (no --head: never a member) and heads, train PRs that follow train/gate-<n>, and green checks."""
    for pr, head in heads.items():
        gate.set(f"GET pulls/{pr}", pr_reply(head))
    train_prs(gate)
    gate.set("GET commits/*/check-runs", TRAIN_GREEN)


def queue_behind_11(gate: Harness, heads: dict[int, str], **flags: list[str]) -> tuple[Run, Path, list[Run]]:
    """#11 holds the merge lock until the returned file exists; each of heads queues behind it with --head."""
    go = hold_pending(gate, 11, heads[11])
    first = gate.start("run", "11", "--lane", "a")
    first.wait_for("#11 took the merge lock")
    runs = []
    for place, (pr, head) in enumerate(list(heads.items())[1:], 1):
        runs.append(gate.start("run", str(pr), "--lane", f"l{pr}", "--head", head, *flags.get(str(pr), [])))
        runs[-1].wait_for(f"#{pr} is #{place} in the queue")
    return first, go, runs


def train_parents(gate: Harness, number: int = 1) -> list[list[str]]:
    """Parents of each commit on train/gate-<number>'s first-parent chain, newest first, down to main."""
    chain = git(gate.repo.origin, "rev-list", "--first-parent", "--parents", f"{gate.repo.main}..train/gate-{number}")
    return [line.split()[1:] for line in chain.splitlines()]


def test_ready_prs_queued_behind_a_merge_ride_one_gate_train(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    checkout = (git(gate.repo.work, "status", "--porcelain"), git(gate.repo.work, "rev-parse", "HEAD"))
    first, go, (a, b) = queue_behind_11(gate, heads)
    go.touch()
    assert first.finish() == 0, first.output
    assert a.finish() == 0, a.output
    assert b.finish() == 0, b.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    assert f"merged in gate train #{TRAIN} as {merge_sha(TRAIN)}" in a.output
    assert f"merged in gate train #{TRAIN} as {merge_sha(TRAIN)}" in b.output
    # a --no-ff merge of each head onto main, in queue order, built without touching the checkout
    assert train_parents(gate) == [[git(gate.repo.origin, "rev-parse", "train/gate-1^1"), heads[13]],
                                   [gate.repo.main, heads[12]]]
    assert (git(gate.repo.work, "status", "--porcelain"), git(gate.repo.work, "rev-parse", "HEAD")) == checkout
    assert not (gate.repo.work / ".git" / "FETCH_HEAD").exists()
    keys = gate.call_keys()
    assert {"PATCH pulls/12", "PATCH pulls/13", "POST issues/12/comments", "POST issues/13/comments"} <= set(keys)
    receipt = gate.receipt(merge_sha(TRAIN))
    assert {key: receipt[key] for key in ("schema_version", "pr", "head", "state", "merge_sha", "train")} == {
        "schema_version": 1, "pr": TRAIN, "head": gate.merges()[-1][5], "state": "green",
        "merge_sha": merge_sha(TRAIN), "train": "train/gate-1",
    }
    assert "macos_covered_by" not in receipt
    assert [(m["pr"], m["head"]) for m in receipt["members"]] == [(12, heads[12]), (13, heads[13])]
    # each member has its own admission, settled with the train's merge
    assert len({m["admission_key"] for m in receipt["members"]}) == 2
    for member in receipt["members"]:
        result = json.loads(admission_path(gate, member["admission_key"]).read_text())
        assert {key: result[key] for key in ("pr", "head", "state", "merge_sha", "merge_head", "train_pr")} == {
            "pr": member["pr"], "head": member["head"], "state": "green", "merge_sha": merge_sha(TRAIN),
            "merge_head": member["head"], "train_pr": TRAIN}
        assert result["required_check_conclusions"][MAC] == "success"
    assert not list(gate.state.glob("outcome-*.json"))
    body = next(c["argv"] for c in gate.calls() if c["key"] == "POST pulls")
    assert all(f"#{pr} | l{pr} | `{heads[pr]}`" in " ".join(body) for pr in (12, 13))


def test_a_member_that_needs_a_hand_merge_is_dropped_and_the_rest_ride(gate: Harness) -> None:
    heads = {11: gate.repo.pull(11, {"11.txt": "11"}), 12: gate.repo.pull(12, {"a.txt": "x\n2\n3\n4\n5\n"}),
             13: gate.repo.pull(13, {"a.txt": "y\n2\n3\n4\n5\n"}), 14: gate.repo.pull(14, {"14.txt": "14"})}
    train_scenario(gate, heads)
    first, go, (a, b, c) = queue_behind_11(gate, heads)
    go.touch()
    assert first.finish() == 0, first.output
    assert b.finish() == 4, b.output
    assert "#13 conflicts with #12; merge by hand" in b.output
    dropped = [r for r in admissions(gate) if r["pr"] == 13]
    assert [(r["state"], r["exit_code"], r["merge_sha"]) for r in dropped] == [("abandoned", 4, None)]
    assert a.finish() == 0, a.output
    assert c.finish() == 0, c.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    assert [parents[1] for parents in train_parents(gate)] == [heads[14], heads[12]]


def test_a_member_whose_head_moved_withdraws_and_the_rest_merge_in_a_rebuilt_train(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    go_train = gate.tmp / "go-train"
    for pr in (12, 13):  # the members' own heads are green; the train's checks wait for go_train
        gate.set(f"GET commits/{heads[pr]}/check-runs", TRAIN_GREEN)
    gate.set("GET commits/*/check-runs", {**PENDING, "until": str(go_train)}, TRAIN_GREEN)
    moved = gate.repo.pull(13, {"13.txt": "pushed during the train"})
    gate.repo.publish(13, heads[13])
    gate.set("GET pulls/13", {**pr_reply(heads[13]), "until": str(go_train)}, pr_reply(moved))
    first, go, (a, b) = queue_behind_11(gate, heads)
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    go_train.touch()
    assert a.finish() == 0, a.output
    assert b.finish() == 1, b.output
    assert first.finish() == 0, first.output
    # the moved member withdrew: its train closed unmerged, and the rest merged in a rebuilt train with its own CI
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN + 1)]
    assert f"PATCH pulls/{TRAIN}" in gate.call_keys()
    assert [parents[1] for parents in train_parents(gate, 2)] == [heads[12]]
    assert json.loads((gate.state / "queue.json").read_text()) == []


def merging_receipts(gate: Harness) -> list[str]:
    return [path.stem for path in (gate.state / "receipts").glob("*.json")
            if json.loads(path.read_text()).get("state") == "merging"]


def test_a_refused_train_merge_call_merges_nothing_and_blocks_no_rerun(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    gate.set(f"merge {TRAIN}", {"exit": 1, "stderr": "GraphQL: Base branch was modified. Review and try the merge again."})
    # the member's queue bound ends a wait on a merge that never settles
    first, go, (a, b) = queue_behind_11(gate, heads, **{"13": ["--queue-max-min", "0.3"]})
    go.touch()
    assert first.finish() == 0, first.output
    assert a.finish() == 3, a.output
    assert b.finish() == 3, b.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    assert merging_receipts(gate) == []
    assert {(r["pr"], r["state"]) for r in admissions(gate) if r["pr"] in (12, 13)} == {(12, "abandoned"),
                                                                                        (13, "abandoned")}
    code, output = gate.run("run", "13", "--lane", "l13", "--head", heads[13], queue_grace_seconds=0)
    assert code == 0, output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN), str(TRAIN + 1)]


@pytest.mark.parametrize("stop, rerun", [("kill", False), ("kill", True), ("term", False), ("term", True)])
def test_a_train_member_whose_run_stops_during_the_train_checks_still_rides_its_train(
        gate: Harness, stop: str, rerun: bool) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13, 14)}
    train_scenario(gate, heads)
    go_train = gate.tmp / "go-train"
    for pr in (12, 13, 14):  # the members' own heads are green; the train's checks wait for go_train
        gate.set(f"GET commits/{heads[pr]}/check-runs", TRAIN_GREEN)
    gate.set("GET commits/*/check-runs", {**PENDING, "until": str(go_train)}, TRAIN_GREEN)
    first, go, (a, b, c) = queue_behind_11(gate, heads)
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    if stop == "term":  # its lane stops it: the signal is not a withdrawal, and its train keeps its admission
        b.proc.terminate()
        assert b.finish() == 128 + signal.SIGTERM, b.output
    else:
        b.proc.kill()
        b.proc.wait(timeout=GUARD)
    again = None
    if rerun:  # its caller re-runs with the same reviewed head while the train waits
        again = gate.start("run", "13", "--lane", "l13", "--head", heads[13])
        again.wait_for("#13 is #1 in the queue")
    assert gate.run("status")[0] == 0  # a sweep while the train waits
    go_train.touch()
    assert a.finish() == 0, a.output
    assert c.finish() == 0, c.output
    if again:
        assert again.finish() == 0, again.output
        assert f"merged in gate train #{TRAIN}" in again.output
    assert first.finish() == 0, first.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    members = gate.receipt(merge_sha(TRAIN))["members"]
    assert [json.loads(admission_path(gate, m["admission_key"]).read_text())["state"] for m in members] == ["green"] * 3
    assert stop == "kill" or "gate train keeps its admission" in b.output, b.output
    stopped = json.loads(admission_path(gate, members[1]["admission_key"]).read_text()).get("run_stopped")
    assert bool(stopped) == (stop == "term" and not rerun), stopped  # a re-run that follows it clears the mark


def pause_outside_state_lock(gate: Harness, proc: subprocess.Popen) -> None:
    """SIGSTOP proc at a moment it does not hold state.lock, so the other gate processes keep going."""
    for _ in range(200):
        proc.send_signal(signal.SIGSTOP)
        _, status = os.waitpid(proc.pid, os.WUNTRACED)  # returns once the child is stopped
        assert os.WIFSTOPPED(status), status
        fd = os.open(gate.state / "state.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            proc.send_signal(signal.SIGCONT)
        finally:
            os.close(fd)
    pytest.fail("state.lock never free while the run was stopped")


def test_a_train_member_whose_queue_bound_passes_while_its_train_runs_still_merges(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    go_train = gate.tmp / "go-train"
    for pr in (12, 13):
        gate.set(f"GET commits/{heads[pr]}/check-runs", TRAIN_GREEN)
    gate.set("GET commits/*/check-runs", {**PENDING, "until": str(go_train)}, TRAIN_GREEN)
    started = time.monotonic()
    first, go, (a, b) = queue_behind_11(gate, heads, **{"13": ["--queue-max-min", "0.1"]})
    pause_outside_state_lock(gate, b.proc)  # a stalled host: #13's 6 s queue bound passes while its train runs
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    time.sleep(max(0.0, 7 - (time.monotonic() - started)))
    b.proc.send_signal(signal.SIGCONT)
    assert b.finish() == 3, b.output
    go_train.touch()
    assert a.finish() == 0, a.output
    assert first.finish() == 0, first.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    members = gate.receipt(merge_sha(TRAIN))["members"]
    records = [json.loads(admission_path(gate, m["admission_key"]).read_text()) for m in members]
    assert [(r["pr"], r["state"]) for r in records] == [(12, "green"), (13, "green")]
    assert "queue bound reached" in records[1]["run_stopped"]["reason"]
    assert "queue bound reached" in b.output and "gate train keeps its admission" in b.output, b.output


def test_a_stopped_member_of_a_train_that_failed_closed_keeps_its_queue_place(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    go_train = gate.tmp / "go-train"
    for pr in (12, 13):
        gate.set(f"GET commits/{heads[pr]}/check-runs", TRAIN_GREEN)
    gate.set("GET commits/*/check-runs", {**PENDING, "until": str(go_train)}, TRAIN_GREEN)
    gate.set(f"merge {TRAIN}", {"exit": 1, "stderr": "GraphQL: Base branch was modified."})
    first, go, (a, b) = queue_behind_11(gate, heads)
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    b.proc.terminate()
    assert b.finish() == 128 + signal.SIGTERM, b.output
    go_train.touch()
    assert a.finish() == 3, a.output
    assert first.finish() == 0, first.output
    # no run of #13 is left to take its exit 3: the driver keeps its FIFO place for a re-run
    places = json.loads((gate.state / "places.json").read_text())
    assert "13" in places, places
    assert [e["pr"] for e in json.loads((gate.state / "queue.json").read_text())] == [12]


def test_a_member_that_leaves_mid_train_is_dropped_and_the_rest_merge_after_a_rebuilt_ci_round(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13, 14)}
    train_scenario(gate, heads)
    go_train = gate.tmp / "go-train"
    for pr in (12, 13, 14):
        gate.set(f"GET commits/{heads[pr]}/check-runs", TRAIN_GREEN)
    gate.set("GET commits/*/check-runs", {**PENDING, "until": str(go_train)}, TRAIN_GREEN)
    first, go, (a, b, c) = queue_behind_11(gate, heads)
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    assert gate.run("leave", "13")[0] == 0
    assert b.finish() == 3, b.output
    go_train.touch()  # the driver's next poll sees the ended admission before it reads a verdict
    assert a.finish() == 0, a.output
    assert c.finish() == 0, c.output
    assert first.finish() == 0, first.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN + 1)]
    assert f"PATCH pulls/{TRAIN}" in gate.call_keys()  # the train with #13 closed unmerged
    assert [parents[1] for parents in train_parents(gate, 2)] == [heads[14], heads[12]]
    assert json.loads((gate.state / "queue.json").read_text()) == []


def test_a_member_whose_checks_are_not_done_stays_queued_and_rides_once_green(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    go13 = hold_pending(gate, 13, heads[13])
    first, go, (a, b) = queue_behind_11(gate, heads)
    go.touch()
    assert first.finish() == 0, first.output
    assert a.finish() == 0, a.output
    assert "#13 stays queued: required checks not green on its head" in a.output
    go13.touch()
    assert b.finish() == 0, b.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN), str(TRAIN + 1)]
    assert [m["pr"] for m in gate.receipt(merge_sha(TRAIN))["members"]] == [12]
    assert [m["pr"] for m in gate.receipt(merge_sha(TRAIN + 1))["members"]] == [13]


def test_a_hold_never_rides_a_train_even_on_the_entry_of_a_run_that_left_a_head(gate: Harness) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 13, 12)}
    train_scenario(gate, heads)
    first, go, (a,) = queue_behind_11(gate, {11: heads[11], 13: heads[13]})
    # #12's run is stopped in the queue (place kept), then its lead takes a hold on the same entry
    stopped = gate.start("run", "12", "--lane", "l12", "--head", heads[12])
    stopped.wait_for("#12 is #2 in the queue")
    stopped.proc.send_signal(signal.SIGTERM)
    assert stopped.finish() == 128 + signal.SIGTERM, stopped.output
    assert "you are #2 in the queue" in gate.run("take", "12", "l12")[1]
    assert [(e["pr"], e.get("head")) for e in json.loads((gate.state / "queue.json").read_text())] == [
        (13, heads[13]), (12, None)]
    go.touch()
    assert first.finish() == 0, first.output
    assert a.finish() == 0, a.output
    gate.until("take", "12", "l12", done=lambda out: "taken by #12" in out)
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    assert [m["pr"] for m in gate.receipt(merge_sha(TRAIN))["members"]] == [13]
    assert gate.run("release", "12")[0] == 0


def test_two_writer_epoch_bumpers_never_share_a_train(gate: Harness) -> None:
    (gate.repo.work / "src/zeta").mkdir(parents=True)
    gate.repo.advance_main({"src/zeta/storage_format.py": "X = 1\nWRITER_EPOCH: Final = 15\n"})
    bump = {"src/zeta/storage_format.py": "X = 1\nWRITER_EPOCH: Final = 16\n"}
    heads = {11: gate.repo.pull(11, {"11.txt": "11"}), 12: gate.repo.pull(12, {**bump, "12.txt": "12"}),
             13: gate.repo.pull(13, {**bump, "13.txt": "13"}), 14: gate.repo.pull(14, {"14.txt": "14"})}
    train_scenario(gate, heads)
    first, go, (a, b, c) = queue_behind_11(gate, heads)
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    pause(gate, c)  # live member #14 never polls between the train's merge and #13's turn: its entry lingers
    assert first.finish() == 0, first.output
    assert a.finish() == 0, a.output
    assert "#13 stays queued: #12 in this train already bumps WRITER_EPOCH" in a.output
    assert b.finish() == 0, b.output
    c.proc.send_signal(signal.SIGCONT)
    assert c.finish() == 0, c.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN), str(TRAIN + 1)]
    assert [parents[1] for parents in train_parents(gate)] == [heads[14], heads[12]]
    assert [parents[1] for parents in train_parents(gate, 2)] == [heads[13]], "#13 rode with a merged member"


def pause(gate: Harness, run: Run) -> None:
    """Stop run while this test holds the state lock, so the stopped run never holds it and the others never wait."""
    with open(gate.state / "state.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        run.proc.send_signal(signal.SIGSTOP)
        os.waitpid(run.proc.pid, os.WUNTRACED)  # stopped before the lock is free again


def test_killed_owner_frees_the_lock_without_an_age_wait(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/13", pr_reply(h13))
    hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b")
    b.wait_for("lock owner #12")
    a.proc.send_signal(signal.SIGKILL)
    assert a.finish() == -signal.SIGKILL
    assert b.finish() == 0, b.output
    assert [argv[2] for argv in gate.merges()] == ["13"]


def test_malformed_state_files_are_set_aside_and_never_grant_ownership(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.state.mkdir()
    (gate.state / "queue.json").write_text("{not json")
    (gate.state / "owner.json").write_text(json.dumps({"pr": 99, "nonce": "stale"}))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0, output
    assert [p.name.split(".corrupt-")[0] for p in gate.state.glob("*.corrupt-*")] == ["queue.json"]
    assert json.loads((gate.state / "owner.json").read_text())["pr"] == 12
    (gate.state / "queue.json").write_text("[1, 2]")
    code, output = gate.run("status")
    assert code == 0 and "held: free" in output and "malformed queue.json" in output


@pytest.mark.parametrize("tamper", ["replace-lock-file", "edit-nonce"])
def test_lost_ownership_refuses_without_merging(gate: Harness, tamper: str) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    if tamper == "replace-lock-file":
        (gate.state / "merge.lock.new").write_text("")
        os.replace(gate.state / "merge.lock.new", gate.state / "merge.lock")
    else:
        owner = json.loads((gate.state / "owner.json").read_text())
        (gate.state / "owner.json").write_text(json.dumps({**owner, "nonce": "someone else"}))
    assert a.finish() == 1, a.output
    assert "ownership lost" in a.output
    assert gate.merges() == []


def test_sigterm_while_holding_and_while_queued_merges_nothing_and_frees_locks(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/13", pr_reply(h13))
    hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b")
    b.wait_for("lock owner #12")
    b.proc.send_signal(signal.SIGTERM)
    assert b.finish() == 128 + signal.SIGTERM, b.output
    a.wait_for("ruff=pending")
    a.proc.send_signal(signal.SIGTERM)
    assert a.finish() == 128 + signal.SIGTERM, a.output
    assert gate.merges() == []
    assert gate.lock_free("merge.lock") and gate.lock_free("pr-12.lock") and gate.lock_free("pr-13.lock")
    assert gate.queue_prs() == [13]
    code, output = gate.run("status")
    assert code == 0 and "held: free" in output and "#13 (b) dead" in output
    # owner.json still names #12, a holder that is gone; dead #13 keeps its place without blocking the lock
    h14 = gate.repo.pull(14, {"d.txt": "d"})
    gate.set("GET pulls/14", pr_reply(h14))
    hold_pending(gate, 14, h14)
    c = gate.start("run", "14", "--lane", "c")
    c.wait_for("#14 took the merge lock")
    assert gate.queue_prs() == [13]
    c.proc.send_signal(signal.SIGTERM)
    assert c.finish() == 128 + signal.SIGTERM, c.output


def test_a_gh_call_that_misses_the_fake_fails_closed(gate: Harness) -> None:
    """Routing broken, so gh resolves past the fake: a real gh has no login and no route out, and nothing merges."""
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.env["PATH"] = os.environ["PATH"]
    code, output = gate.run("run", "12", "--lane", "a")
    assert code in (2, 3) and gate.calls() == [], output
    # gh not logged in (its message differs on actions runners), or no gh at all
    assert "GH_TOKEN environment variable" in output or "gh not found" in output, output


def test_head_change_before_merge_refuses(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12), pr_reply(h12), pr_reply("f" * 40))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 1 and "pull request changed before merge" in output
    assert gate.merges() == []


def test_given_head_that_no_longer_matches_refuses(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    code, output = gate.run("run", "12", "--lane", "a", "--head", "e" * 40)
    assert code == 1 and "head moved" in output
    assert gate.merges() == []


def test_base_moved_at_verification_refuses(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET compare/*", {"body": {"behind_by": 1}})
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 1 and "behind main by 1" in output
    assert gate.merges() == []


def test_duplicate_run_for_one_pr_exits_2_and_leaves_the_first_alone(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 2 and "duplicate" in output
    go.touch()
    assert a.finish() == 0, a.output
    assert [argv[5] for argv in gate.merges()] == [h12]


def test_behind_head_is_updated_and_the_new_head_is_merged(gate: Harness) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"c.txt": "c"})
    new = gate.repo.merge_main_into(12, old)
    gate.set("GET pulls/12", pr_reply(old), pr_reply(old), pr_reply(old), pr_reply(new))
    gate.set("PUT pulls/12/update-branch", {"status": 202, "body": {"message": "Updating"}})
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0, output
    update = next(call["argv"] for call in gate.calls() if call["key"] == "PUT pulls/12/update-branch")
    assert update[-2:] == ["-f", f"expected_head_sha={old}"]
    assert [argv[5] for argv in gate.merges()] == [new]


def test_a_long_queue_wait_does_not_count_against_the_lock_hold_bound(gate: Harness) -> None:
    """ZETA-488: the deadline starts at the merge lock, so a PR queued past it still updates, passes, and merges."""
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"c.txt": "c"})
    new = gate.repo.merge_main_into(12, old)
    h11 = gate.repo.pull(11, {"d.txt": "d"})
    gate.set("GET pulls/11", pr_reply(h11))
    gate.set("GET pulls/12", pr_reply(old), pr_reply(old), pr_reply(new))
    gate.set("PUT pulls/12/update-branch", {"status": 202, "body": {"message": "Updating"}})
    go = hold_pending(gate, 11, h11)
    first = gate.start("run", "11", "--lane", "a")
    first.wait_for("#11 took the merge lock")
    # fake clock: one queue poll (200 s) outlasts the 2 min deadline, and the merge still needs 90 s left
    queued = gate.start("run", "12", "--lane", "b", "--deadline-min", "2", fake_clock=True, poll_seconds=200)
    queued.wait_for("#12 is #1 in the queue; lock owner #11")
    go.touch()
    assert first.finish() == 0, first.output
    assert queued.finish() == 0, queued.output
    assert "head moved to" in queued.output
    assert [argv[5] for argv in gate.merges()] == [h11, new]


def admission_path(gate: Harness, key: str) -> Path:
    return gate.state / "receipts" / "admissions" / f"{key}.json"


def admissions(gate: Harness) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(admission_path(gate, "x").parent.glob("*.json"))]


def put_train_success(gate: Harness, member_head: str, key: str | None = None) -> None:
    """What a captain leaves once its train landed: the train's verifying receipt naming the member's admission, then
    that admission's merge_sha. Without key, the member's admission is the one queued for #12."""
    sha = merge_sha(TRAIN)
    put_receipt(gate, sha, "verifying", TRAIN)
    target = gate.state / "receipts" / f"{sha}.json"
    if key is None:
        key = next(e for e in json.loads((gate.state / "queue.json").read_text()) if e["pr"] == 12)["admission_key"]
        record = json.loads(admission_path(gate, key).read_text())
    else:
        admission_path(gate, key).parent.mkdir(parents=True, exist_ok=True)
        record = {"schema_version": 1, "admission_key": key, "pr": 12, "kind": "run", "head": member_head,
                  "state": "active", "admitted_at": time.time()}
    target.write_text(json.dumps({**json.loads(target.read_text()), "schema_version": 1, "merge_sha": sha,
                                  "members": [{"pr": 12, "head": member_head, "admission_key": key}]}))
    tmp = admission_path(gate, key).with_suffix(".tmp")
    tmp.write_text(json.dumps({**record, "merge_sha": sha, "train_pr": TRAIN}))
    tmp.replace(admission_path(gate, key))


def test_a_train_member_near_queue_expiry_can_verify_for_almost_50_minutes(gate: Harness) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(head))
    main = merge_sha(TRAIN)
    gate.set(f"GET commits/{main}/check-runs", PENDING, GREEN)
    gate.state.mkdir()
    with (gate.state / "merge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # One 2000 s queue sleep leaves 40 s; main goes green after 2990 s of verification.
        member = gate.start("run", "12", "--head", head, "--queue-max-min", "34", fake_clock=True,
                            poll_seconds=2000, github_poll_seconds=2990)
        member.wait_for("#12 is #1 in the queue")
        put_train_success(gate, head)
        assert member.finish() == 0, member.output
    assert gate.receipt(main)["state"] == "green"


def test_a_rerun_on_a_successful_train_outcome_stops_verifying_at_50_minutes(gate: Harness) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(head))
    main = merge_sha(TRAIN)
    put_train_success(gate, head, "a" * 32)
    # Main would be green at 3000 s, outside the verification bound but inside the 180 min queue bound.
    gate.set(f"GET commits/{main}/check-runs", PENDING, PENDING, PENDING, GREEN)
    code, output = gate.run("run", "12", "--head", head, fake_clock=True, github_poll_seconds=1000)
    assert code == 5, output
    assert "deadline reached" in output and "merged, main not verified yet: run verify" in output
    assert gate.receipt(main)["state"] == "verifying"


def test_a_queue_wait_past_the_queue_bound_exits_before_the_lock_and_records_why(gate: Harness) -> None:
    h11 = gate.repo.pull(11, {"d.txt": "d"})
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/11", pr_reply(h11))
    gate.set("GET pulls/12", pr_reply(h12))
    go = hold_pending(gate, 11, h11)
    first = gate.start("run", "11", "--lane", "a")
    first.wait_for("#11 took the merge lock")
    # fake clock: the live holder ahead outlasts #12's 1 min queue bound within one 200 s queue poll
    code, output = gate.run("run", "12", "--lane", "b", "--queue-max-min", "1", fake_clock=True, poll_seconds=200)
    assert code == 3, output
    assert "#12 took the merge lock" not in output
    assert "queue bound reached (1 min without the merge lock)" in output, output
    receipt = gate.receipt(f"12-{h12}")
    assert receipt is not None and receipt["state"] == "abandoned", receipt
    assert "queue bound reached" in receipt["reason"] and "queue place kept" in receipt["reason"]
    assert gate.queue_prs() == [12]
    go.touch()
    assert first.finish() == 0, first.output
    assert [argv[2] for argv in gate.merges()] == ["11"]


def test_a_hold_past_the_lock_hold_bound_gives_up_with_the_reason(gate: Harness) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"c.txt": "c"})
    new = gate.repo.merge_main_into(12, old)
    gate.set("GET pulls/12", pr_reply(old), pr_reply(old), pr_reply(new))
    gate.set("PUT pulls/12/update-branch", {"status": 202, "body": {"message": "Updating"}})
    gate.set(f"GET commits/{new}/check-runs", PENDING)
    # fake clock: 50 s github polls; the third poll after the lock would pass the 2 min bound
    code, output = gate.run("run", "12", "--lane", "a", "--deadline-min", "2", fake_clock=True,
                            github_poll_seconds=50)
    assert code == 3, output
    assert "head moved to" in output
    assert "lock-hold bound reached (2 min since #12 took the merge lock)" in output, output
    assert gate.merges() == []
    assert gate.lock_free("merge.lock") and gate.lock_free("pr-12.lock")


# ZETA-643: required checks on backlogged GitHub Actions: shards and ruff queued with no runner, no aggregate yet;
# a running advisory macOS shard (another runner pool) does not count
QUEUED = runs_reply(*[(f"pytest (ubuntu-latest, py3.14, shard {n}/8)", "queued", None) for n in (1, 2)],
                    ("ruff", "queued", None), ("pytest (macos-latest, shard 1/2)", "in_progress", None))


def test_required_checks_waiting_for_a_runner_pause_the_lock_hold_bound(gate: Harness) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(head))
    # fake clock: ten 50 s polls queued (500 s, past the 3 min bound), one running poll, then green
    gate.set(f"GET commits/{head}/check-runs", *[QUEUED] * 10, PENDING, GREEN)
    code, output = gate.run("run", "12", "--lane", "a", "--deadline-min", "3", fake_clock=True,
                            github_poll_seconds=50)
    assert code == 0, output
    assert [argv[5] for argv in gate.merges()] == [head]


def test_required_checks_queued_past_the_hold_cap_give_up_naming_the_cap(gate: Harness) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(head))
    gate.set(f"GET commits/{head}/check-runs", QUEUED)
    code, output = gate.run("run", "12", "--lane", "a", "--deadline-min", "3", "--hold-cap-min", "10",
                            fake_clock=True, github_poll_seconds=50)
    assert code == 3, output
    assert "lock-hold cap reached (10 min since #12 took the merge lock" in output, output
    assert "pytest (ubuntu-latest, py3.14, shard 1/8)" in output.split("lock-hold cap reached")[1], output
    assert gate.merges() == []
    assert gate.lock_free("merge.lock") and gate.lock_free("pr-12.lock")


def test_update_branch_conflict_exits_4(gate: Harness) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"c.txt": "c"})
    gate.set("GET pulls/12", pr_reply(old))
    gate.set("PUT pulls/12/update-branch",
             {"status": 422, "body": {"message": "merge conflict between base and head"}})
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 4 and "update-branch conflict" in output
    assert gate.merges() == []
    assert gate.lock_free("merge.lock")


def test_a_labeled_pr_merges_on_required_checks_and_merge_resolution_while_macos_is_queued(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12, ("macos",)))
    green = [(name, "completed", "success") for name in REQUIRED]
    resolution = gate.tmp / "merge-resolution"
    gate.set(f"GET commits/{h12}/check-runs", {**runs_reply(*green, ("pytest (macos-latest, shard 1/2)", "queued", None),
                                                            (MAC, "queued", None)), "until": str(resolution)},
             runs_reply(*green, ("merge resolution", "completed", "success"),
                        ("pytest (macos-latest, shard 1/2)", "queued", None), (MAC, "queued", None)))
    a = gate.start("run", "12", "--lane", "a")  # a solo turn: the PR's own checks
    a.wait_for("merge resolution=missing")  # merge resolution is waited for, like a required check
    assert gate.merges() == []
    resolution.touch()
    assert a.finish() == 0, a.output
    assert [argv[5] for argv in gate.merges()] == [h12]
    # no macOS wait, job read, or rerun; check_runs reads only each macOS check's run event (dispatched)
    assert not [key for key in gate.call_keys()
                if key.startswith(("GET actions/", "rerun ")) and not re.fullmatch(r"GET actions/runs/\d+", key)]


NO_RUNNER = "The job was not acquired by Runner of type hosted even after multiple attempts"
SUPERSEDED = "Canceling since a higher priority waiting request for ci-macos-pr-12 exists"


@pytest.mark.parametrize(("case", "attempt", "shard", "note"), [
    ("not acquired", 1, "cancelled", NO_RUNNER),
    ("not acquired again", 2, "cancelled", NO_RUNNER),
    ("test failure", 1, "failure", NO_RUNNER),
    ("normal cancel", 1, "cancelled", SUPERSEDED),
    ("duplicate verify", 1, "cancelled", NO_RUNNER),
    ("ruff red", 1, "cancelled", NO_RUNNER),
    ("run in progress", 1, "cancelled", NO_RUNNER),
])
def test_main_macos_shard_not_acquired_by_a_runner_is_rerun(
    gate: Harness, case: str, attempt: int, shard: str, note: str
) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(12)
    gate.set("GET pulls/12", pr_reply(h12))
    red_mac = runs_reply(*[(name, "completed", "failure" if case == "ruff red" and name == "ruff" else "success")
                           for name in REQUIRED],
                         ("pytest (macos-latest, shard 2/2)", "completed", shard), (MAC, "completed", "failure"),
                         (PY312, "completed", "success"))
    go = gate.tmp / "go-main"
    if case == "duplicate verify":  # GitHub lists the rerun's new check runs late: the cancelled one stays latest
        gate.set(f"GET commits/{main}/check-runs", {**red_mac, "until": str(go)}, GREEN)
    elif case == "run in progress":  # the macOS aggregate check completes before its run does
        gate.set(f"GET commits/{main}/check-runs", red_mac, red_mac, GREEN)
    else:
        gate.set(f"GET commits/{main}/check-runs", red_mac, GREEN)
    gate.set("GET actions/runs/*/jobs", {"body": {"jobs": [
        {"id": 901, "name": "pytest (macos-latest, shard 1/2)", "conclusion": "success"},
        {"id": 902, "name": "pytest (macos-latest, shard 2/2)", "conclusion": shard},
        {"id": 903, "name": MAC, "conclusion": "failure"},
    ]}})
    run = {"body": {"status": "completed", "run_attempt": attempt}}
    if case == "run in progress":
        gate.set("GET actions/runs/*", {"body": {"status": "in_progress", "run_attempt": attempt}}, run)
    else:
        gate.set("GET actions/runs/*", run)
    gate.set("GET check-runs/*/annotations", {"body": [{"message": note}]})
    gate.set("rerun *", {})

    def reruns() -> list[list[str]]:
        return [call["argv"] for call in gate.calls() if call["key"].startswith("rerun")]

    reran = f"macOS shard not acquired by a runner: reran jobs 902 of run 504 attempt {attempt}"
    if case == "duplicate verify":
        a = gate.start("run", "12", "--lane", "a")
        a.wait_for(reran)
        lock = gate.state / "receipts" / f"{main}.lock"
        worker = int(lock.read_text())
        assert worker != a.proc.pid
        assert f"verifying main in pid {worker}: {main}" in a.output
        a.proc.send_signal(signal.SIGKILL)
        assert a.finish() == -signal.SIGKILL
        # The detached worker still owns the receipt and has already recorded the one allowed rerun.
        code, output = gate.run("verify", main)
        assert code == 2 and f"owned by pid {worker}" in output, output
        assert reruns() == [["run", "rerun", "504", "--failed"]]
        os.kill(worker, signal.SIGKILL)
        # The worker is no longer our child. Wait for the kernel to release its lock, not for a guessed delay.
        subprocess.run([sys.executable, "-c", "import fcntl, sys; fcntl.flock(open(sys.argv[1], 'a'), fcntl.LOCK_EX)",
                        str(lock)], check=True, timeout=GUARD)
        code, output = gate.run("verify", "--deadline-min", WAITS)
        assert code == 5 and reran not in output, output
        go.touch()
        code, output = gate.run("verify")
        assert code == 0 and f"main {main[:12]} (#12) green" in output, output
    else:
        code, output = gate.run("run", "12", "--lane", "a")
        if case in ("not acquired", "not acquired again", "run in progress"):
            assert code == 0 and f"main {main[:12]} (#12) green" in output, output
        elif case == "ruff red":
            assert code == 6 and f"main {main[:12]} (#12) red: ruff, {MAC}" in output, output
        else:
            assert code == 6 and f"main {main[:12]} (#12) red: {MAC}" in output, output
            assert gate.receipt(main)["failing"] == [MAC]
    rerunning = case in ("not acquired", "not acquired again", "duplicate verify", "run in progress")
    if rerunning:
        assert reruns() == [["run", "rerun", "504", "--failed"]], reruns()
        assert reran in output or case == "duplicate verify", output
        receipt = gate.receipt(main)
        assert [(r["run"], r["attempt"], r["jobs"]) for r in receipt["macos_reruns"]] == [(504, attempt, [902])]
    else:
        assert reruns() == [], reruns()


def test_rate_limit_waits_the_full_interval_before_the_next_call(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET branches/main/protection/required_status_checks",
             {"status": 403, "headers": {"x-ratelimit-remaining": "0"},
              "body": {"message": "API rate limit exceeded"}},
             {"body": {"contexts": REQUIRED}})
    code, output = gate.run("run", "12", "--lane", "a", rate_limit_seconds=0.5)
    assert code == 0, output
    calls = [c for c in gate.calls() if c["key"] == "GET branches/main/protection/required_status_checks"]
    # test-contract: latency the rate-limit interval itself is the contract
    assert calls[1]["t"] - calls[0]["t"] >= 0.5


def test_403_text_in_urls_or_a_plain_forbidden_is_not_a_rate_limit(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    green = runs_reply(*[(name, "completed", "success") for name in [*REQUIRED, "merge resolution"]])
    for run in green["body"]["check_runs"]:
        run["details_url"] = "https://github.com/o/r/actions/runs/403/job/4031?status=403"
        run["output"] = {"summary": "HTTP 403 rate limit text in a log"}
    gate.set(f"GET commits/{h12}/check-runs", green)
    # a misread rate limit would sleep past the deadline and exit 3
    code, output = gate.run("run", "12", "--lane", "a", "--deadline-min", "2", rate_limit_seconds=3000)
    assert code == 0, output
    assert "rate limit" not in output
    gate.repo.publish(13, h12)
    gate.set("GET pulls/13", pr_reply(h12))
    gate.set("GET branches/main/protection/required_status_checks",
             {"status": 403, "body": {"message": "Resource not accessible by integration"}})
    code, output = gate.run("run", "13", "--lane", "a", "--deadline-min", "2", rate_limit_seconds=3000)
    assert code == 1 and "HTTP 403" in output, output


@pytest.mark.parametrize("reply", [{"status": 502, "body": {"message": "Bad Gateway"}},
                                   {"raw": "", "stderr": "To get started with GitHub CLI, please run:  gh auth login"}])
def test_transient_github_error_while_holding_requeues_without_merging(gate: Harness, reply: dict) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set(f"GET commits/{h12}/check-runs", reply)
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 3 and "#12 took the merge lock" in output and "transient error" in output, output
    # a permanent gh failure must be visible, not just "HTTP 0"
    assert "stderr" not in reply or "gh auth login" in output
    assert gate.lock_free("merge.lock")
    assert gate.merges() == []


def test_cancelled_required_run_is_rerun_at_most_twice(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    cancelled = runs_reply((REQUIRED[0], "completed", "success"), (REQUIRED[1], "completed", "cancelled"))
    gate.set(f"GET commits/{h12}/check-runs", cancelled)
    gate.set("rerun *", {})
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 1 and "cancelled again after 2 reruns" in output
    assert [k for k in gate.call_keys() if k.startswith("rerun")] == ["rerun 502", "rerun 502"]
    assert gate.merges() == []


def test_leave_drops_the_entry_and_a_later_run_rejoins_at_the_back(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    h14 = gate.repo.pull(14, {"d.txt": "d"})
    for pr, head in ((12, h12), (13, h13), (14, h14)):
        gate.set(f"GET pulls/{pr}", pr_reply(head))
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b")
    b.wait_for("#13 is #1 in the queue")
    c = gate.start("run", "14", "--lane", "c")
    c.wait_for("#14 is #2 in the queue")
    assert gate.run("leave", "13")[0] == 0
    assert b.finish() == 3 and "left the queue" in b.output
    b = gate.start("run", "13", "--lane", "b")
    b.wait_for("#13 is #2 in the queue")
    go.touch()
    assert [a.finish(), c.finish(), b.finish()] == [0, 0, 0]
    assert [argv[2] for argv in gate.merges()] == ["12", "14", "13"]


def held_by(pr: int, lane: str, place: int) -> str:
    return rf"held by #{pr} \({lane}\) for \d+s; you are #{place} in the queue; retry\n"


def test_take_is_fifo_in_the_old_wording_and_release_hands_to_the_next(gate: Harness) -> None:
    assert gate.run("take", "12", "a") == (0, "taken by #12 (a)\n")
    code, output = gate.run("take", "13", "b")
    assert code == 1 and re.fullmatch(held_by(12, "a", 1), output), output
    code, output = gate.run("take", "14", "c")
    assert code == 1 and re.fullmatch(held_by(12, "a", 2), output), output
    code, output = gate.run("status")
    lines = output.splitlines()
    assert code == 0 and re.fullmatch(r"held: 12 a \d+", lines[0]), output
    assert lines[1] == "queue:" and lines[2].startswith("1. #13 (b)") and lines[3].startswith("2. #14 (c)")
    assert gate.run("release", "13") == (1, "not held by #13 (owner #12)\n")
    assert gate.run("renew", "13") == (1, "not held by #13 (owner #12)\n")
    assert gate.run("renew", "12") == (0, "")
    assert gate.run("release", "12") == (0, "released #12\n")
    gate.until("take", "13", "b", done=lambda out: "taken by #13 (b)" in out)
    code, output = gate.run("take", "14", "c")
    assert code == 1 and re.fullmatch(held_by(13, "b", 1), output), output
    assert gate.run("release", "13") == (0, "released #13\n")
    gate.until("take", "14", "c", done=lambda out: "taken by #14 (c)" in out)


def test_leave_stops_the_hold_and_a_later_take_rejoins_at_the_back(gate: Harness) -> None:
    for pr, lane in ((12, "a"), (13, "b"), (14, "c")):
        gate.run("take", str(pr), lane)
    assert gate.queue_prs() == [13, 14]
    assert gate.run("leave", "13")[0] == 0
    assert gate.lock_free("pr-13.lock") and gate.queue_prs() == [14]
    code, output = gate.run("take", "13", "b")
    assert code == 1 and re.fullmatch(held_by(12, "a", 2), output), output


def set_hold_pid(gate: Harness, pr: int, pid: int) -> None:
    with open(gate.state / "state.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = json.loads((gate.state / "queue.json").read_text())
        next(e for e in entries if e["pr"] == pr)["hold_pid"] = pid
        (gate.state / "queue.json").write_text(json.dumps(entries))


def test_queued_hold_whose_place_was_taken_over_exits(gate: Harness) -> None:
    gate.run("take", "12", "a")
    gate.run("take", "13", "b")
    set_hold_pid(gate, 13, os.getpid())
    gate.until("status", done=lambda out: "#13 (b) dead" in out)
    assert "a run for #13 took over the queue place" in (gate.state / "hold-13.log").read_text()


def test_leave_signals_only_the_recorded_holder_of_the_pr_lock(gate: Harness) -> None:
    # a stale queue pid of a killed hold, reused by an unrelated process that happens to hold the pr lock
    locker = f"import fcntl, sys; f = open({str(gate.state / 'pr-13.lock')!r}, 'a'); "
    locker += "fcntl.flock(f, fcntl.LOCK_EX); print('ready', flush=True); sys.stdin.read()"
    gate.state.mkdir()
    bystander = Run(subprocess.Popen([sys.executable, "-c", locker], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True))
    try:
        bystander.wait_for("ready")
        entry = {"pr": 13, "lane": "b", "joined_at": time.time(), "seen_at": time.time(), "hold_pid": bystander.proc.pid}
        (gate.state / "queue.json").write_text(json.dumps([entry]))
        assert gate.run("leave", "13")[0] == 0
        assert bystander.proc.poll() is None, "leave signalled a pid that is not the recorded pr lock holder"
    finally:
        bystander.proc.kill()
        bystander.finish()
        bystander.proc.stdin.close()
        bystander.proc.stdout.close()


def test_duplicate_take_refreshes_the_one_hold(gate: Harness) -> None:
    gate.run("take", "12", "a")
    gate.run("take", "13", "b")
    holds = gate.hold_pid(12), gate.hold_pid(13)
    assert gate.run("take", "12", "a")[1] == "taken by #12 (a)\n"
    assert re.fullmatch(held_by(12, "a", 1), gate.run("take", "13", "b")[1])
    assert (gate.hold_pid(12), gate.hold_pid(13)) == holds


def test_take_waits_behind_a_run_and_a_run_takes_over_a_queued_hold(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/13", pr_reply(h13))
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    code, output = gate.run("take", "13", "b")
    assert code == 1 and re.fullmatch(held_by(12, "a", 1), output), output
    code, output = gate.run("take", "14", "c")
    assert code == 1 and re.fullmatch(held_by(12, "a", 2), output), output
    b = gate.start("run", "13")
    b.wait_for("#13 took over its hold")
    b.wait_for("#13 is #1 in the queue; lock owner #12")
    go.touch()
    assert [a.finish(), b.finish()] == [0, 0], b.output
    assert [argv[2] for argv in gate.merges()] == ["12", "13"]
    gate.until("take", "14", "c", done=lambda out: "taken by #14 (c)" in out)


def test_run_takes_over_its_own_held_take_with_no_window_for_a_queued_run(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h14 = gate.repo.pull(14, {"d.txt": "d"})
    train_scenario(gate, {12: h12, 14: h14})
    assert gate.run("take", "12", "a")[0] == 0
    c = gate.start("run", "14", "--lane", "c")
    c.wait_for("#14 is #1 in the queue; lock owner #12")
    a = gate.start("run", "12", "--head", h12)
    assert [a.finish(), c.finish()] == [0, 0], a.output + c.output
    assert "#12 took over its hold" in a.output
    assert [argv[2] for argv in gate.merges()] == [str(TRAIN), "14"]


def test_killed_hold_frees_the_lock(gate: Harness) -> None:
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    gate.set("GET pulls/13", pr_reply(h13))
    gate.run("take", "12", "a")
    b = gate.start("run", "13", "--lane", "b")
    b.wait_for("lock owner #12")
    os.kill(gate.hold_pid(12), signal.SIGKILL)
    assert b.finish() == 0, b.output
    assert [argv[2] for argv in gate.merges()] == ["13"]


def test_unrefreshed_hold_leaves_the_queue_and_unrenewed_hold_releases(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h15 = gate.repo.pull(15, {"e.txt": "e"})
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/15", pr_reply(h15))
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    assert gate.run("take", "14", "d", queue_grace_seconds=60)[0] == 1
    c = gate.start("run", "15", "--lane", "e")
    c.wait_for("#15 is #2 in the queue")
    # the idle clock of a hold is the mtime of its last take; set it back past the window
    os.utime(gate.state / "hold-14.seen", (0, 0))
    c.wait_for("#15 is #1 in the queue")
    assert "#14 not refreshed by take; left the queue" in (gate.state / "hold-14.log").read_text()
    assert gate.run("take", "16", "f", hold_seconds=60)[0] == 1
    go.touch()
    assert [a.finish(), c.finish()] == [0, 0], c.output
    gate.until("status", done=lambda out: out.startswith("held: 16 f "))
    os.utime(gate.state / "hold-16.seen", (0, 0))
    gate.until("status", done=lambda out: out == "held: free\nqueue:\nreceipts:\n")
    assert "#16 not renewed" in (gate.state / "hold-16.log").read_text()
    assert [argv[2] for argv in gate.merges()] == ["12", "15"]


def merged_reply(pr: int, head: str) -> dict:
    reply = pr_reply(head)
    reply["body"] |= {"merged": True, "merge_commit_sha": merge_sha(pr)}
    return reply


def test_run_verifier_survives_a_killed_caller(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(12)
    gate.set("GET pulls/12", pr_reply(h12))
    go = gate.tmp / "go-main"
    gate.set(f"GET commits/{main}/check-runs", {**PENDING, "until": str(go)}, GREEN)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for(f"main {main[:12]}: ")
    assert gate.lock_free("merge.lock")  # released before verifying
    # the run keeps the pr lock while it verifies: an old caller's take cannot start a hold for the merged PR
    assert gate.run("take", "12", "a") == (1, "#12 is not in the queue; retry\n")
    assert gate.lock_free("merge.lock")
    assert gate.receipt(f"12-{h12}") is None
    times = {"updated_at": 0, "queued_at": 0, "lock_at": 0, "merged_at": 0}
    receipt = gate.receipt(main)
    assert receipt | times == {"admission_key": receipt["admission_key"], "schema_version": 1, "state": "verifying",
                               "pr": 12, "head": h12, "lane": "a", "merge_sha": main, **times}
    pending = json.loads(admission_path(gate, receipt["admission_key"]).read_text())
    assert (pending["state"], pending["merge_sha"], pending["macos_coverage"]) == ("active", main, "pending")
    worker = int((gate.state / "receipts" / f"{main}.lock").read_text())
    assert worker != a.proc.pid
    a.proc.send_signal(signal.SIGKILL)
    assert a.finish() == -signal.SIGKILL
    code, output = gate.run("status")
    assert code == 0 and f"{main} verifying #12 (a) verifier pid {worker}" in output, output
    assert "recovery started" not in output
    go.touch()
    gate.until("status", done=lambda out: main not in out)
    settled = gate.receipt(main)
    assert {key: settled[key] for key in ("schema_version", "pr", "head", "state", "merge_sha", "failing")} == {
        "schema_version": 1, "pr": 12, "head": h12, "state": "green", "merge_sha": main, "failing": [],
    }
    assert "macos_covered_by" not in settled
    assert [argv[2] for argv in gate.merges()] == ["12"]


def test_second_verifier_of_a_receipt_exits_2(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(12)
    gate.set("GET pulls/12", pr_reply(h12))
    go = gate.tmp / "go-main"
    gate.set(f"GET commits/{main}/check-runs", {**PENDING, "until": str(go)}, GREEN)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for(f"main {main[:12]}: ")
    for args in (("verify", main), ("verify",)):
        code, output = gate.run(*args)
        assert code == 2 and "duplicate" in output, output
    worker = int((gate.state / "receipts" / f"{main}.lock").read_text())
    assert worker != a.proc.pid
    assert f"owned by pid {worker}" in output
    code, output = gate.run("status")
    assert f"{main} verifying #12 (a) verifier pid {worker}" in output, output
    assert "recovery started" not in output
    go.touch()
    assert a.finish() == 0, a.output


def test_run_killed_before_reading_the_merge_commit_is_settled_by_the_next_run(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12))
    a = gate.start("run", "12", "--lane", "a", github_poll_seconds=30)
    a.wait_for("merged #12 at head")
    a.proc.send_signal(signal.SIGKILL)
    assert a.finish() == -signal.SIGKILL
    assert gate.receipt(f"12-{h12}")["state"] == "merging"
    code, output = gate.run("status")
    assert f"12-{h12} merging #12 (a) no run: verify settles it" in output, output
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0 and f"#12 merged as {merge_sha(12)}" in output, output
    assert gate.receipt(f"12-{h12}") is None and gate.receipt(merge_sha(12))["state"] == "green"
    assert len(gate.merges()) == 1


def test_run_settles_a_merging_receipt_from_a_pr_read_under_the_pr_lock(gate: Harness) -> None:
    # the merge of the run that held the pr lock lands after this run's first read
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    put_receipt(gate, f"12-{h12}", "merging", 12)
    gate.set("GET pulls/12", pr_reply(h12), merged_reply(12, h12))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0 and f"#12 merged as {merge_sha(12)}" in output, output
    assert gate.receipt(f"12-{h12}") is None and gate.receipt(merge_sha(12))["state"] == "green"
    assert gate.merges() == []


@pytest.mark.parametrize("landed", [False, True])
def test_failed_merge_call_leaves_a_merging_receipt_that_verify_settles(gate: Harness, landed: bool) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    after = merged_reply(12, h12) if landed else pr_reply(h12)
    gate.set("GET pulls/12", pr_reply(h12), pr_reply(h12), pr_reply(h12), after)
    gate.set("merge *", {"exit": 1, "stderr": "HTTP 502: Bad Gateway"})
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 1 and "502" in output and "merge may have landed" in output, output
    assert gate.receipt(f"12-{h12}")["state"] == "merging"
    code, output = gate.run("verify")
    assert code == 0, output
    assert gate.receipt(f"12-{h12}") is None
    if landed:
        assert gate.receipt(merge_sha(12))["state"] == "green"
    else:
        assert "#12 did not merge" in output and gate.receipt(merge_sha(12)) is None


@pytest.mark.parametrize("broken", [("ruff", "failure"), (MAC, "cancelled"), (PY312, "failure")])
def test_red_main_ends_in_a_red_receipt_naming_the_failed_checks(gate: Harness, broken: tuple[str, str]) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(12)
    gate.set("GET pulls/12", pr_reply(h12))
    name, conclusion = broken
    # red as soon as one check fails, even with macOS still running
    others = [(MAC, "in_progress", None)] if name == "ruff" else []
    others += [(n, "completed", "success") for n in (MAC, PY312) if n != name and name != "ruff"]
    gate.set(f"GET commits/{main}/check-runs", runs_reply(
        *[(n, "completed", "success") for n in REQUIRED if n != name], (name, "completed", conclusion), *others,
    ))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 6 and f"main {main[:12]} (#12) red: {name}" in output, output
    assert gate.receipt(main)["state"] == "red" and gate.receipt(main)["failing"] == [name]
    calls = len(gate.calls())
    code, output = gate.run("verify", main)
    assert code == 6 and "already red" in output, output
    # one read to see that no newer attempt exists (plus the event of its macOS run: a dispatch is not main's), and
    # no polling loop
    reads = gate.call_keys()[calls:]
    assert reads[0] == f"GET commits/{main}/check-runs" and all(key.startswith("GET actions/runs/") for key in reads[1:])
    assert len(reads) <= 2, reads


RED_MAC = runs_reply(*[(name, "completed", "success") for name in REQUIRED],
                     (MAC, "completed", "failure"), (PY312, "completed", "success"))  # macOS check-run id 3


@pytest.mark.parametrize("case, recorded, current, code, failing", [
    ("newer attempt green", {MAC: 1}, GREEN, 0, []),
    ("old receipt with no record", None, GREEN, 0, []),
    ("same attempt", {MAC: 3}, RED_MAC, 6, [MAC]),
    ("newer attempt still red", {MAC: 1}, runs_reply(
        (REQUIRED[0], "completed", "success"), ("ruff", "completed", "failure"),
        (MAC, "completed", "success"), (PY312, "completed", "success")), 6, ["ruff"]),
    ("concurrent owner", {MAC: 1}, GREEN, 2, [MAC]),
])
def test_verify_sha_rechecks_a_red_receipt_only_on_a_newer_attempt(
    gate: Harness, case: str, recorded: dict | None, current: dict, code: int, failing: list[str]
) -> None:
    # a macOS shard GitHub never gave a runner made main red; a manual rerun of the run may have passed since
    main = merge_sha(12)
    put_receipt(gate, main, "red", 12)
    receipt = gate.receipt(main) | {"failing": [MAC]} | ({"failed_runs": recorded} if recorded else {})
    (gate.state / "receipts" / f"{main}.json").write_text(json.dumps(receipt))
    gate.set(f"GET commits/{main}/check-runs", current)
    with open(gate.state / "receipts" / f"{main}.lock", "a") as lock:
        if case == "concurrent owner":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        got, output = gate.run("verify", main)
    assert got == code, output
    state = "green" if code == 0 else "red"
    assert gate.receipt(main)["state"] == state and gate.receipt(main)["failing"] == failing, gate.receipt(main)
    polls = gate.call_keys().count(f"GET commits/{main}/check-runs")
    if case == "concurrent owner":
        assert "duplicate" in output and polls == 0, output
    elif case == "same attempt":
        assert "already red" in output and polls == 1, output
    else:
        assert f"main {main[:12]} (#12) {state}" in output, output
        assert gate.receipt(main)["failed_runs"] == ({"ruff": 2} if failing else {})


def test_github_errors_while_verifying_keep_the_receipt_pending(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(12)
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set(f"GET commits/{main}/check-runs",
             {"status": 502, "body": {"message": "Bad Gateway"}},
             {"status": 403, "body": {"message": "Resource not accessible by integration"}},
             {"status": 403, "headers": {"x-ratelimit-remaining": "0"}, "body": {"message": "API rate limit exceeded"}},
             GREEN)
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 5 and "merged, main not verified yet" in output, output
    code, output = gate.run("verify")
    assert code == 5 and "HTTP 403" in output, output
    assert gate.receipt(main)["state"] == "verifying"
    code, output = gate.run("verify", rate_limit_seconds=500)  # 0.5 s of real time on the fake clock
    assert code == 0 and "github rate limit" in output, output
    polls = [c["t"] for c in gate.calls() if c["key"] == f"GET commits/{main}/check-runs"]
    # test-contract: latency the rate-limit interval itself is the contract
    assert polls[3] - polls[2] >= 0.5
    assert len(gate.merges()) == 1


def put_receipt(gate: Harness, key: str, state: str, pr: int, age: float = 0) -> None:
    (gate.state / "receipts").mkdir(parents=True, exist_ok=True)
    receipt = {"state": state, "pr": pr, "head": "e" * 40, "lane": "a", "updated_at": time.time() - age}
    (gate.state / "receipts" / f"{key}.json").write_text(json.dumps(receipt))


def test_status_recovers_an_orphan_and_records_red_main(gate: Harness) -> None:
    main = merge_sha(12)
    key = f"GET commits/{main}/check-runs"
    put_receipt(gate, main, "verifying", 12)
    go = gate.tmp / "go-main"
    gate.set(key, {**runs_reply(
        (REQUIRED[0], "completed", "success"), ("ruff", "completed", "failure"),
        (MAC, "completed", "success"), (PY312, "completed", "success")), "wait_for_file": str(go)})
    try:
        first, second = (gate.start("status") for _ in range(2))
        for status in (first, second):
            assert status.finish() == 0, status.output
        assert (first.output + second.output).count("recovery started") == 1, first.output + second.output
        assert gate.lock_free("merge.lock") and gate.lock_free("state.lock")
        code, output = gate.run("verify", main)
        assert code == 2 and "owned by pid" in output, output
    finally:
        go.touch()
    gate.until("status", done=lambda out: main not in out)
    receipt = gate.receipt(main)
    assert receipt["state"] == "red" and receipt["failing"] == ["ruff"]
    assert gate.call_keys().count(key) == 1


def test_status_recovery_logs_github_failure_and_does_not_retry_immediately(gate: Harness) -> None:
    main = merge_sha(12)
    key = f"GET commits/{main}/check-runs"
    put_receipt(gate, main, "verifying", 12)
    gate.set(key, {"status": 502, "body": {"message": "Bad Gateway"}}, GREEN)
    code, output = gate.run("status")
    assert code == 0 and "recovery started" in output, output
    gate.until("status", done=lambda out: "no verifier" in out)
    log = gate.state / "verify-recovery.log"
    assert "HTTP 502" in log.read_text()
    assert gate.receipt(main)["state"] == "verifying"
    assert gate.call_keys().count(key) == 1
    os.utime(log, (0, 0))
    code, output = gate.run("status")
    assert code == 0 and "recovery started" in output, output
    gate.until("status", done=lambda out: main not in out)
    assert gate.receipt(main)["state"] == "green"
    assert gate.call_keys().count(key) == 2


def test_plain_verify_skips_a_merge_another_verifier_owns_and_verifies_the_rest(gate: Harness) -> None:
    put_receipt(gate, f"12-{'e' * 40}", "merging", 12)
    put_receipt(gate, merge_sha(13), "verifying", 13)
    gate.set("GET pulls/12", merged_reply(12, "e" * 40))
    lock = gate.state / "receipts" / f"{merge_sha(12)}.lock"
    with open(lock, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.write(str(os.getpid()))
        handle.flush()
        code, output = gate.run("verify")
    assert code == 0, output
    assert f"verification of {merge_sha(12)[:12]} owned by pid {os.getpid()}" in output, output
    assert f"main {merge_sha(13)[:12]} (#13) green" in output, output
    assert gate.receipt(f"12-{'e' * 40}")["state"] == "merging"  # its owner settles it


def test_red_wins_over_a_stop_while_another_receipt_is_pending(gate: Harness) -> None:
    red, pending = merge_sha(12), merge_sha(13)
    put_receipt(gate, pending, "verifying", 13)
    gate.set(f"GET commits/{pending}/check-runs", PENDING)
    run = gate.start("verify")
    run.wait_for(f"main {pending[:12]}: ")
    run.proc.send_signal(signal.SIGTERM)
    assert run.finish() == 128 + signal.SIGTERM
    assert "main not verified yet: re-run verify" in run.output and "no merge started" not in run.output, run.output
    put_receipt(gate, red, "verifying", 12)
    gate.set(f"GET commits/{red}/check-runs", runs_reply(("ruff", "completed", "failure")))
    code, output = gate.run("verify", "--deadline-min", WAITS)
    assert code == 6, output
    # the stop is the deadline
    assert "; main red, 1 receipt(s) not verified yet" in output and "queue place" not in output, output
    assert gate.receipt(red)["state"] == "red" and gate.receipt(pending)["state"] == "verifying"


def test_status_drops_green_and_red_receipts_older_than_14_days(gate: Harness) -> None:
    old, fresh, stuck = merge_sha(12), merge_sha(13), merge_sha(14)
    put_receipt(gate, old, "red", 12, age=15 * 86400)
    (gate.state / "receipts" / f"{old}.lock").write_text("1")
    put_receipt(gate, fresh, "green", 13, age=13 * 86400)
    put_receipt(gate, stuck, "verifying", 14, age=15 * 86400)
    legacy = gate.state / "receipts" / f"{fresh}.json"
    original = legacy.read_bytes()
    # This test is about pruning, not recovery of an unowned pending receipt.
    with (gate.state / "receipts" / f"{stuck}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, output = gate.run("status")
    assert code == 0, output
    assert legacy.read_bytes() == original
    assert gate.receipt(old) is None and not (gate.state / "receipts" / f"{old}.lock").exists()
    assert gate.receipt(fresh)["state"] == "green" and gate.receipt(stuck)["state"] == "verifying"


def land(gate: Harness, pr: int) -> str:
    """Merge a one-file PR into main the way GitHub does."""
    repo = gate.repo
    side = repo.pull(pr, {f"pr{pr}.txt": "x"})
    git(repo.work, "checkout", "-q", "main")
    git(repo.work, "merge", "-q", "--no-ff", "-m", f"Merge pull request #{pr} from o/b{pr}", side)
    git(repo.work, "push", "-q", "origin", "main")
    repo.main = git(repo.work, "rev-parse", "HEAD")
    return repo.main


def ci(mac: str | None) -> dict:
    """One main commit's checks: required and py3.12 green, macOS as given (None: no macOS run).
    "not acquired": red in run 777, whose only unfinished shard no runner took."""
    reply = runs_reply(*[(name, "completed", "success") for name in [*REQUIRED, PY312]],
                       *([(MAC, "completed", "failure" if mac == "not acquired" else mac)] if mac else []))
    if mac == "not acquired":
        reply["body"]["check_runs"][-1]["details_url"] = "https://github.com/o/r/actions/runs/777/job/977"
    return reply


FAILED_LOG = "FAILED tests/test_x.py::test_a - AssertionError\nFAILED tests/test_x.py::test_b - KeyError\n"
RANGE = "#24, #23, #22"  # c2..c4 below: macOS on c1 (#21) is the last own result before red c4


def load_gate_module():
    spec = importlib.util.spec_from_file_location("merge_gate_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shard(conclusion: str, no_runner: bool = False, fallback: bool = False) -> dict:
    return {"conclusion": conclusion, "not_acquired": no_runner, "fallback": fallback}


OK, FAIL, NOT_TAKEN, CANCEL = shard("success"), shard("failure"), shard("cancelled", True), shard("cancelled")
FELL_BACK = shard("cancelled", fallback=True)  # ci-macos-fallback cancelled it: it waited for the self-hosted runner
CANCELLED = {"status": "completed", "run_attempt": 1, "conclusion": "cancelled"}
FRESH = {"status": "completed", "run_attempt": 1, "conclusion": "failure"}
USED = {"status": "completed", "run_attempt": 2, "conclusion": "failure"}  # a rerun
REPLACED = {"status": "completed", "run_attempt": 2, "conclusion": "cancelled"}  # a later push replaced the rerun


@pytest.mark.parametrize("case, run, shards, at_tip, reran, expected", [
    ("0 run unreadable", None, [OK, NOT_TAKEN], True, None, "red"),
    ("1 run or its rerun in progress", {"status": "in_progress", "run_attempt": 2}, [OK, NOT_TAKEN], True, 1,
     "wait"),
    ("2 jobs unreadable", FRESH, None, True, None, "red"),
    ("2 failed shard, other not acquired, at the tip", FRESH, [FAIL, NOT_TAKEN], True, None, "red"),
    ("2 failed shard, other not acquired, below the tip", FRESH, [FAIL, NOT_TAKEN], False, None, "red"),
    ("2 failed shard in a replaced rerun", REPLACED, [FAIL, NOT_TAKEN], False, 1, "red"),
    ("2 timed-out shard is a hang, not a cancel", FRESH, [OK, shard("timed_out")], True, None, "red"),
    ("3 every shard green, before the rerun's check is listed", USED | {"conclusion": "success"}, [OK, OK], True,
     1, "green"),
    ("4 fallback cancelled at the tip: the fallback reruns it", CANCELLED, [FELL_BACK, CANCEL], True, None, "wait"),
    ("4 fallback cancelled below the tip", CANCELLED, [FELL_BACK, CANCEL], False, None, "no result"),
    ("4 fallback cancelled beside a failed shard is red", CANCELLED, [FELL_BACK, FAIL], True, None, "red"),
    ("4 plain cancel in attempt 1 is not a fallback", CANCELLED, [OK, CANCEL], True, None, "red no tests"),
    ("5a not acquired at the tip", FRESH, [OK, NOT_TAKEN], True, None, "rerun"),
    ("5a rerun marked, its attempt not listed yet", FRESH, [OK, NOT_TAKEN], True, 1, "wait"),
    ("5a not acquired again on a rerun the gate did not make", USED, [OK, NOT_TAKEN], True, None, "rerun"),
    ("5a not acquired again after the gate's one rerun", USED, [OK, NOT_TAKEN], True, 1, "no result"),
    ("5b not acquired below the tip", FRESH, [OK, NOT_TAKEN], False, None, "no result"),
    ("5c replaced rerun", REPLACED, [OK, NOT_TAKEN], False, 1, "no result"),
    ("5c replaced rerun lists no jobs", REPLACED, [], True, 1, "no result"),
    ("5d another cancel", FRESH, [OK, CANCEL], True, None, "red no tests"),
    ("5d another cancel beside a shard no runner took", FRESH, [NOT_TAKEN, CANCEL], True, None, "red no tests"),
])
def test_macos_decision_applies_its_rules_in_order(
    case: str, run: dict | None, shards: list | None, at_tip: bool, reran: int | None, expected: str
) -> None:
    assert load_gate_module().macos_decision(run, shards, at_tip, reran) == expected


class VerdictGate:
    """The two reads macos_verdict makes: api replies by path, and git for the tip fact (sha is the main tip)."""

    def __init__(self, replies: dict[str, object]) -> None:
        self.replies = replies

    def api(self, path: str) -> tuple[int, object]:
        return (200, self.replies[path]) if path in self.replies else (404, None)

    def git(self, *args: str) -> tuple[int, str]:
        return 0, ""


def test_macos_verdict_waits_on_a_cancelled_check_whose_run_reruns() -> None:
    # ci-macos-fallback cancelled attempt 1 and reran it: GitHub lists the cancelled aggregate until attempt 2 ends
    check = {"status": "completed", "conclusion": "cancelled",
             "details_url": "https://github.com/o/r/actions/runs/555/job/1"}
    gate = VerdictGate({"actions/runs/555": {"status": "in_progress", "run_attempt": 2},
                        "actions/runs/555/jobs?per_page=100": {"jobs": [
                            {"id": 1, "name": "pytest (macos-latest, shard 1/2)", "status": "queued"}]}})
    verdict, attempt = load_gate_module().macos_verdict(gate, "c" * 40, check)
    assert verdict == "wait", verdict
    assert attempt == 2


def main_macos(gate: Harness, macs: list, run777: dict, shard1: str = "success") -> list[str]:
    """Main c1..c5 = #21..#25 with each commit's own macOS as macs. Run 777 ("not acquired") has shard 2 cancelled
    by no runner and shard 1 as given; every other red run has shard 2 failed with FAILED tests/test_x.py."""
    commits = [land(gate, 21 + index) for index in range(5)]
    for sha, mac in zip(commits, macs):
        gate.set(f"GET commits/{sha}/check-runs", ci(mac))
    gate.set("GET actions/runs/*/jobs", {"body": {"jobs": [
        {"id": 901, "name": "pytest (macos-latest, shard 1/2)", "conclusion": "success"},
        {"id": 902, "name": "pytest (macos-latest, shard 2/2)", "conclusion": "failure"},
    ]}})
    gate.set("LOG actions/jobs/902/logs", {"text": FAILED_LOG})
    gate.set("GET actions/runs/777/jobs", {"body": {"jobs": [
        {"id": 971, "name": "pytest (macos-latest, shard 1/2)", "conclusion": shard1},
        {"id": 972, "name": "pytest (macos-latest, shard 2/2)", "conclusion": "cancelled"},
    ]}})
    gate.set("LOG actions/jobs/971/logs", {"text": FAILED_LOG})
    gate.set("GET check-runs/*/annotations", {"body": [{"message": NO_RUNNER}]})
    gate.set("GET actions/runs/*", {"body": USED})
    gate.set("GET actions/runs/777", {"body": run777})
    gate.set("rerun *", {})
    return commits


@pytest.mark.parametrize("case, macs, target, run777, shard1, marked, code, expect", [
    # verify the receipt of commit index target; macs lists each commit's own macOS
    ("own green", ["success", "success", None, None, None], 1, USED, "success", False, 0, {}),
    ("own missing, later green covers", ["success", None, None, "success", None], 1, USED, "success", False, 0,
     {"macos_covered_by": 3}),
    ("later cancelled or replaced is never green", ["success", None, "cancelled", None, None], 1, USED, "success",
     False, 5, {}),
    ("later red names every PR in range", ["success", None, None, "failure", None], 1, USED, "success", False, 6,
     {"macos_covered_by": 3, "macos_red": 3, "suspects": [24, 23, 22]}),
    # a later push replaces a rerun of a non-tip commit in the macOS group: it gets none, a later green covers it
    ("not acquired below the tip is never rerun", ["success", None, None, "not acquired", "success"], 3, FRESH,
     "success", False, 0, {"macos_covered_by": 4}),
    ("covered skips a not-acquired red below the tip", ["success", None, None, "not acquired", "success"], 1, FRESH,
     "success", False, 0, {"macos_covered_by": 4}),
    # a rerun replaced by a later push ends cancelled and leaves the old red check: no result, not rerun forever
    ("replaced rerun is covered by a later green", ["success", None, None, "not acquired", "success"], 3, REPLACED,
     "success", True, 0, {"macos_covered_by": 4}),
    ("covered by a replaced rerun is never red", ["success", None, None, "not acquired", "success"], 1, REPLACED,
     "success", False, 0, {"macos_covered_by": 4}),
    # a shard that failed a test is red even when the other found no runner: never no result, never rerun
    ("failed shard below the tip is red", ["success", None, None, "not acquired", None], 3, FRESH, "failure", False,
     6, {"macos_red": 3, "suspects": [24, 23, 22]}),
    ("covered by a failed shard below the tip is red", ["success", None, None, "not acquired", None], 1, FRESH,
     "failure", False, 6, {"macos_covered_by": 3, "macos_red": 3, "suspects": [24, 23, 22]}),
    ("failed shard in a replaced rerun is red", ["success", None, None, "not acquired", None], 3, REPLACED,
     "failure", True, 6, {"macos_red": 3, "suspects": [24, 23, 22]}),
    ("covered by a failed shard in a replaced rerun is red", ["success", None, None, "not acquired", None], 1,
     REPLACED, "failure", False, 6, {"macos_covered_by": 3, "macos_red": 3, "suspects": [24, 23, 22]}),
    # a rerun below the tip that found no runner again ran no test: no result, a later commit's run covers it
    ("not acquired again below the tip waits for a later run", ["success", None, None, "not acquired", None], 3,
     USED, "success", True, 5, {}),
    ("covered skips a later red with no tests", ["success", None, None, "not acquired", "success"], 1, USED,
     "success", False, 0, {"macos_covered_by": 4}),
    ("covered by only a red with no tests waits", ["success", None, None, "not acquired", None], 1, USED,
     "success", False, 5, {}),
    ("not acquired at the tip is rerun", ["success", None, None, None, "not acquired"], 4, FRESH, "success",
     False, 5, {"macos_reruns": [(777, 1, [972])]}),
    ("not acquired again at the tip is rerun again", ["success", None, None, None, "not acquired"], 4, USED,
     "success", False, 5, {"macos_reruns": [(777, 2, [972])]}),
    ("a marked rerun of this attempt waits", ["success", None, None, None, "not acquired"], 4, USED, "success",
     True, 5, {"macos_reruns": [(777, 2, [972])]}),
    # one rerun per run: a rerun that again found no runner is no result (a later commit's run covers it), never
    # another rerun into a backlogged hosted queue
    ("not acquired again at the tip after a rerun is not rerun again", ["success", None, None, None, "not acquired"],
     4, USED, "success", 1, 5, {"macos_reruns": [(777, 1, [972])]}),
])
def test_main_macos_verify_settles_from_the_commit_that_ran_it(
    gate: Harness, case: str, macs: list, target: int, run777: dict, shard1: str, marked: bool | int, code: int,
    expect: dict,
) -> None:
    commits = main_macos(gate, macs, run777, shard1)
    sha = commits[target]
    put_receipt(gate, sha, "verifying", 21 + target)
    if marked:  # its verifier reran this attempt (True) or the given earlier attempt: the receipt lists it
        path = gate.state / "receipts" / f"{sha}.json"
        done = {"run": 777, "attempt": run777["run_attempt"] if marked is True else marked, "jobs": [972], "at": 0}
        path.write_text(json.dumps({**json.loads(path.read_text()), "macos_reruns": [done]}))
    got, output = gate.run("verify", sha, "--deadline-min", WAITS if code == 5 else SETTLES)
    receipt = gate.receipt(sha)
    assert got == code, output
    assert receipt["state"] == {0: "green", 5: "verifying", 6: "red"}[code], receipt
    for key, value in expect.items():
        if key == "macos_reruns":
            assert [(r["run"], r["attempt"], r["jobs"]) for r in receipt[key]] == value, receipt
            continue
        assert receipt[key] == (commits[value] if key in ("macos_covered_by", "macos_red") else value), (key, receipt)
    assert ("macos_covered_by" in receipt) == ("macos_covered_by" in expect), receipt
    reruns = [call["argv"] for call in gate.calls() if call["key"].startswith("rerun")]
    assert reruns == ([["run", "rerun", "777", "--failed"]] if "macos_reruns" in expect and not marked else []), reruns
    if "suspects" in expect:
        assert f"macOS red range: {RANGE}" in output, output


@pytest.mark.parametrize("source", ["git", "receipt"])
def test_red_main_macos_names_the_members_of_a_gate_train_in_its_range(gate: Harness, source: str) -> None:
    main_macos(gate, ["success", None, None, None, None], USED)
    repo = gate.repo
    heads = {pr: repo.pull(pr, {f"pr{pr}.txt": "x"}) for pr in range(31, 37)}  # a full train: MAX_TRAIN members
    git(repo.work, "checkout", "-q", "--detach", repo.main)  # train/gate-1: a --no-ff merge of each member
    for pr, head in heads.items():
        git(repo.work, "merge", "-q", "--no-ff", "-m", f"Merge pull request #{pr} ({head[:12]}) into train/gate-1", head)
    train = git(repo.work, "rev-parse", "HEAD")
    side = repo.advance_main({"moved.txt": "x"})  # main moved: the gate updated the train branch once
    git(repo.work, "checkout", "-q", "--detach", train)
    git(repo.work, "merge", "-q", "--no-ff", "-m", "Merge branch 'main' into train/gate-1", side)
    train = git(repo.work, "rev-parse", "HEAD")
    gate.set(f"GET commits/{side}/check-runs", ci(None))
    git(repo.work, "checkout", "-q", "main")
    git(repo.work, "merge", "-q", "--no-ff", "-m", "Merge pull request #900 from o/train/gate-1", train)
    git(repo.work, "push", "-q", "origin", "main")
    train_merge = repo.main = git(repo.work, "rev-parse", "HEAD")
    red = land(gate, 26)
    gate.set(f"GET commits/{train_merge}/check-runs", ci(None))
    gate.set(f"GET commits/{red}/check-runs", ci("failure"))
    # git lists the members in merge order, the captain first; the receipt's list, which git cannot give, wins
    members = [31, 32, 33, 34, 35, 36] if source == "git" else [40, 32]
    if source == "receipt":  # the gate's train receipt lists the members in queue order; git is the fallback
        put_receipt(gate, train_merge, "green", 900)
        path = gate.state / "receipts" / f"{train_merge}.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "members": [{"pr": pr} for pr in members]}))
    put_receipt(gate, red, "verifying", 26)
    code, output = gate.run("verify", red, "--deadline-min", SETTLES)
    assert code == 6, output
    assert gate.receipt(red)["suspects"] == [26, 900, *members, 25, 24, 23, 22], gate.receipt(red)


# job 154668314481 (run 50156675325 attempt 1, main 3f4098bc0) and its annotations as GitHub returned them
# (gh api, 2026-12-17): no hosted runner took it, so it ran no step
REAL_NOT_ACQUIRED_JOB = {
    "id": 154668314481, "run_id": 50156675325, "run_attempt": 1, "name": "pytest (macos-latest, shard 1/2)",
    "status": "completed", "conclusion": "cancelled", "created_at": "2026-12-17T21:01:24Z",
    "started_at": "2026-12-17T21:01:24Z", "completed_at": "2026-12-17T21:19:49Z", "runner_name": "",
    "runner_id": 0, "labels": ["macos-latest"], "steps": [],
}
REAL_NOT_ACQUIRED_NOTES = [
    {"path": ".github", "start_line": 1, "end_line": 1, "annotation_level": "failure", "title": "",
     "message": "The job was not acquired by Runner of type hosted even after multiple attempts", "raw_details": ""},
    {"path": ".github", "start_line": 1, "end_line": 1, "annotation_level": "notice", "title": "",
     "message": "Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times.",
     "raw_details": ""},
]
NEAR_MISS = [{**REAL_NOT_ACQUIRED_NOTES[0], "message": "The job was not acquired by Runner of type hosted"}]
CONCURRENCY = [{**REAL_NOT_ACQUIRED_NOTES[0], "message": "Canceling since a higher priority waiting request for "
                                                          "ci-macos-main-refs/heads/main exists"}]
AGAIN, LATE = (REAL_NOT_ACQUIRED_NOTES, "success", WAITS), "0.3"  # LATE: below one 20 s poll, no time for a rerun


@pytest.mark.parametrize("case, attempts, reruns, codes, stopped", [
    # each attempt of run 777 on the main tip: shard 1's annotations, shard 2's conclusion, verify --deadline-min;
    # the verify exit code per attempt (5 waits, 6 red) and the attempt whose rerun the deadline stopped
    ("one rerun: not acquired again is no result", [AGAIN, AGAIN, AGAIN], [1], [5, 5, 5], None),
    ("deadline reached", [(REAL_NOT_ACQUIRED_NOTES, "success", LATE)], [], [5], 1),
    ("a rerun after a deadline stop clears the stop", [(REAL_NOT_ACQUIRED_NOTES, "success", LATE), AGAIN, AGAIN],
     [2], [5, 5, 5], None),
    ("a test failure beside a shard no runner took", [AGAIN, (REAL_NOT_ACQUIRED_NOTES, "failure", SETTLES)], [1],
     [5, 6], None),
    ("a concurrency cancel", [AGAIN, (CONCURRENCY, "success", SETTLES)], [1], [5, 6], None),
    ("a near-miss annotation", [(NEAR_MISS, "success", SETTLES)], [], [6], None),
])
def test_main_tip_reruns_a_shard_no_runner_took_once_per_run(
    gate: Harness, case: str, attempts: list, reruns: list[int], codes: list[int], stopped: int | None
) -> None:
    commits = main_macos(gate, ["success", None, None, None, "not acquired"], FRESH)
    tip = commits[4]
    put_receipt(gate, tip, "verifying", 25)
    for attempt, (notes, sibling, deadline) in enumerate(attempts, 1):
        job = {**REAL_NOT_ACQUIRED_JOB, "id": 1000 + attempt, "run_id": 777, "run_attempt": attempt}
        ran = {"id": 2000 + attempt, "name": "pytest (macos-latest, shard 2/2)", "conclusion": sibling,
               "runner_name": "GitHub Actions 1", "steps": [{"name": "Set up job", "conclusion": sibling}]}
        gate.set("GET actions/runs/777", {"body": {"status": "completed", "run_attempt": attempt,
                                                   "conclusion": "failure"}})
        gate.set("GET actions/runs/777/jobs", {"body": {"jobs": [job, ran]}})
        gate.set(f"GET check-runs/{job['id']}/annotations", {"body": notes})
        before = len([call for call in gate.calls() if call["key"].startswith("rerun")])
        got, output = gate.run("verify", tip, "--deadline-min", deadline)
        made = [call["argv"] for call in gate.calls() if call["key"].startswith("rerun")][before:]
        # a rerun, or a rerun's not-acquired again (no result), waits; a red that ran tests, or a cancel GitHub did
        # not mark not-acquired, is red
        assert got == codes[attempt - 1], (attempt, output)
        assert made == ([["run", "rerun", "777", "--failed"]] if attempt in reruns else []), (attempt, made)
    receipt = gate.receipt(tip)
    listed = [(entry["run"], entry["attempt"], entry["jobs"]) for entry in receipt.get("macos_reruns", [])]
    assert listed == [(777, attempt, [1000 + attempt]) for attempt in reruns], receipt
    assert all(isinstance(entry["at"], float) for entry in receipt.get("macos_reruns", [])), receipt
    stop = f"deadline reached: no rerun of run 777 attempt {stopped}" if stopped else None
    assert receipt.get("macos_rerun_stopped") == stop, receipt


def test_covered_commit_waits_for_the_covering_rerun(gate: Harness) -> None:
    # the covering tip's verifier reruns its not-acquired shard: GitHub lists the old red until the rerun ends
    commits = main_macos(gate, ["success", None, None, "not acquired", None], FRESH)
    go = gate.tmp / "rerun-done"
    gate.set(f"GET commits/{commits[3]}/check-runs", {**ci("not acquired"), "until": str(go)}, ci("success"))
    gate.set("GET actions/runs/777", {"body": {"status": "in_progress", "run_attempt": 2}, "until": str(go)},
             {"body": {"status": "completed", "run_attempt": 2}})
    put_receipt(gate, commits[1], "verifying", 22)
    got, output = gate.run("verify", commits[1], "--deadline-min", WAITS)
    assert got == 5 and gate.receipt(commits[1])["state"] == "verifying", output
    go.touch()
    got, output = gate.run("verify", commits[1], "--deadline-min", SETTLES)
    assert got == 0 and gate.receipt(commits[1])["macos_covered_by"] == commits[3], output
    assert not [call for call in gate.calls() if call["key"].startswith("rerun")]


def wf(status: str, conclusion: str | None, age: float = 0, jobs: int | None = 0) -> dict:
    return {"status": status, "conclusion": conclusion, "age": age, "jobs": jobs}


LONG = 21 * 60  # past the 20 min a workflow run gets to start its jobs


@pytest.mark.parametrize("case, runs, landed_age, expected", [
    ("1 a run with jobs decides, even red", [wf("completed", "failure", jobs=3)], LONG, "own"),
    ("1 a cancelled run with jobs decides", [wf("startup_failure", "startup_failure"),
                                             wf("completed", "cancelled", jobs=2)], LONG, "own"),
    ("1 unreadable jobs never cover", [wf("completed", "success", jobs=None)], LONG, "own"),
    ("1 a queued run with jobs decides", [wf("queued", None, LONG, jobs=1)], LONG, "own"),
    ("2 no run yet", [], 60, "wait"),
    ("2 no run 20 min after landing", [], LONG, "none"),
    ("3 every run startup_failure", [wf("completed", "startup_failure")] * 2, 60, "none"),
    ("3 completed with no jobs", [wf("completed", "cancelled")], 60, "none"),
    ("3 queued with no jobs over 20 min", [wf("queued", None, LONG)], LONG, "none"),
    ("3 the ca4a475c3 mix", [wf("completed", "startup_failure"), wf("queued", None, 105 * 60)], LONG, "none"),
    ("4 queued with no jobs under 20 min", [wf("queued", None, 60)], LONG, "wait"),
    ("4 one run may still start", [wf("completed", "startup_failure"), wf("queued", None, 60)], LONG, "wait"),
])
def test_own_result_applies_its_rules_in_order(case: str, runs: list, landed_age: float, expected: str) -> None:
    assert load_gate_module().own_result(runs, landed_age) == expected


def listed(workflow: str, run: int, status: str, conclusion: str | None, age: float = 0, event: str = "push",
           created_age: float | None = None) -> Callable[[], dict]:
    """A workflow run whose current attempt started age seconds ago (the run was created created_age ago).

    Lazy: parametrize builds it at collection, and a slow shard can run the test 20 min later.
    """
    def stamp(seconds: float) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds))

    return lambda: {"id": run, "name": workflow, "status": status, "conclusion": conclusion, "event": event,
                    "created_at": stamp(age if created_age is None else created_age), "run_started_at": stamp(age)}


STARTUP = [listed("CI", 601, "completed", "startup_failure"), listed("CI py3.12", 602, "completed", "startup_failure")]
MAC_ONLY = runs_reply((MAC, "completed", "success"))


@pytest.mark.parametrize("case, own_checks, own_runs, later, code, covered_by", [
    # verify c1 (#21); later lists the check runs of c2 and c3
    ("startup_failure runs, later green covers", MAC_ONLY, STARTUP, [GREEN, GREEN], 0, 1),
    ("zero-job queued over 20 min is covered", MAC_ONLY,
     [listed("CI", 601, "queued", None, LONG), STARTUP[1]], [GREEN, GREEN], 0, 1),
    ("zero-job queued under 20 min waits", MAC_ONLY,
     [listed("CI", 601, "queued", None, 60), STARTUP[1]], [GREEN, GREEN], 5, None),
    ("later red never covers, a further green does", MAC_ONLY, STARTUP,
     [runs_reply(*[(name, "completed", "failure") for name in [*REQUIRED, PY312]]), GREEN], 0, 2),
    ("no later green yet waits", MAC_ONLY, STARTUP, [MAC_ONLY, MAC_ONLY], 5, None),
    ("own red run with jobs stays red", runs_reply(("ruff", "completed", "failure"), (MAC, "completed", "success"),
                                                   (PY312, "completed", "success")),
     [listed("CI", 601, "completed", "failure")], [GREEN, GREEN], 6, None),
    # a check present on c1 is its own result: a later green never replaces it, and a dispatched run is own
    ("own red from a dispatched run is never covered", runs_reply(
        ("ruff", "completed", "failure"), (MAC, "completed", "success"), (PY312, "completed", "success")),
     [*STARTUP, listed("CI", 601, "completed", "failure", event="workflow_dispatch")], [GREEN, GREEN], 6, None),
    ("queued run with no run_started_at yet ages from created_at and waits", MAC_ONLY,
     [lambda: {**listed("CI", 601, "queued", None, 60)(), "run_started_at": None}, STARTUP[1]], [GREEN, GREEN], 5,
     None),
    ("re-queued attempt with no jobs under 20 min since its start waits", MAC_ONLY,
     [listed("CI", 601, "queued", None, 60, created_age=105 * 60), STARTUP[1]], [GREEN, GREEN], 5, None),
    # the later green fills only the missing checks: ruff stays red
    ("own red with no own run left is never replaced by a later green", runs_reply(
        ("ruff", "completed", "failure"), (MAC, "completed", "success")),
     [*STARTUP, listed("CI", 603, "queued", None, LONG)], [GREEN, GREEN], 6, 1),
])
def test_main_checks_with_no_own_run_settle_from_a_later_green_commit(
    gate: Harness, case: str, own_checks: dict, own_runs: list, later: list, code: int, covered_by: int | None,
) -> None:
    commits = [land(gate, 21 + index) for index in range(3)]
    gate.set(f"GET commits/{commits[0]}/check-runs", own_checks)
    for sha, reply in zip(commits[1:], later):
        gate.set(f"GET commits/{sha}/check-runs", reply)
    gate.set(f"GET actions/runs?head_sha={commits[0]}*", {"body": {"workflow_runs": [run() for run in own_runs]}})
    gate.set("GET actions/runs/601/jobs", {"body": {"total_count": 2 if code == 6 else 0}})
    gate.set("GET actions/runs/602/jobs", {"body": {"total_count": 0}})
    gate.set("GET actions/runs/603/jobs", {"body": {"total_count": 0}})
    put_receipt(gate, commits[0], "verifying", 21)
    got, output = gate.run("verify", commits[0], "--deadline-min", WAITS if code == 5 else SETTLES)
    receipt = gate.receipt(commits[0])
    assert got == code, output
    assert receipt["state"] == {0: "green", 5: "verifying", 6: "red"}[code], receipt
    if covered_by is None:
        assert "checks_covered_by" not in receipt, receipt
    else:
        assert receipt["checks_covered_by"] == {"CI": commits[covered_by], "CI py3.12": commits[covered_by]}, receipt
        assert f"CI from {commits[covered_by][:12]}" in output, output


@pytest.mark.parametrize("case, macs, action, code, rng", [
    # run PR #30 while main macOS is red on c4 with FAILED tests/test_x.py
    ("hold refuses a PR touching the failing test", ["success", None, None, "failure", None], "test", 1, RANGE),
    ("hold admits an unrelated PR", ["success", None, None, "failure", None], "other", 0, RANGE),
    ("hold admits a fix green on labeled macOS", ["success", None, None, "failure", None], "test macos", 0, RANGE),
    ("hold never waits for a labeled fix's macOS", ["success", None, None, "failure", None], "test macos queued", 1,
     RANGE),
    ("hold clears after a later green", ["success", None, None, "failure", "success"], "test", 0, RANGE),
    ("unreadable log holds nothing", ["success", None, None, "failure", None], "test unreadable", 0, RANGE),
    # a red no runner took ran no test: the hold stays on the older real red, the range walks past it
    ("not-acquired red never hides an older red", ["not acquired", None, None, "failure", "not acquired"], "test", 1,
     "#24, #23, #22, #21"),
])
def test_red_main_macos_holds_prs_that_change_its_failing_tests(
    gate: Harness, case: str, macs: list, action: str, code: int, rng: str
) -> None:
    commits = main_macos(gate, macs, USED)
    if "unreadable" in action:
        gate.set("LOG actions/jobs/902/logs", {"exit": 1, "text": ""})
    red = commits[3][:12]
    (gate.repo.work / "tests").mkdir(exist_ok=True)
    head = gate.repo.pull(30, {"tests/test_x.py" if "test" in action else "other.txt": "fix"})
    gate.set("GET pulls/30", pr_reply(head, ("macos",) if "macos" in action else ()))
    # the PR head's macOS check exists only on the label route; queued: one read, no wait
    mac = [] if "macos" not in action else [(MAC, "queued", None)] if "queued" in action else MAC_GREEN
    gate.set(f"GET commits/{head}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in [*REQUIRED, "merge resolution"]], *mac))
    gate.set("POST issues/30/labels", {"body": [{"name": "macos-run"}]})
    got, output = gate.run("run", "30", "--lane", "a")
    assert got == code, output
    held = f"main macOS red on {red} (merged in range: {rng}) fails tests/test_x.py"
    if code:
        why = f"macOS is pending on head {head[:12]}" if "queued" in action else f"started macOS on head {head[:12]}"
        assert held in output and why in output and gate.merges() == [], output
        assert "took the merge lock" not in output, output  # refused before the queue
        assert gate.call_keys().count(f"GET commits/{head}/check-runs") == 1, gate.call_keys()  # never waits
    elif "macos" in action:
        assert f"{held}; admitted: macOS green on {head[:12]}" in output, output
    elif "unreadable" in action:
        assert f"warning: main macOS red on {red} (merged in range: {rng}): no failing test file" in output, output
    else:
        assert "main macOS red" not in output or case == "hold admits an unrelated PR", output
    if not code:
        assert len(gate.merges()) == 1, output


def test_red_main_hold_starts_pr_macos_once_per_head_and_never_waits(gate: Harness) -> None:
    """A held PR head with no macOS result gets one labeled macOS run (ZETA-639): the gate removes and re-adds the
    `macos-run` label once for that head, exits 1 at once, and a re-run on the same head asks again for nothing."""
    main_macos(gate, ["success", None, None, "failure", None], USED)
    (gate.repo.work / "tests").mkdir(exist_ok=True)
    head = gate.repo.pull(30, {"tests/test_x.py": "fix"})
    gate.set("GET pulls/30", pr_reply(head, ("macos",)))
    gate.set(f"GET commits/{head}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in [*REQUIRED, "merge resolution"]]))
    gate.set("DELETE issues/30/labels/macos-run", {"body": []})
    gate.set("POST issues/30/labels", {"body": [{"name": "macos-run"}]})
    requests = ["DELETE issues/30/labels/macos-run", "POST issues/30/labels"]
    for again in (False, True):
        got, output = gate.run("run", "30", "--lane", "a", "--head", head)
        assert got == 1 and gate.merges() == [] and "took the merge lock" not in output, output
        said = "macOS was already requested on head" if again else "started macOS on head"
        assert f"{said} {head[:12]}" in output and f"re-run after `{MAC}` is green on head" in output, output
        keys = gate.call_keys()
        assert [key for key in keys if key in requests] == requests, keys  # one request per head, never again
        assert keys.count(f"GET commits/{head}/check-runs") == (2 if again else 1), keys  # one read per run
    post = next(call for call in gate.calls() if call["key"] == "POST issues/30/labels")
    assert "labels[]=macos-run" in post["argv"], post


def test_red_main_hold_never_restarts_pr_macos_whose_shards_are_still_running(gate: Harness) -> None:
    """The aggregate macOS check appears only after the shards finish: a head whose shards run is pending, so the
    gate refuses without touching the label (a re-add would cancel the running run)."""
    main_macos(gate, ["success", None, None, "failure", None], USED)
    (gate.repo.work / "tests").mkdir(exist_ok=True)
    head = gate.repo.pull(30, {"tests/test_x.py": "fix"})
    gate.set("GET pulls/30", pr_reply(head, ("macos",)))
    gate.set(f"GET commits/{head}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in [*REQUIRED, "merge resolution"]],
        ("pytest (macos-latest, shard 1/2)", "in_progress", None), ("pytest (macos-latest, shard 2/2)", "queued", None)))
    got, output = gate.run("run", "30", "--lane", "a", "--head", head)
    assert got == 1 and gate.merges() == [] and f"macOS is pending on head {head[:12]}" in output, output
    assert not [key for key in gate.call_keys() if key.startswith(("DELETE issues/", "POST issues/"))], output


@pytest.mark.parametrize("push", ["success", None])
def test_a_red_dispatch_run_on_a_main_sha_holds_nothing(gate: Harness, push: str | None) -> None:
    """A manual dispatch of ci-macos-main.yml (a self-hosted proof run) on main's sha reports under main's macOS
    check names; only the push run is main macOS, so its red never holds a PR (ZETA-639)."""
    commits = main_macos(gate, ["success", None, None, push, None], USED)
    reply = ci(push)
    reply["body"]["check_runs"] += [
        {"id": 90 + index, "name": name, "status": "completed", "conclusion": "failure",
         "details_url": "https://github.com/o/r/actions/runs/888/job/988"}
        for index, name in enumerate([MAC, "pytest (macos-latest, shard 2/2)"])]
    gate.set(f"GET commits/{commits[3]}/check-runs", reply)
    gate.set("GET actions/runs/888", {"body": {**FRESH, "event": "workflow_dispatch"}})
    gate.set("GET actions/runs/888/jobs", {"body": {"jobs": [
        {"id": 988, "name": "pytest (macos-latest, shard 2/2)", "conclusion": "failure"}]}})
    gate.set("LOG actions/jobs/988/logs", {"text": FAILED_LOG})
    (gate.repo.work / "tests").mkdir(exist_ok=True)
    head = gate.repo.pull(30, {"tests/test_x.py": "fix"})
    gate.set("GET pulls/30", pr_reply(head))
    got, output = gate.run("run", "30", "--lane", "a")
    assert got == 0 and "main macOS red" not in output, output
    assert len(gate.merges()) == 1, output


def red_main(gate: Harness, red: str) -> str:
    """Main with tests/test_x.py importing zeta.foo, then #21..#25; red is "macos" (macOS red on c4, as in
    main_macos), "required" (pytest (ubuntu-latest, py3.14) red on c5 with FAILED tests/test_x.py), or "green".
    Return the red commit."""
    for folder in ("tests", "src/zeta"):
        (gate.repo.work / folder).mkdir(parents=True, exist_ok=True)
    gate.repo.advance_main({"tests/test_x.py": "from zeta.foo import bar\n", "src/zeta/foo.py": "bar = 1\n"})
    commits = main_macos(gate, ["success", None, None, "failure" if red == "macos" else None, None], USED)
    if red != "required":
        return commits[3]
    checks = runs_reply((REQUIRED[0], "completed", "failure"), (REQUIRED[1], "completed", "success"),
                        (MAC, "completed", "success"), (PY312, "completed", "success"))
    gate.set(f"GET commits/{commits[4]}/check-runs", checks)
    gate.set("GET actions/runs/501/jobs", {"body": {"jobs": [
        {"id": 911, "name": "pytest (ubuntu-latest, py3.14, shard 1/8)", "conclusion": "success"},
        {"id": 912, "name": "pytest (ubuntu-latest, py3.14, shard 2/8)", "conclusion": "failure"},
    ]}})
    gate.set("LOG actions/jobs/912/logs", {"text": FAILED_LOG})
    return commits[4]


def test_red_main_fix_goes_ahead_of_the_queue_behind_the_lock_holder_and_earlier_fixes(gate: Harness) -> None:
    red = red_main(gate, "macos")
    heads = {12: gate.repo.pull(12, {"b.txt": "b"}), 13: gate.repo.pull(13, {"c.txt": "c"}),
             30: gate.repo.pull(30, {"tests/test_x.py": "fixed\n"}), 31: gate.repo.pull(31, {"src/zeta/foo.py": "2\n"})}
    for pr, head in heads.items():
        gate.set(f"GET pulls/{pr}", pr_reply(head, ("macos",) if pr == 30 else ()))
    go = hold_pending(gate, 12, heads[12])
    runs = {12: gate.start("run", "12", "--lane", "a")}
    runs[12].wait_for("#12 took the merge lock")
    runs[13] = gate.start("run", "13", "--lane", "b")
    runs[13].wait_for("#13 is #1 in the queue; lock owner #12")
    for pr, place in ((30, 1), (31, 2)):  # two fixes keep FIFO between themselves
        runs[pr] = gate.start("run", str(pr), "--lane", "c", "--head", heads[pr], "--red-main-fix")
        runs[pr].wait_for(f"#{pr} is #{place} in the queue; lock owner #12")
    assert gate.queue_prs() == [30, 31, 13]
    go.touch()
    for pr in (12, 30, 31, 13):  # finish in merge order so one GUARD covers one turn, not three
        assert runs[pr].finish() == 0, (pr, runs[pr].output)
    assert [argv[2] for argv in gate.merges()] == ["12", "30", "31", "13"]
    for pr, matched in ((30, ["tests/test_x.py"]), (31, ["src/zeta/foo.py"])):
        receipt = gate.receipt(merge_sha(pr))
        assert receipt["priority"] == "red-main-fix" and receipt["red_main"] == red, receipt
        assert receipt["red_check"] == MAC and receipt["matched"] == matched and receipt["solo"] == "red-main-fix"
    assert "priority" not in gate.receipt(merge_sha(13))


@pytest.mark.parametrize("case, red, change, refusal", [
    ("main green", "green", "tests/test_x.py", "main is not red on macOS or a required check"),
    ("no failing test file or its import changed", "macos", "other.txt",
     "main red: pytest (macos-latest) on {red} fails tests/test_x.py; this PR changes none of those test files"),
    ("required check red, imported source changed", "required", "src/zeta/foo.py", None),
])
def test_red_main_fix_is_admitted_only_for_a_red_main_it_fixes(
    gate: Harness, case: str, red: str, change: str, refusal: str | None
) -> None:
    sha = red_main(gate, red)
    head = gate.repo.pull(30, {change: "fixed\n"})
    gate.set("GET pulls/30", pr_reply(head, ("macos",)))
    code, output = gate.run("run", "30", "--lane", "a", "--head", head, "--red-main-fix")
    if refusal:
        assert code == 7 and f"--red-main-fix refused: {refusal.format(red=sha[:12])}" in output, output
        assert "re-run without it to queue in normal order" in output and gate.merges() == [], output
        assert "took the merge lock" not in output, output  # refused before the queue
        return
    assert code == 0, output
    receipt = gate.receipt(merge_sha(30))
    assert receipt["priority"] == "red-main-fix" and receipt["red_main"] == sha, receipt
    assert receipt["red_check"] == REQUIRED[0] and receipt["matched"] == [change], receipt


def test_a_refused_red_main_fix_keeps_the_hold_of_its_pr_in_place(gate: Harness) -> None:
    red_main(gate, "green")
    heads = {12: gate.repo.pull(12, {"b.txt": "b"}), 30: gate.repo.pull(30, {"tests/test_x.py": "fixed\n"})}
    for pr, head in heads.items():
        gate.set(f"GET pulls/{pr}", pr_reply(head, ("macos",) if pr == 30 else ()))
    go = hold_pending(gate, 12, heads[12])
    holder = gate.start("run", "12", "--lane", "a")
    holder.wait_for("#12 took the merge lock")
    gate.until("take", "30", "c", done=lambda out: "you are #1 in the queue" in out)
    hold = gate.hold_pid(30)
    code, output = gate.run("run", "30", "--lane", "c", "--head", heads[30], "--red-main-fix")
    # its own exit code: the caller (merge-when-green.sh) maps it to 1 and must not release the hold
    assert code == 7 and "main is not red" in output, output
    os.kill(hold, 0)  # the hold lives on, in the same queue place
    assert gate.queue_prs() == [30] and gate.hold_pid(30) == hold
    go.touch()
    assert holder.finish() == 0, holder.output


@pytest.mark.parametrize("case", ["still valid", "re-run without the flag", "head moved", "main turned green"])
def test_red_main_fix_priority_lasts_only_while_its_admission_holds(gate: Harness, case: str) -> None:
    """#12 holds the lock, #13 waits, fix #30 queues ahead of #13; then the case changes its facts."""
    red_main(gate, "macos")
    heads = {12: gate.repo.pull(12, {"b.txt": "b"}), 13: gate.repo.pull(13, {"c.txt": "c"}),
             30: gate.repo.pull(30, {"tests/test_x.py": "fixed\n"})}
    go = hold_pending(gate, 12, heads[12])  # the case's change lands with go, before #30's turn
    for pr, head in heads.items():
        gate.set(f"GET pulls/{pr}", pr_reply(head, ("macos",) if pr == 30 else ()))
    train_prs(gate)  # a demoted #30 is a `run --head`: its normal turn is a gate train
    if case == "head moved":
        moved = gate.repo.pull(30, {"tests/test_x.py": "other\n"})
        gate.set("GET pulls/30", {**pr_reply(heads[30], ("macos",)), "until": str(go)}, pr_reply(moved, ("macos",)))
        gate.repo.publish(30, heads[30])
    if case == "main turned green":  # the newest main commit c5 gets its own green macOS
        gate.set(f"GET commits/{gate.repo.main}/check-runs", {**ci(None), "until": str(go)}, ci("success"))
    runs = {12: gate.start("run", "12", "--lane", "a")}
    runs[12].wait_for("#12 took the merge lock")
    runs[13] = gate.start("run", "13", "--lane", "b")  # no --head: a demoted #30 forms no gate train with it
    runs[13].wait_for("#13 is #1 in the queue; lock owner #12")
    fix = gate.start("run", "30", "--lane", "c", "--head", heads[30], "--red-main-fix")
    fix.wait_for("#30 is #1 in the queue; lock owner #12")
    if case == "re-run without the flag":
        fix.proc.kill()
        assert fix.finish() == -signal.SIGKILL
        fix = gate.start("run", "30", "--lane", "c", "--head", heads[30])
        fix.wait_for("#30 is #2 in the queue; lock owner #12")
    runs[30] = fix
    go.touch()
    order = (12, 30, 13) if case == "still valid" else (12, 13, 30)  # finish in merge order: one GUARD per turn
    codes = {pr: runs[pr].finish() for pr in order}
    assert codes == {12: 0, 13: 0, 30: 1 if case == "head moved" else 0}, {pr: r.output for pr, r in runs.items()}
    merged = [argv[2] for argv in gate.merges()]
    receipt = gate.receipt(merge_sha(30 if case == "still valid" else TRAIN)) or {}
    if case == "still valid":
        assert merged == ["12", "30", "13"] and receipt["priority"] == "red-main-fix", (merged, receipt)
        return
    assert merged == (["12", "13"] if case == "head moved" else ["12", "13", str(TRAIN)]), merged
    assert "lock owner #13" in fix.output, fix.output  # it waited behind #13 after losing the front
    if case == "head moved":  # refused at its normal turn; the demotion names the moved head
        assert f"#30 lost its red-main-fix priority (head moved to {moved[:12]}" in fix.output, fix.output
        return
    reason = {"re-run without the flag": "re-run without --red-main-fix",
              "main turned green": "main is not red on macOS or a required check"}[case]
    assert "priority" not in receipt and receipt["priority_dropped"] == reason, receipt


def test_gate_fetch_writes_no_fetch_head(gate: Harness) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"c.txt": "c"})
    new = gate.repo.merge_main_into(12, old)
    gate.set("GET pulls/12", pr_reply(old), pr_reply(old), pr_reply(old), pr_reply(new))
    gate.set("PUT pulls/12/update-branch", {"status": 202, "body": {"message": "Updating"}})
    git(gate.repo.work, "update-ref", "-d", "refs/remotes/origin/main")
    fetch_head = gate.repo.work / ".git" / "FETCH_HEAD"
    assert not fetch_head.exists()
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0, output
    assert not fetch_head.exists()
    assert git(gate.repo.work, "rev-parse", "origin/main") == gate.repo.main
    assert git(gate.repo.work, "rev-parse", "--verify", f"{new}^{{commit}}") == new


def test_a_readmission_of_the_same_pr_keeps_the_earlier_admission_outcome(gate: Harness) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    sha = merge_sha(TRAIN)
    train_scenario(gate, {12: head})
    # pending when it joins, red at its turn, green again for the re-run (a rerun on GitHub)
    gate.set(f"GET commits/{head}/check-runs", PENDING, runs_reply(("ruff", "completed", "failure")), GREEN)
    gate.set(f"GET commits/{sha}/check-runs", GREEN)
    code, output = gate.run("run", "12", "--head", head)
    assert code == 1 and "required check failed on its head" in output and "ruff" in output, output
    [first] = admissions(gate)
    old = admission_path(gate, first["admission_key"]).read_bytes()
    assert (first["state"], first["exit_code"], first["head"], first["merge_sha"]) == ("abandoned", 1, head, None)
    assert first["required_check_conclusions"]["ruff"] == "failure" and first["checks_sha"] == head
    code, output = gate.run("run", "12", "--head", head)  # same PR, same reviewed head: a new admission
    assert code == 0, output
    [member] = gate.receipt(sha)["members"]
    assert member["admission_key"] != first["admission_key"]
    assert admission_path(gate, first["admission_key"]).read_bytes() == old
    second = json.loads(admission_path(gate, member["admission_key"]).read_text())
    assert (second["state"], second["head"], second["merge_sha"]) == ("green", head, sha)
    assert second["required_check_conclusions"] == {name: "success" for name in [*REQUIRED, MAC, PY312]}
    assert gate.run("run", "12", "--head", head)[0] == 0  # a re-run reports the merge, admits nothing new
    assert len(admissions(gate)) == 2 and len(gate.merges()) == 1


@pytest.mark.parametrize("cover", ["merge", "later", "no head sha"])
def test_admission_macos_coverage_is_exact_only_on_the_merge_sha(gate: Harness, cover: str) -> None:
    sha = land(gate, 12)
    later = land(gate, 13)
    key = "a" * 32
    admission_path(gate, key).parent.mkdir(parents=True)
    admission_path(gate, key).write_text(json.dumps({"schema_version": 1, "admission_key": key, "pr": 12,
                                                     "kind": "run", "head": "e" * 40, "state": "active"}))
    put_receipt(gate, sha, "verifying", 12)
    target = gate.state / "receipts" / f"{sha}.json"
    target.write_text(json.dumps({**json.loads(target.read_text()), "merge_sha": sha, "admission_key": key}))
    own, covering = ci("success"), ci("success")
    own["body"]["check_runs"][-1]["head_sha"] = sha
    covering["body"]["check_runs"][-1]["head_sha"] = later
    if cover == "later":
        own = ci(None)  # no macOS run of its own: the later commit's run settles macOS
    elif cover == "no head sha":
        del own["body"]["check_runs"][-1]["head_sha"]
    gate.set(f"GET commits/{sha}/check-runs", own)
    gate.set(f"GET commits/{later}/check-runs", covering)
    code, output = gate.run("verify", sha)
    assert code == 0, output
    facts = json.loads(admission_path(gate, key).read_text())
    expected = {"merge": (sha, True, "exact"), "later": (later, False, "later"), "no head sha": (None, False, "unknown")}
    assert (facts["macos_covered_by"], facts["macos_exact_sha"], facts["macos_coverage"]) == expected[cover]
    assert (facts["state"], facts["merge_sha"]) == ("green", sha)
    assert ("macos_covered_by" in gate.receipt(sha)) is (cover == "later")  # the receipt field keeps its meaning


def test_a_settled_admission_outlives_its_pruned_receipt_for_14_days(gate: Harness) -> None:
    sha, keep = merge_sha(TRAIN), 14 * 86400
    members = [{"pr": pr, "head": str(pr % 10) * 40, "admission_key": key} for pr, key in ((12, "a" * 32), (13, "b" * 32))]
    admission_path(gate, "a" * 32).parent.mkdir(parents=True)
    for member in members:
        admission_path(gate, member["admission_key"]).write_text(json.dumps({
            "schema_version": 1, "kind": "run", "state": "active", "merge_sha": sha, **member}))
    # a red train receipt past retention whose result a stopped verifier never published to its admissions
    put_receipt(gate, sha, "red", TRAIN, age=keep + 60)
    target = gate.state / "receipts" / f"{sha}.json"
    target.write_text(json.dumps({**json.loads(target.read_text()), "schema_version": 1, "merge_sha": sha,
                                  "train": "train/gate-1", "check_conclusions": {"ruff": "failure", MAC: "pending"},
                                  "macos_run_sha": None, "members": members}))
    assert gate.run("status")[0] == 0
    assert not target.exists()
    for member in members:
        facts = json.loads(admission_path(gate, member["admission_key"]).read_text())
        assert {k: facts[k] for k in ("state", "merge_sha", "head", "train_pr", "required_check_conclusions",
                                      "macos_covered_by", "macos_exact_sha", "macos_coverage")} == {
            "state": "red", "merge_sha": sha, "head": member["head"], "train_pr": TRAIN,
            "required_check_conclusions": {"ruff": "failure", MAC: "pending"},
            "macos_covered_by": None, "macos_exact_sha": False, "macos_coverage": "unknown"}
    first, second = (admission_path(gate, m["admission_key"]) for m in members)
    kept = first.read_bytes()
    os.utime(first, (0, 0))  # mtime is not the retention clock
    second.write_text(json.dumps({**json.loads(second.read_text()), "terminal_at": time.time() - keep - 60}))
    assert gate.run("status")[0] == 0
    assert first.read_bytes() == kept
    assert not second.exists()


def test_an_admission_keeps_its_first_terminal_result_when_its_receipt_turns_green(gate: Harness) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(TRAIN)
    train_scenario(gate, {12: head})
    gate.set(f"GET commits/{main}/check-runs", RED_MAC)
    code, output = gate.run("run", "12", "--head", head)
    assert code == 6, output
    [member] = gate.receipt(main)["members"]
    key = member["admission_key"]
    red = admission_path(gate, key).read_bytes()
    assert json.loads(red)["state"] == "red"
    gate.set(f"GET commits/{main}/check-runs", GREEN)  # a newer macOS attempt passed
    code, output = gate.run("verify", main)
    assert code == 0, output
    assert gate.receipt(main)["state"] == "green"  # the receipt may flip
    assert admission_path(gate, key).read_bytes() == red  # the admission keeps its first terminal result


def test_a_pr_merged_by_hand_while_queued_settles_its_admission_with_that_merge(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    h13 = gate.repo.pull(13, {"c.txt": "c"})
    gate.set("GET pulls/12", pr_reply(h12))
    hand = gate.tmp / "merged-by-hand"
    by_hand = merged_reply(13, h13)
    by_hand["body"]["state"] = "closed"
    gate.set("GET pulls/13", {**pr_reply(h13), "until": str(hand)}, by_hand)
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b", "--head", h13)
    b.wait_for("#13 is #1 in the queue")
    hand.touch()
    go.touch()
    assert a.finish() == 0, a.output
    assert b.finish() == 0, b.output
    assert [argv[2] for argv in gate.merges()] == ["12"]
    [record] = [r for r in admissions(gate) if r["pr"] == 13]
    assert (record["state"], record["merge_sha"], record["head"]) == ("green", merge_sha(13), h13)


def test_prune_drops_leftover_outcome_files(gate: Harness) -> None:
    gate.state.mkdir()
    old, new = gate.state / "outcome-12.json", gate.state / "outcome-13.json"
    for path in (old, new):
        path.write_text(json.dumps({"pr": 12, "code": 0}))
    os.utime(old, (0, 0))
    assert gate.run("status")[0] == 0
    assert not old.exists() and new.exists()


# ZETA-643: queue places, in process on a tmp state dir with a fake clock. Every gate is this pid, so a live run is
# a test-held flock on its pr lock (flock locks are per open file, so the gate's own try_flock sees them held).


class GateClock:
    """time for the module under test: time() and monotonic() are one virtual clock that only sleep moves."""

    def __init__(self, now: float, on_sleep: Callable[[], None] = lambda: None) -> None:
        self.now, self.on_sleep = now, on_sleep

    def __getattr__(self, name: str):
        return getattr(time, name)

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.on_sleep()


class QueueGates:
    def __init__(self, tmp_path: Path) -> None:
        self.module = load_gate_module()
        self.clock = self.module.time = GateClock(1_000_000.0)
        self.state = tmp_path / "state"
        self.fds: list[int] = []

    def gate(self, *argv: str):
        gate = self.module.Gate(self.module.parse_args(["--state-dir", str(self.state), *argv]))
        gate.read_pr = lambda number=None: {"head": {"sha": argv[argv.index("--head") + 1]}, "state": "open"}
        gate.check_runs = lambda sha: {}  # no check failed on any head
        return gate

    def hold(self, name: str) -> None:
        """Hold a pr lock (a live run of that PR) or the merge lock (another PR holds it) until the test ends."""
        fd = self.module.try_flock(self.state / name)
        assert fd is not None, name
        self.fds.append(fd)

    def join(self, gate) -> None:
        with gate.state.locked():
            self.module.join_queue(gate, None, gate.args.head)

    def queue(self) -> list[int]:
        return [e["pr"] for e in json.loads((self.state / "queue.json").read_text())]

    def entries(self) -> list[dict]:
        return json.loads((self.state / "queue.json").read_text())

    def admissions(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted((self.state / "receipts/admissions").glob("*.json"))]

    def close(self) -> None:
        for fd in self.fds:
            os.close(fd)


@pytest.fixture
def gates(tmp_path: Path):
    gates = QueueGates(tmp_path)
    try:
        yield gates
    finally:
        gates.close()


def test_a_malformed_or_foreign_version_entry_does_not_erase_the_other_queue_entries(gates: QueueGates) -> None:
    gates.gate("run", "15", "--head", "f" * 40)  # creates the state dir
    now = gates.clock.now
    gates.hold("pr-12.lock")
    gates.hold("pr-13.lock")
    gates.hold("pr-15.lock")
    gates.hold("merge.lock")
    (gates.state / "queue.json").write_text(json.dumps([
        {"pr": 12, "lane": "a", "joined_at": now - 300, "seen_at": now - 5000},  # live, not seen for long
        {"pr": 13, "joined_at": now - 200},  # a foreign gate version's entry: no seen_at, no admission_key
        {"lane": "torn"},  # no pr: unusable
        {"pr": 14, "lane": "c", "joined_at": now - 100, "seen_at": now - 5000},  # its run is gone
    ]))
    gate = gates.gate("run", "15", "--head", "f" * 40)
    gates.join(gate)
    assert gates.queue() == [12, 13, 14, 15], "one malformed entry erased the queue"
    with gate.state.locked():
        waiting = gates.module.turn_once(gate)
    assert waiting == "#15 is #3 in the queue; lock owner #?"
    assert gates.queue() == [12, 13, 15], "a turn dropped a live run's entry, or kept a gone one"
    assert (gates.state / "queue.json").exists() and not list(gates.state.glob("queue.json.corrupt-*"))


def test_a_live_member_dropped_from_a_train_leaves_the_queue_only_by_its_own_run(gates: QueueGates) -> None:
    gates.gate("run", "12", "--head", "a" * 40)
    gates.hold("pr-13.lock")
    gates.hold("merge.lock")
    member = gates.gate("run", "13", "--head", "b" * 40)
    gates.join(member)
    captain = gates.gate("run", "12", "--head", "a" * 40)
    gates.join(captain)
    captain.git = lambda *args: (1, "") if args[0] == "merge-tree" else (0, "")
    entry = next(e for e in captain.state.queue() if e["pr"] == 13)
    gates.module.drop_conflict(captain, entry, [])
    assert gates.queue() == [13, 12], "the captain removed a live member's queue entry"
    with pytest.raises(gates.module.GateExit) as exit_:
        gates.module.wait_turn(member, "b" * 40)
    assert exit_.value.code == 4 and "conflicts with main" in str(exit_.value)
    assert gates.queue() == [12]
    [record] = [r for r in gates.admissions() if r["pr"] == 13]
    assert (record["state"], record["exit_code"]) == ("abandoned", 4)
    assert {k: record["queue_removed"][k] for k in ("pr", "command")} == {"pr": 13, "command": "run"}


def test_an_entry_of_a_gate_before_admissions_never_rides_a_train(gates: QueueGates) -> None:
    module = gates.module
    captain = gates.gate("run", "12", "--head", "a" * 40)
    gates.hold("pr-13.lock")
    gates.join(captain)
    queue = captain.state.queue()
    queue.append({"pr": 13, "lane": "b", "joined_at": gates.clock.now, "seen_at": gates.clock.now, "head": "b" * 40})
    captain.state.write_queue(queue)
    captain.entry = next(e for e in queue if e["pr"] == 12)
    module.required_checks = lambda gate: []
    module.macos_red_tests = lambda gate: None
    module.not_ready = lambda gate, entry, required, red: None
    assert module.ready_batch(captain) == [captain.entry], "a keyless entry rode a train nobody could tell it about"


def test_a_rerun_after_a_queue_bound_exit_3_takes_back_its_original_place(gates: QueueGates) -> None:
    module = gates.module
    module.macos_hold = lambda *args, **kwargs: None
    gates.gate("run", "13", "--head", "c" * 40)
    gates.hold("merge.lock")
    later = [gates.gate("run", str(pr), "--head", str(pr % 10) * 40) for pr in (14, 15)]

    def others_join() -> None:  # 14 and 15 queue behind 13 while it waits
        gates.clock.on_sleep = lambda: None
        for gate in later:
            gates.hold(f"pr-{gate.pr}.lock")
            gates.join(gate)

    gates.clock.on_sleep = others_join
    first = gates.gate("run", "13", "--head", "c" * 40, "--queue-max-min", "1")
    with pytest.raises(module.GateExit) as exit_:
        module.run(first)
    assert exit_.value.code == 3 and "queue bound reached" in str(exit_.value)
    assert gates.queue() == [13, 14, 15]
    joined_at = gates.entries()[0]["joined_at"]
    gates.clock.now += 3600  # past --queue-grace-seconds, inside the kept-place window
    with later[0].state.locked():
        module.turn_once(later[0])
    assert gates.queue() == [14, 15]
    rerun = gates.gate("run", "13", "--head", "c" * 40)
    gates.join(rerun)
    assert gates.queue() == [13, 14, 15], "a re-run after a non-fault exit 3 lost its queue place"
    assert gates.entries()[0]["joined_at"] == joined_at
    with rerun.state.locked():
        assert rerun.state.take_place(13) is None  # one use
    [gone] = [r for r in gates.admissions() if r["pr"] == 13 and r["state"] == "abandoned" and "queue_removed" in r]
    assert gone["queue_removed"]["pr"] == 14 and "not seen" in gone["queue_removed"]["reason"]


def stub_train_checks(module) -> None:
    module.required_checks = lambda gate: []
    module.macos_red_tests = lambda gate: None
    module.not_ready = lambda gate, entry, required, red: None


def queued_member(gates: QueueGates, pr: int, head: str):
    """A live run of pr waiting in the queue with its own admission."""
    gates.hold(f"pr-{pr}.lock")
    member = gates.gate("run", str(pr), "--head", head)
    gates.join(member)
    return member


def captain_with_lock(gates: QueueGates, pr: int, head: str):
    """pr's run with the merge lock: its entry is out of the queue, as turn_once leaves it."""
    captain = gates.gate("run", str(pr), "--head", head)
    gates.join(captain)
    queue = captain.state.queue()
    captain.entry = next(e for e in queue if e["pr"] == pr)
    captain.state.write_queue([e for e in queue if e is not captain.entry])
    return captain


@pytest.mark.parametrize("window", ["merged", "merging"])
def test_a_member_a_train_merged_or_is_merging_never_rides_the_next_train(gates: QueueGates, window: str) -> None:
    module = gates.module
    gates.gate("run", "12", "--head", "a" * 40)
    member = queued_member(gates, 14, "d" * 40)
    captain = captain_with_lock(gates, 13, "c" * 40)
    stub_train_checks(module)
    with captain.state.locked():
        if window == "merged":  # the train merged; #14's run has not polled since
            captain.state.landed(member.admission_key, "e" * 40, {"head": "d" * 40}, {"pr": 900})
        else:  # the train's merge call started
            captain.state.write_receipt("e" * 40, {"state": "merging", "pr": 900, "members": [
                {"pr": 14, "head": "d" * 40, "admission_key": member.admission_key}]})
    assert gates.queue() == [14]
    assert module.ready_batch(captain) == [captain.entry], "a member of a merged train rode the next train"


def test_an_entry_a_gate_before_zeta_643_rejoined_with_an_ended_admission_never_rides(gates: QueueGates) -> None:
    module = gates.module
    gates.gate("run", "12", "--head", "a" * 40)
    member = queued_member(gates, 14, "d" * 40)
    with member.state.locked():  # an old-code re-run reused the entry and kept this ended admission's key
        member.state.abandon(member.admission_key, 3, "queue bound reached")
    captain = captain_with_lock(gates, 13, "c" * 40)
    stub_train_checks(module)
    assert module.ready_batch(captain) == [captain.entry], "an entry with an ended admission rode a train"


def test_a_merged_train_takes_its_members_out_of_the_queue_by_admission_key(gates: QueueGates) -> None:
    module = gates.module
    heads = {13: "c" * 40, 14: "d" * 40, 15: "f" * 40}
    gates.gate("run", "12", "--head", "a" * 40)
    member = queued_member(gates, 14, heads[14])
    other = queued_member(gates, 15, heads[15])  # not in this train
    gates.hold("pr-16.lock")
    queue = member.state.queue()  # a live entry of a gate before admissions: no admission_key
    queue.append({"pr": 16, "lane": "old", "joined_at": gates.clock.now, "seen_at": gates.clock.now, "head": "1" * 40})
    member.state.write_queue(queue)
    captain = captain_with_lock(gates, 13, heads[13])
    captain.git = lambda *args: (0, "b" * 40)
    captain.api = lambda path, method, fields: (201, {"number": 900})
    captain.read_pr = lambda number=None: {"head": {"sha": heads[number]}, "state": "open"}
    module.wait_required = lambda *args, **kwargs: None
    module.required_checks = lambda gate: []
    module.macos_red_tests = lambda gate: None
    module.macos_hold = lambda *args, **kwargs: None
    module.verify_and_merge = lambda *args, **kwargs: None
    members = [captain.entry, next(e for e in captain.state.queue() if e["pr"] == 14)]
    train = module.merge_train(captain, "train/gate-1", "9" * 40, members, False, {})
    os.close(train["pr_fd"])
    assert gates.queue() == [15, 16], "a merged member's entry outlived its train's merge lock"
    [record] = [r for r in gates.admissions() if r["admission_key"] == member.admission_key]
    assert record["queue_removed"]["pr"] == 13 and "merged in gate train #900" in record["queue_removed"]["reason"]
    assert "queue_removed" not in next(r for r in gates.admissions() if r["admission_key"] == other.admission_key)


def test_a_turn_takes_out_a_gone_runs_entry_that_a_train_dropped(gates: QueueGates) -> None:
    gates.gate("run", "12", "--head", "a" * 40)
    gates.hold("merge.lock")
    gone = gates.gate("run", "13", "--head", "c" * 40)
    gates.join(gone)  # its run is gone: nobody holds pr-13.lock
    with gone.state.locked():
        gone.state.abandon(gone.admission_key, 4, "#13 conflicts with main", leaves_queue=True)
    waiter = queued_member(gates, 12, "a" * 40)
    assert gates.queue() == [13, 12]
    with waiter.state.locked():
        assert gates.module.turn_once(waiter) == "#12 is #1 in the queue; lock owner #?"
    assert gates.queue() == [12]
    [record] = [r for r in gates.admissions() if r["pr"] == 13]
    assert {k: record["queue_removed"][k] for k in ("pr", "command")} == {"pr": 12, "command": "run"}
    assert "dropped" in record["queue_removed"]["reason"]


def keep_place_file(gates: QueueGates, places: dict) -> None:
    (gates.state / "places.json").write_text(json.dumps(places))


def test_leave_gives_up_the_queue_place_of_a_waiting_run_and_its_kept_place(gates: QueueGates) -> None:
    module = gates.module
    gates.gate("run", "12", "--head", "a" * 40)
    gates.hold("merge.lock")
    waiting = queued_member(gates, 13, "c" * 40)
    keep_place_file(gates, {"13": {"joined_at": gates.clock.now - 500, "kept_at": gates.clock.now}})
    assert module.leave(gates.gate("leave", "13")) == 0
    assert gates.queue() == []
    with waiting.state.locked():
        assert waiting.state.take_place(13) is None, "leave kept the PR's place"
    with pytest.raises(module.Left):
        module.wait_turn(waiting, "c" * 40)
    [record] = [r for r in gates.admissions() if r["pr"] == 13]
    assert (record["state"], record["keeps_place"], record["queue_removed"]["command"]) == ("abandoned", False, "leave")


def run_until_exit(gates: QueueGates, during_wait: Callable[[], None], *argv: str):
    """module.run of #13, with during_wait called at its first queue sleep; return its exit and the state's places."""
    module = gates.module
    module.macos_hold = lambda *args, **kwargs: None

    def once() -> None:
        gates.clock.on_sleep = lambda: None
        during_wait()

    gates.clock.on_sleep = once
    with pytest.raises(module.GateExit) as exit_:
        module.run(gates.gate("run", "13", "--head", "c" * 40, *argv))
    places = json.loads((gates.state / "places.json").read_text()) if (gates.state / "places.json").exists() else {}
    return exit_.value, places


def test_a_waiting_run_whose_entry_a_gate_before_zeta_643_left_keeps_no_place(gates: QueueGates) -> None:
    gates.gate("run", "13", "--head", "c" * 40)
    gates.hold("merge.lock")

    def old_leave() -> None:  # an old-code `leave`: the entry goes, and no admission or record says so
        gates.gate("status").state.write_queue([])

    error, places = run_until_exit(gates, old_leave)
    assert error.code == 3 and "left the queue" in str(error)
    assert "13" not in places, "a run whose entry a leave took out kept its place"


def test_a_run_a_rerun_superseded_keeps_no_place(gates: QueueGates) -> None:
    gates.gate("run", "13", "--head", "c" * 40)
    gates.hold("merge.lock")
    error, places = run_until_exit(gates, lambda: gates.join(gates.gate("run", "13", "--head", "c" * 40)))
    assert error.code == 3 and "superseded" in str(error)
    assert "13" not in places, "a superseded run kept a place over its re-run's entry"


def test_a_member_whose_train_merge_call_failed_keeps_its_place(gates: QueueGates) -> None:
    module = gates.module
    gates.gate("run", "13", "--head", "c" * 40)
    gates.hold("merge.lock")
    steps: list[Callable[[], None]] = []
    seen: dict = {}

    def merge_call_starts() -> None:  # the captain's train merge call started: #13 is bound in its merging receipt
        captain = seen["captain"] = captain_with_lock(gates, 12, "a" * 40)
        [entry] = [e for e in captain.state.queue() if e["pr"] == 13]
        seen["joined_at"], seen["members"] = entry["joined_at"], [captain.entry, entry]
        with captain.state.locked():
            captain.state.write_receipt("e" * 40, {"state": "merging", "pr": 900, "members": [
                {"pr": 13, "head": "c" * 40, "admission_key": entry["admission_key"]}]})

    def merge_call_fails() -> None:  # #13 polled while the call was in flight; the call failed and nothing landed
        captain = seen["captain"]
        captain.git = lambda *args: (0, "b" * 40)
        captain.api = lambda path, method, fields: (201, {"number": 900})
        heads = {12: "a" * 40, 13: "c" * 40, 900: "9" * 40}  # the train PR is still open: its merge did not land
        captain.read_pr = lambda number=None: {"head": {"sha": heads[number]}, "state": "open"}
        module.wait_required = lambda *args, **kwargs: None
        stub_train_checks(module)

        def failed_merge_call(*args, **kwargs) -> None:
            captain.merge_started = True
            raise module.GateExit(module.REFUSED, "merge call failed")

        module.verify_and_merge = failed_merge_call
        with pytest.raises(module.GateExit) as captain_exit:
            module.merge_train(captain, "train/gate-1", "9" * 40, seen["members"], False, {})
        assert captain_exit.value.code == 3

    steps += [merge_call_starts, merge_call_fails]
    gates.clock.on_sleep = lambda: steps.pop(0)() if steps else None
    module.macos_hold = lambda *args, **kwargs: None
    with pytest.raises(module.GateExit) as exit_:
        module.run(gates.gate("run", "13", "--head", "c" * 40))
    assert exit_.value.code == 3 and "did not merge" in str(exit_.value)
    places = json.loads((gates.state / "places.json").read_text()) if (gates.state / "places.json").exists() else {}
    assert places.get("13", {}).get("joined_at") == seen["joined_at"], "a failed train merge call lost its place"
    gates.clock.now += 3600  # past --queue-grace-seconds: the entry goes, the kept place stays
    other = queued_member(gates, 14, "d" * 40)
    with other.state.locked():
        module.turn_once(other)
    assert gates.queue() == [14]
    gates.join(gates.gate("run", "13", "--head", "c" * 40))
    assert gates.queue() == [13, 14]
    assert gates.entries()[0]["joined_at"] == seen["joined_at"]


def test_a_kept_place_never_passes_the_lock_handover_of_a_hold(gates: QueueGates) -> None:

    module = gates.module
    gates.gate("run", "20", "--head", "2" * 40)
    gates.hold("merge.lock")
    now = gates.clock.now
    (gates.state / "owner.json").write_text(json.dumps({"pr": 20, "kind": "hold", "pid": 999_999, "lane": "h"}))
    module.stop_hold = lambda gate, pid: True
    run20 = gates.gate("run", "20", "--head", "2" * 40)
    with run20.state.locked():
        assert module.take_over_hold(run20) == 999_999
    assert gates.queue() == [20]
    keep_place_file(gates, {"13": {"joined_at": now - 500, "kept_at": now}})
    gates.join(gates.gate("run", "13", "--head", "c" * 40))
    assert gates.queue() == [20, 13], "a kept place passed the queue head a hold handed the merge lock to"


# ZETA-643 throughput: whole gate turns in process against a fake github and git (TrainHub) on the virtual clock.
# A queued run is a test-held pr lock with its own admission; a run that takes its turn is module.run itself.

HUB_REQUIRED = ["pytest", "ruff"]


def hub_sha(kind: int, number: int) -> str:
    return f"{kind:x}{number:039x}"


class TrainHub:
    """github and git for one gate: PR heads and their checks, trains built with merge-tree and commit-tree, CI that
    takes ci_s on the clock (queue_s of it waiting for a runner), reruns, and merges that move main. A train is red
    while it holds a red PR; a flaky PR makes only the first CI attempt of a train red; an early PR makes ruff fail
    at once on the first attempt while pytest still runs. Like github, a rerun of a run in progress is refused."""

    TURN_CAP_S = 12 * 3600  # virtual time one turn may take: a regression that never exits fails, never hangs

    def __init__(self, module, state: Path, clock: GateClock, ci_s: float = 900) -> None:
        self.module, self.state, self.clock, self.ci_s, self.queue_s = module, state, clock, ci_s, 60.0
        self.argv: tuple[str, ...] = ()  # extra `run` options of every turn
        self.early: set[int] = set()
        self.refused: list[str] = []  # reruns github refused
        self.main, self.base = hub_sha(1, 0), {}  # base: the main sha a commit was built on
        self.prs: dict[int, dict] = {}  # number -> head, state, merged, checks (green/pending/red) or train facts
        self.members: dict[str, set[int]] = {}  # commit -> source PRs it merges
        self.branches: dict[str, str] = {}
        self.merged: list[list[int]] = []  # members of each merge, in merge order
        self.ci_rounds = 0
        self.red, self.flaky = set(), set()
        self.serial = itertools.count(1)
        self.fds: dict[int, int] = {}
        self.queued: dict[int, object] = {}  # pr -> the gate of its waiting run

    def pull(self, pr: int, checks: str = "green") -> str:
        head = hub_sha(2, pr)
        self.prs[pr] = {"head": head, "state": "open", "checks": checks}
        self.base[head], self.members[head] = self.main, {pr}
        return head

    def gate(self, *argv: str):
        gate = self.module.Gate(self.module.parse_args(["--state-dir", str(self.state), *argv]))
        gate.command = self.command
        return gate

    def queue_run(self, pr: int, *argv: str) -> None:
        """pr's run joins and waits: a live pr lock and an admission."""
        self.fds[pr] = self.module.try_flock(self.state / f"pr-{pr}.lock")
        assert self.fds[pr] is not None
        gate = self.queued[pr] = self.gate("run", str(pr), "--lane", f"l{pr}", "--head", self.prs[pr]["head"], *argv)
        with gate.state.locked():
            self.module.join_queue(gate, None, gate.args.head)

    def turn(self, pr: int) -> int:
        """pr's run (a re-run of its queued one, as its lane would) takes its turn: its exit code."""
        os.close(self.fds.pop(pr))
        self.queued.pop(pr, None)
        cap = self.clock.now + self.TURN_CAP_S

        def capped() -> None:
            if self.clock.now > cap:
                pytest.fail(f"#{pr}'s turn ran past {self.TURN_CAP_S} s of gate time")

        self.clock.on_sleep = capped
        try:
            return self.module.run(self.gate("run", str(pr), "--lane", f"l{pr}", "--head", self.prs[pr]["head"],
                                             *self.argv))
        except self.module.GateExit as error:
            return error.code
        finally:
            self.clock.on_sleep = lambda: None

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)

    def checks(self, sha: str) -> list[dict]:
        pr = next((n for n, p in self.prs.items() if p["head"] == sha), None)
        facts = self.prs[pr]
        names = [*HUB_REQUIRED, "merge resolution"]
        if "checks" in facts:  # a source PR head
            state = facts["checks"]
            if state == "pending" and self.clock.now >= facts.get("green_at", math.inf):
                state = facts.get("final", "green")
            return [{"id": i, "name": n, "status": "in_progress" if state == "pending" else "completed",
                     "conclusion": None if state == "pending" else "failure" if state == "red" and n == "pytest"
                     else "success", "details_url": f"https://github.com/o/r/actions/runs/{70 + i}/job/1"}
                    for i, n in enumerate(names)]
        running = self.clock.now - facts["started"]
        red = bool(self.members[sha] & self.red) or (facts["attempt"] == 1 and bool(self.members[sha] & self.flaky))
        attempt = facts["attempt"]
        early = attempt == 1 and bool(self.members[sha] & self.early) and running >= self.queue_s

        def check(i: int, n: str) -> dict:
            if early and n == "ruff":
                status, conclusion = "completed", "failure"
            else:
                status = "queued" if running < self.queue_s else "in_progress" if running < self.ci_s else "completed"
                conclusion = None if running < self.ci_s else "failure" if red and n == "pytest" else "success"
            return {"id": attempt * 100000 + pr * 10 + i, "name": n, "status": status, "conclusion": conclusion,
                    "details_url": f"https://github.com/o/r/actions/runs/{pr}/job/{attempt}"}

        return [check(i, n) for i, n in enumerate(names)]

    def reply(self, status: int, body: object) -> str:
        return f"HTTP/2.0 {status} X\n\n{json.dumps(body)}"

    def command(self, args: list[str]) -> subprocess.CompletedProcess:
        out, code = "", 0
        if args[0] == "git":
            code, out = self.git(args[1:])
        elif args[1:3] == ["pr", "merge"]:
            code = self.merge(int(args[3]), args[6])
        elif args[1:3] == ["run", "rerun"]:
            train = self.prs[int(args[3])]
            if self.clock.now - train["started"] < self.ci_s:  # github: the workflow run is still in progress
                self.refused.append(args[3])
                code = 1
            else:
                train.update(attempt=train["attempt"] + 1, started=self.clock.now)
                self.ci_rounds += 1
        else:
            out = self.api(args[4], args[5].removeprefix("repos/{owner}/{repo}/"), args[6:][1::2])
        return subprocess.CompletedProcess(args, code, out, "")

    def git(self, args: list[str]) -> tuple[int, str]:
        if args[0] == "rev-parse":
            return 0, self.main
        if args[:2] == ["merge-base", "--is-ancestor"]:
            older, newer = (self.main if a == "origin/main" else a for a in args[2:4])
            return (0 if older == newer or self.base.get(newer) == older else 1), ""
        if args[0] == "merge-base":
            return 0, self.base.get(args[1], self.main)
        if args[0] == "merge-tree":
            return 0, f"tree {args[2]} {args[3]}"
        if args[0] == "commit-tree":
            chain, head = args[3], args[5]
            sha = hub_sha(3, next(self.serial))
            self.base[sha] = self.base.get(chain, chain) if chain != self.main else self.main
            self.members[sha] = self.members.get(chain, set()) | self.members[head]
            return 0, sha
        if args[0] == "push" and "--delete" not in args:
            sha, branch = args[3].split(":refs/heads/")
            self.branches[branch] = sha
        if args[0] == "show":
            return 128, ""
        return 0, ""

    def api(self, method: str, path: str, fields: list[str]) -> str:
        form = dict(field.split("=", 1) for field in fields)
        if path == "branches/main/protection/required_status_checks":
            return self.reply(200, {"contexts": HUB_REQUIRED})
        if match := re.fullmatch(r"commits/(\w+)/check-runs\?per_page=100", path):
            return self.reply(200, {"check_runs": self.checks(match[1])})
        if match := re.fullmatch(r"compare/main\.\.\.(\w+)", path):
            return self.reply(200, {"behind_by": 0 if self.base.get(match[1]) == self.main else 1})
        if path == "pulls" and method == "POST":
            number = TRAIN + len([p for p in self.prs if p >= TRAIN])
            head = self.branches[form["head"]]
            self.prs[number] = {"head": head, "state": "open", "attempt": 1, "started": self.clock.now}
            self.ci_rounds += 1
            return self.reply(201, {"number": number})
        if match := re.fullmatch(r"pulls/(\d+)/update-branch", path):  # a solo turn of a gate before ZETA-643
            facts = self.prs[int(match[1])]
            new = hub_sha(4, next(self.serial))
            self.base[new], self.members[new] = self.main, self.members[facts["head"]]
            facts.update(head=new, checks="pending", green_at=self.clock.now + self.ci_s,
                         final="red" if self.members[new] & self.red else "green")
            self.ci_rounds += 1
            return self.reply(202, {})
        if match := re.fullmatch(r"pulls/(\d+)", path):
            facts = self.prs[int(match[1])]
            if method == "PATCH":
                facts["state"] = "closed"
                return self.reply(200, {})
            return self.reply(200, {"head": {"sha": facts["head"]}, "state": facts["state"], "draft": False,
                                    "merged": "merge_sha" in facts, "merge_commit_sha": facts.get("merge_sha")})
        if re.fullmatch(r"issues/\d+/comments", path):
            return self.reply(201, {})
        return self.reply(404, {"message": f"no fake for {method} {path}"})

    def merge(self, number: int, head: str) -> int:
        facts = self.prs[number]
        if facts["head"] != head or self.base.get(head) != self.main:
            return 1
        self.main = facts["merge_sha"] = hub_sha(5, number)
        facts["state"] = "closed"
        self.merged.append(sorted(self.members[head]))
        return 0

    def settle_waiting(self) -> dict[int, int]:
        """Each waiting run whose admission a train settled (merged, refused, or ended) takes its exit, as its own
        wait_turn does; a run whose admission ended with exit 3 re-runs (its lane keeps its place)."""
        exits = {}
        for pr, gate in list(self.queued.items()):
            with gate.state.locked():
                record = gate.state.admission(gate.admission_key) or {}
            if record.get("state") == "active" and not record.get("merge_sha"):
                continue
            os.close(self.fds.pop(pr))
            del self.queued[pr]
            try:
                exits[pr] = self.module.wait_turn(gate, gate.args.head)
            except self.module.GateExit as error:
                exits[pr] = error.code
            if exits[pr] == 3:
                self.queue_run(pr)
        return exits

    def drain(self, limit: int = 40) -> dict[int, int]:
        """Give the first waiting run in the queue its turn until no run waits: every PR's final exit."""
        exits: dict[int, int] = {}
        for _ in range(limit):
            exits.update(self.settle_waiting())
            queue = [e["pr"] for e in json.loads((self.state / "queue.json").read_text()) if e["pr"] in self.fds]
            if not queue:
                return exits
            pr = queue[0]
            exits[pr] = self.turn(pr)
            if exits[pr] == 3:
                self.queue_run(pr)
        pytest.fail(f"queue not drained: {json.loads((self.state / 'queue.json').read_text())}")


def no_verification(module) -> None:
    """Main verification is out of scope here: the verifier lock is taken and the merge counts as green."""
    module.macos_red_tests = lambda gate: None
    module.macos_hold = lambda *args, **kwargs: None
    module.handoff_verification = lambda gate, sha, fd, pr_fd=None: (os.close(fd), 0)[1]


@pytest.fixture
def hub(tmp_path: Path):
    module = load_gate_module()
    clock = module.time = GateClock(1_000_000.0)
    no_verification(module)
    (tmp_path / "state").mkdir()
    hub = TrainHub(module, tmp_path / "state", clock)
    try:
        yield hub
    finally:
        hub.close()


def turn_records(hub: TrainHub) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((hub.state / "receipts" / "turns").glob("*.json"))]


def test_a_driver_that_is_not_ready_merges_up_to_8_ready_entries_behind_it(hub: TrainHub) -> None:
    hub.pull(10, "pending")
    hub.prs[10]["green_at"] = hub.clock.now + 3600
    for pr in range(11, 20):
        hub.pull(pr)
    for pr in range(10, 20):
        hub.queue_run(pr)
    code = hub.turn(10)
    assert hub.merged == [list(range(11, 19)), [19], [10]], "a not-ready driver blocked the ready entries behind it"
    assert code == 0
    first = turn_records(hub)[0]
    assert (first["pr"], first["driver_ready"], first["merged"], first["result"]) == (10, False, list(range(11, 19)),
                                                                                    "others")
    assert hub.settle_waiting() == {pr: 0 for pr in range(11, 20)}


def test_a_red_train_reruns_once_then_splits_and_the_red_member_alone_exits_1(hub: TrainHub) -> None:
    for pr in (11, 12, 13, 14):
        hub.pull(pr)
        hub.queue_run(pr)
    hub.red.add(14)
    joined = {e["pr"]: e["joined_at"] for e in json.loads((hub.state / "queue.json").read_text())}
    code = hub.turn(11)
    assert hub.merged == [[11, 12]], "the first half of a red train did not merge in the same lock hold"
    assert code == 0
    queue = json.loads((hub.state / "queue.json").read_text())
    assert [(e["pr"], e["joined_at"]) for e in queue] == [(13, joined[13]), (14, joined[14])], "cut half lost places"
    assert not [e for e in queue if "solo" in e] and not (hub.state / "places.json").exists()
    [hold] = turn_records(hub)
    assert [(r["members"], r["result"], r.get("rerun"), r.get("cut")) for r in hold["rounds"]] == [
        ([11, 12, 13, 14], "red", ["pytest"], [13, 14]), ([11, 12], "merged", None, None)]
    assert hold["merge_sha"] == hub_sha(5, TRAIN + 1) and hold["lock_wait_s"] >= 0 and hold["hold_s"] > 1800
    assert all(r["ci_running_s"] >= r["ci_queued_s"] >= 0 and r["build_s"] >= 0 for r in hold["rounds"])
    assert "merge_s" in hold["rounds"][1]
    assert hub.drain() == {12: 0, 13: 0, 14: 1}
    assert hub.merged == [[11, 12], [13]]
    records = [json.loads(p.read_text()) for p in (hub.state / "receipts" / "admissions").glob("*.json")]
    [red] = [r for r in records if r["pr"] == 14 and r["state"] == "abandoned" and r["exit_code"] != 3]
    assert red["exit_code"] == 1 and "alone is red" in red["reason"] and "queue_removed" in red
    assert json.loads((hub.state / "queue.json").read_text()) == []


def test_a_flaky_train_that_passes_its_rerun_merges_every_member(hub: TrainHub) -> None:
    for pr in (11, 12, 13):
        hub.pull(pr)
        hub.queue_run(pr)
    hub.flaky.add(12)
    code = hub.turn(11)
    assert hub.merged == [[11, 12, 13]], "a flake that passed its rerun did not merge the whole train"
    assert code == 0
    assert hub.ci_rounds == 2  # the train and its one rerun
    assert hub.settle_waiting() == {12: 0, 13: 0}


def test_a_run_whose_head_already_failed_a_required_check_never_joins(hub: TrainHub) -> None:
    hub.pull(12, "red")
    gate = hub.gate("run", "12", "--lane", "l12", "--head", hub.prs[12]["head"])
    with pytest.raises(hub.module.GateExit) as exit_:
        hub.module.run(gate)
    assert exit_.value.code == 1
    assert not (hub.state / "receipts" / "admissions").exists(), "a red head joined the queue"
    assert "required check failed on head" in str(exit_.value) and "pytest" in str(exit_.value)


def test_a_dead_entry_at_the_queue_head_does_not_block_the_lock(hub: TrainHub) -> None:
    for pr in (12, 13):
        hub.pull(pr)
        hub.queue_run(pr)
    os.close(hub.fds.pop(12))  # #12's run is gone, inside its grace: it keeps its place
    hub.queued.pop(12)
    waiter = hub.queued[13]
    with waiter.state.locked():
        waiting = hub.module.turn_once(waiter)
    assert waiting is None, f"a dead entry blocked the lock: {waiting}"
    assert [e["pr"] for e in json.loads((hub.state / "queue.json").read_text())] == [12]
    waiter.release()


def test_a_hold_or_solo_run_passes_every_rider_behind_an_idle_driver(hub: TrainHub) -> None:
    hub.pull(10, "pending")
    hub.pull(11, "pending")
    for pr in (10, 11):
        hub.queue_run(pr)
    queue = json.loads((hub.state / "queue.json").read_text())
    queue[0]["idle_until"] = hub.clock.now + 600  # #10 drove a turn and found nothing ready, #11 included
    (hub.state / "queue.json").write_text(json.dumps(queue))
    hub.fds[12] = hub.module.try_flock(hub.state / "pr-12.lock")
    solo = hub.gate("run", "12", "--lane", "l12")
    with solo.state.locked():
        hub.module.join_queue(solo, None, hub.pull(12))
    try:
        with solo.state.locked():
            waiting = hub.module.turn_once(solo)
        assert waiting is None, f"a rider the idle driver found not ready blocked a solo run: {waiting}"
    finally:
        solo.release()


def test_a_ruff_red_while_pytest_runs_reruns_once_the_run_completed_and_merges_the_train(hub: TrainHub) -> None:
    for pr in (11, 12, 13):
        hub.pull(pr)
        hub.queue_run(pr)
    hub.early.add(12)  # ruff fails on the first attempt within a minute; pytest runs on for 15 min
    code = hub.turn(11)
    assert hub.refused == [], "the gate asked github to rerun a workflow run still in progress"
    assert hub.merged == [[11, 12, 13]], "a flake that failed while CI ran split the train without its rerun"
    assert code == 0 and hub.ci_rounds == 2
    [hold] = turn_records(hub)
    assert [(r["result"], r.get("rerun")) for r in hold["rounds"]] == [("merged", ["ruff"])]


def test_a_refused_rerun_cancels_the_reruns_it_started_and_counts_red(hub: TrainHub) -> None:
    calls: list[list[str]] = []

    def command(args: list[str]) -> subprocess.CompletedProcess:
        calls.append(args[1:])
        return subprocess.CompletedProcess(args, int(args[1:4] == ["run", "rerun", "72"]), "", "")

    runs = [{"details_url": f"https://github.com/o/r/actions/runs/{n}/job/1"} for n in (71, 72)]
    assert hub.module.rerun_failed(SimpleNamespace(command=command), runs) is False
    assert calls == [["run", "rerun", "71", "--failed"], ["run", "rerun", "72", "--failed"], ["run", "cancel", "71"]]


@pytest.mark.parametrize("cap, merged, code", [("240", [[11]], 0), ("120", [], 3)])
def test_a_runner_wait_pauses_each_round_bound_but_counts_against_the_hold_cap(
        hub: TrainHub, cap: str, merged: list, code: int) -> None:
    # each CI attempt waits 50 min for a runner, then runs 8: a red round with its rerun is 116 min of wall clock
    # and 16 counted, past the 20 min bound only if a pause counted; the cut half's round brings the hold to 174 min
    hub.queue_s, hub.ci_s = 50 * 60.0, 58 * 60.0
    hub.argv = ("--deadline-min", "20", "--hold-cap-min", cap)
    for pr in (11, 12):
        hub.pull(pr)
        hub.queue_run(pr)
    hub.red.add(12)
    assert hub.turn(11) == code
    assert hub.merged == merged
    [hold] = turn_records(hub)
    if code:
        assert "lock-hold cap reached (120 min" in hold["result"], hold
    else:
        assert hold["hold_s"] > 170 * 60


def test_a_train_member_past_its_queue_bound_keeps_its_admission_while_its_train_runs(hub: TrainHub) -> None:
    for pr in (11, 12):
        hub.pull(pr)
    hub.queue_run(12, "--queue-max-min", "1")
    member = hub.queued[12]
    driver = hub.gate("run", "11", "--lane", "l11", "--head", hub.prs[11]["head"])
    assert driver.try_take()
    try:
        with driver.state.locked():  # #11 drives a train with #12 in it
            driver.state.write_owner({**driver.state.owner(), "train_keys": [member.admission_key]})
        polls = []

        def poll(seconds: float, sleep=member.sleep) -> None:
            polls.append(seconds)
            if sum(polls) > 150:  # the bisect outlasts #12's 60 s queue bound
                raise StopIteration
            sleep(seconds)

        member.sleep = poll
        with pytest.raises(StopIteration):
            hub.module.wait_turn(member, member.args.head)
        with member.state.locked():
            record = member.state.admission(member.admission_key)
        assert record["state"] == "active", f"#12 abandoned an admission its running train still tests: {record}"
    finally:
        driver.release()


def test_ci_facts_is_stdlib_only_and_loads_by_path_isolated(tmp_path: Path) -> None:
    facts = Path(__file__).parents[1] / "src/zeta/fleet_board/_ci_facts.py"
    tree = ast.parse(facts.read_text(), filename=str(facts))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root in sys.stdlib_module_names, f"_ci_facts.py imports non-stdlib module {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"_ci_facts.py uses relative import at line {node.lineno}"
            assert node.module is not None
            root = node.module.split(".", 1)[0]
            assert root in sys.stdlib_module_names, f"_ci_facts.py imports non-stdlib module {node.module!r}"
    loader = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('_ci_facts_isolated', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert mod.check_outcome({'status': 'completed', 'conclusion': 'success'}) == 'success'\n"
        "assert not any(m == 'zeta' or m.startswith('zeta.') for m in sys.modules)\n"
    )
    # The gate runs under whatever python3 a shell resolves, including macOS /usr/bin/python3 (3.9).
    interpreters = [sys.executable, *(p for p in ("/usr/bin/python3",) if Path(p).is_file())]
    for interpreter in interpreters:
        proc = subprocess.run(
            [interpreter, "-I", "-c", loader, str(facts)],
            cwd=tmp_path, capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"{interpreter}: {proc.stderr}"
