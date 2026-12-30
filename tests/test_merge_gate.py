"""scripts/merge_gate.py against real git, real subprocesses, and a scripted fake gh."""

from __future__ import annotations

import fcntl
import importlib.util
import inspect
import json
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
        reply = {**reply, "body": {**reply["body"], "head": {"sha": tip}}}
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


# PR macOS is green only with its shards: a passed aggregate check alone may be a covered skip
MAC_GREEN = [(f"pytest (macos-latest, shard {n}/2)", "completed", "success") for n in (1, 2)] + [
    (MAC, "completed", "success")]
GREEN = runs_reply(*[(name, "completed", "success") for name in [*REQUIRED, PY312]], *MAC_GREEN)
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
                 "macos_wait_seconds": 0.3, "queue_grace_seconds": 900, **intervals}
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


@pytest.fixture
def gate(tmp_path: Path):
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
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/13", pr_reply(h13))
    go = hold_pending(gate, 12, h12)
    a = gate.start("run", "12", "--lane", "a")
    a.wait_for("#12 took the merge lock")
    b = gate.start("run", "13", "--lane", "b", "--head", h13)
    b.wait_for("#13 is #1 in the queue; lock owner #12")
    queued = json.loads((gate.state / "queue.json").read_text())
    go.touch()
    assert a.finish() == 0, a.output
    assert b.finish() == 0, b.output
    assert [(e["pr"], e.get("head"), e.get("mac_head")) for e in queued] == [(13, h13, None)]
    first, second = gate.receipt(merge_sha(12)), gate.receipt(merge_sha(13))
    assert second["queued_at"] <= first["merged_at"] <= second["lock_at"] <= second["merged_at"], (first, second)
    assert first["queued_at"] <= first["lock_at"] <= first["merged_at"], first
    assert second["queued_at"] == queued[0]["joined_at"]


TRAIN_GREEN = runs_reply(*[(name, "completed", "success") for name in [*REQUIRED, PY312, "merge resolution"]],
                         *MAC_GREEN)
TRAIN = 900  # the train PR the fake github opens


def train_scenario(gate: Harness, heads: dict[int, str]) -> None:
    """PRs 11 (no --head: never a member) and heads, a train PR that follows train/gate-1, and green checks."""
    for pr, head in heads.items():
        gate.set(f"GET pulls/{pr}", pr_reply(head))
    gate.set("POST pulls", {"status": 201, "body": {"number": TRAIN}})
    gate.set(f"GET pulls/{TRAIN}", {**pr_reply(""), "branch": "train/gate-1"})
    gate.set("PATCH pulls/*", {})
    gate.set("POST issues/*/comments", {"status": 201, "body": {}})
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


def train_parents(gate: Harness) -> list[list[str]]:
    """Parents of each commit on train/gate-1's first-parent chain, newest first, down to main."""
    chain = git(gate.repo.origin, "rev-list", "--first-parent", "--parents", f"{gate.repo.main}..train/gate-1")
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
    keys = gate.call_keys()
    assert {"PATCH pulls/12", "PATCH pulls/13", "POST issues/12/comments", "POST issues/13/comments"} <= set(keys)
    receipt = gate.receipt(merge_sha(TRAIN))
    assert {key: receipt[key] for key in ("schema_version", "pr", "head", "state", "merge_sha", "train")} == {
        "schema_version": 1, "pr": TRAIN, "head": gate.merges()[-1][5], "state": "green",
        "merge_sha": merge_sha(TRAIN), "train": "train/gate-1",
    }
    assert "macos_covered_by" not in receipt
    assert [(m["pr"], m["head"]) for m in receipt["members"]] == [(12, heads[12]), (13, heads[13])]
    assert len({m["admission_key"] for m in receipt["members"]}) == 2
    for member in receipt["members"]:
        result = json.loads(admission_path(gate, member["admission_key"]).read_text())
        assert (result["pr"], result["reviewed_head"], result["state"], result["merge_sha"]) == (
            member["pr"], member["head"], "green", merge_sha(TRAIN),
        )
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
    assert a.finish() == 0, a.output
    assert c.finish() == 0, c.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
    assert [parents[1] for parents in train_parents(gate)] == [heads[14], heads[12]]


@pytest.mark.parametrize("failure", ["moved", "red"])
def test_a_train_fails_closed_and_merges_nothing(gate: Harness, failure: str) -> None:
    heads = {pr: gate.repo.pull(pr, {f"{pr}.txt": str(pr)}) for pr in (11, 12, 13)}
    train_scenario(gate, heads)
    go_train = gate.tmp / "go-train"
    for pr in (12, 13):  # the members' own heads are green; the train's checks wait for go_train
        gate.set(f"GET commits/{heads[pr]}/check-runs", TRAIN_GREEN)
    red = runs_reply(("ruff", "completed", "failure"), ("pytest (ubuntu-latest, py3.14)", "completed", "success"))
    gate.set("GET commits/*/check-runs", {**PENDING, "until": str(go_train)}, red if failure == "red" else TRAIN_GREEN)
    if failure == "moved":
        moved = gate.repo.pull(13, {"13.txt": "pushed during the train"})
        gate.repo.publish(13, heads[13])
        gate.set("GET pulls/13", {**pr_reply(heads[13]), "until": str(go_train)}, pr_reply(moved))
    first, go, (a, b) = queue_behind_11(gate, heads)
    go.touch()
    a.wait_for(f"gate train #{TRAIN}")
    go_train.touch()
    assert a.finish() == 3, a.output
    assert b.finish() == (1 if failure == "moved" else 3), b.output
    assert first.finish() == (0 if failure == "moved" else 6), first.output
    assert [argv[2] for argv in gate.merges()] == ["11"]
    assert f"PATCH pulls/{TRAIN}" in gate.call_keys()
    assert not git(gate.repo.origin, "branch", "--list", "train/*")
    queued = json.loads((gate.state / "queue.json").read_text())
    if failure == "moved":  # the captain keeps its place; the moved member goes back to its lane
        assert [(e["pr"], "solo" in e) for e in queued] == [(12, False)]
    else:  # every member gets a solo turn
        assert [(e["pr"], "solo" in e) for e in queued] == [(12, True), (13, True)]
        assert "gate train refused: required check failed: ruff" in queued[0]["solo"]


def test_a_member_whose_checks_are_not_done_stays_queued_and_no_train_forms(gate: Harness) -> None:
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
    assert [argv[2] for argv in gate.merges()] == ["11", "12", "13"]
    assert not [key for key in gate.call_keys() if key in ("POST pulls", "PATCH pulls/12", "POST issues/12/comments")]
    assert not git(gate.repo.origin, "branch", "--list", "train/*")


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
    assert [argv[2] for argv in gate.merges()] == ["11", "13"]
    assert "POST pulls" not in gate.call_keys()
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
    assert first.finish() == 0, first.output
    assert a.finish() == 0, a.output
    assert "#13 stays queued: #12 in this train already bumps WRITER_EPOCH" in a.output
    assert c.finish() == 0, c.output
    assert b.finish() == 0, b.output
    assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN), "13"]
    assert [parents[1] for parents in train_parents(gate)] == [heads[14], heads[12]]


@pytest.mark.parametrize("overlap", [False, True])
def test_a_labeled_member_rides_only_when_its_macos_head_covers_the_train(gate: Harness, overlap: bool) -> None:
    old_main = gate.repo.main
    mac_head = gate.repo.pull(13, {"a.txt": "1\n2\n3\n4\nmac\n"}, base=old_main)
    gate.repo.advance_main({"main.txt": "main"})
    heads = {11: gate.repo.pull(11, {"11.txt": "11"}),
             12: gate.repo.pull(12, {"a.txt": "co\n2\n3\n4\n5\n"} if overlap else {"12.txt": "12"}),
             13: gate.repo.merge_main_into(13, mac_head)}
    train_scenario(gate, heads)
    gate.set("GET pulls/13", pr_reply(heads[13], ("macos",)))
    # green macOS only on the earlier head: the queue entry's mac_head is what covers the merged head
    gate.set(f"GET commits/{heads[13]}/check-runs", runs_reply(*[(n, "completed", "success") for n in REQUIRED]))
    first, go, (a, b) = queue_behind_11(gate, heads, **{"13": ["--macos-head", mac_head]})
    go.touch()
    assert first.finish() == 0, first.output
    assert a.finish() == 0, a.output
    assert b.finish() == 0, b.output
    if overlap:
        assert [argv[2] for argv in gate.merges()] == ["11", "12", "13"]
        assert f"macOS green on {mac_head[:12]} does not cover train/gate-1" in gate.receipt(merge_sha(13))["solo"]
    else:
        assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
        members = gate.receipt(merge_sha(TRAIN))["members"]
        assert [(m["pr"], m.get("macos_covered_by")) for m in members] == [(12, None), (13, mac_head)]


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
    # owner.json still names #12, but a waiter must not report a holder that is gone
    gate.set("GET pulls/14", pr_reply(gate.repo.pull(14, {"d.txt": "d"})))
    c = gate.start("run", "14", "--lane", "c")
    c.wait_for("#14 is #2 in the queue; lock free")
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


def put_train_success(gate: Harness, member_head: str, *, legacy: bool = False) -> None:
    sha = merge_sha(TRAIN)
    put_receipt(gate, sha, "verifying", TRAIN)
    member = {"pr": 12, "head": member_head}
    if not legacy:
        member["admission_key"] = json.loads((gate.state / "queue.json").read_text())[0]["admission_key"]
    target = gate.state / "receipts" / f"{sha}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({**gate.receipt(sha), "merge_sha": sha, "schema_version": 1, "members": [member]}))
    tmp.replace(target)
    if legacy:
        (gate.state / "outcome-12.json").write_text(json.dumps({"code": 0, "head": member_head, "train_pr": TRAIN,
                                                              "train_head": "e" * 40}))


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
    reply = pr_reply(head)
    reply["body"]["state"] = "closed"
    gate.set("GET pulls/12", reply)
    main = merge_sha(TRAIN)
    put_train_success(gate, head, legacy=True)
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


def test_macos_gate_uses_the_exact_check_name_and_never_queues_when_not_green(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12, ("macos",)))
    gate.set(f"GET commits/{h12}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in REQUIRED],
        ("pytest (macos-latest, shard 1/2)", "completed", "success"),
        (MAC, "completed", "failure"),
    ))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 3 and "macOS not green" in output
    assert "took the merge lock" not in output
    assert not (gate.state / "queue.json").exists() and not (gate.state / "owner.json").exists()
    assert gate.merges() == []


NO_RUNNER = "The job was not acquired by Runner of type hosted even after multiple attempts"
SUPERSEDED = "Canceling since a higher priority waiting request for ci-macos-pr-12 exists"


@pytest.mark.parametrize(("route", "case", "attempt", "shard", "note"), [
    *[(route, *row) for route in ("pr", "main") for row in [
        ("not acquired", 1, "cancelled", NO_RUNNER),
        ("not acquired again", 2, "cancelled", NO_RUNNER),
        ("test failure", 1, "failure", NO_RUNNER),
        ("normal cancel", 1, "cancelled", SUPERSEDED),
    ]],
    ("main", "duplicate verify", 1, "cancelled", NO_RUNNER),
    ("main", "ruff red", 1, "cancelled", NO_RUNNER),
    ("main", "run in progress", 1, "cancelled", NO_RUNNER),
])
def test_macos_shard_not_acquired_by_a_runner_is_rerun(
    gate: Harness, route: str, case: str, attempt: int, shard: str, note: str
) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    main = merge_sha(12)
    gate.set("GET pulls/12", pr_reply(h12, ("macos",) if route == "pr" else ()))
    red_mac = runs_reply(*[(name, "completed", "failure" if case == "ruff red" and name == "ruff" else "success")
                           for name in REQUIRED],
                         ("pytest (macos-latest, shard 2/2)", "completed", shard), (MAC, "completed", "failure"),
                         (PY312, "completed", "success"))
    go = gate.tmp / "go-main"
    if route == "pr":
        gate.set(f"GET commits/{h12}/check-runs", red_mac)
    elif case == "duplicate verify":  # GitHub lists the rerun's new check runs late: the cancelled one stays latest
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
    if route == "pr":
        code, output = gate.run("run", "12", "--lane", "a")
        assert code == 3 and "macOS not green" in output, output
        assert "took the merge lock" not in output and gate.merges() == []
    elif case == "duplicate verify":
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
        receipt = gate.receipt(f"12-{h12}" if route == "pr" else main)
        assert [(r["run"], r["attempt"], r["jobs"]) for r in receipt["macos_reruns"]] == [(504, attempt, [902])]
    else:
        assert reruns() == [], reruns()


NOT_TAKEN_MAC = runs_reply(*[(name, "completed", "success") for name in REQUIRED],
                           ("pytest (macos-latest, shard 2/2)", "completed", "cancelled"), (MAC, "completed", "failure"))
REQUIRED_MAC_GREEN = runs_reply(*[(name, "completed", "success") for name in REQUIRED], *MAC_GREEN)


@pytest.mark.parametrize("route", ["update-branch", "gate train", "parked for fresh macOS"])
def test_pr_macos_reruns_reach_the_merge_receipt(gate: Harness, route: str) -> None:
    """A PR head's rerun of a shard no runner took is listed in the merge receipt, whichever head merges."""
    labeled = ("macos",)
    old = gate.repo.pull(12, {"b.txt": "b"})
    go = gate.tmp / "macos-green"
    gate.set("GET actions/runs/*/jobs", {"body": {"jobs": [
        {"id": 901, "name": "pytest (macos-latest, shard 1/2)", "conclusion": "success"},
        {"id": 902, "name": "pytest (macos-latest, shard 2/2)", "conclusion": "cancelled"},
    ]}})
    gate.set("GET actions/runs/*", {"body": {"status": "completed", "run_attempt": 1, "conclusion": "failure"}})
    gate.set("GET check-runs/*/annotations", {"body": [{"message": NO_RUNNER}]})
    gate.set("rerun *", {})
    if route == "update-branch":  # rerun before the queue on old; main moves; the gate merges the updated head
        gate.repo.advance_main({"c.txt": "c"})
        merged = gate.repo.merge_main_into(12, old)
        gate.set("GET pulls/12", {**pr_reply(old, labeled), "until": str(go)}, *[pr_reply(old, labeled)] * 3,
                 pr_reply(merged, labeled))
        gate.set("PUT pulls/12/update-branch", {"status": 202, "body": {"message": "Updating"}})
        gate.set(f"GET commits/{old}/check-runs", {**NOT_TAKEN_MAC, "until": str(go)}, REQUIRED_MAC_GREEN)
        code, output = gate.run("run", "12", "--lane", "a")
        assert code == 3 and "macOS not green" in output, output
        go.touch()
        code, output = gate.run("run", "12", "--lane", "a")
        assert code == 0, output
        listed = gate.receipt(merge_sha(12))
    elif route == "gate train":  # rerun before the queue on #12's head; #12 then rides a train with #13
        heads = {11: gate.repo.pull(11, {"11.txt": "11"}), 12: old, 13: gate.repo.pull(13, {"13.txt": "13"})}
        train_scenario(gate, heads)
        gate.set("GET pulls/12", pr_reply(old, labeled))
        gate.set(f"GET commits/{old}/check-runs", {**NOT_TAKEN_MAC, "until": str(go)}, TRAIN_GREEN)
        code, output = gate.run("run", "12", "--lane", "l12")
        assert code == 3 and "macOS not green" in output, output
        go.touch()
        first, go11, (a, b) = queue_behind_11(gate, heads)
        go11.touch()
        assert first.finish() == 0, first.output
        assert a.finish() == 0, a.output
        assert b.finish() == 0, b.output
        assert [argv[2] for argv in gate.merges()] == ["11", str(TRAIN)]
        listed = next(m for m in gate.receipt(merge_sha(TRAIN))["members"] if m["pr"] == 12)
    else:  # main changed a macOS environment file: the updated head waits for fresh macOS outside the lock
        gate.repo.advance_main({"pyproject.toml": "x"})
        fresh = gate.repo.merge_main_into(12, old)
        gate.set("GET pulls/12", *[pr_reply(old, labeled)] * 3, pr_reply(fresh, labeled))
        gate.set("PUT pulls/12/update-branch", {"status": 202})
        gate.set(f"GET commits/{old}/check-runs", REQUIRED_MAC_GREEN)
        # GitHub lists the not-acquired red until the rerun's checks appear
        gate.set(f"GET commits/{fresh}/check-runs", *[NOT_TAKEN_MAC] * 3, REQUIRED_MAC_GREEN)
        code, output = gate.run("run", "12", "--head", old, "--lane", "a", macos_wait_seconds=10)
        assert code == 0, output
        assert f"waiting for macOS on {fresh[:12]}" in output, output
        listed = gate.receipt(merge_sha(12))
    assert [call["argv"] for call in gate.calls() if call["key"].startswith("rerun")] == [
        ["run", "rerun", "504", "--failed"]]
    assert [(r["run"], r["attempt"], r["jobs"]) for r in listed.get("macos_reruns", [])] == [(504, 1, [902])], listed
    # the merge receipt replaces the PR head receipts that listed the rerun
    assert not [key for key in os.listdir(gate.state / "receipts") if key.startswith("12-")]


@pytest.mark.parametrize("overlap", [False, True])
def test_macos_green_on_an_earlier_head_covers_main_only_merges_without_overlap(
    gate: Harness, overlap: bool
) -> None:
    mac_head = gate.repo.pull(12, {"a.txt": "pr\n2\n3\n4\n5\n"})
    gate.repo.advance_main({"a.txt": "1\n2\n3\n4\nmain\n"} if overlap else {"c.txt": "c"})
    final = gate.repo.merge_main_into(12, mac_head)
    gate.set("GET pulls/12", pr_reply(final, ("macos",)))
    gate.set(f"GET commits/{mac_head}/check-runs", runs_reply(*MAC_GREEN))
    gate.set(f"GET commits/{final}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in REQUIRED], (MAC, "queued", None)
    ))
    code, output = gate.run("run", "12", "--lane", "a", "--macos-head", mac_head)
    if overlap:
        assert code == 3 and "macOS still queued" in output, output
        assert gate.merges() == [] and gate.lock_free("merge.lock")
    else:
        assert code == 0, output
        assert "covers" in output
        assert [argv[5] for argv in gate.merges()] == [final]


def test_skipped_and_cancelled_macos_duplicates_are_waited_past_on_the_final_head(gate: Harness) -> None:
    mac_head = gate.repo.pull(12, {"a.txt": "pr\n2\n3\n4\n5\n"})
    gate.repo.advance_main({"a.txt": "1\n2\n3\n4\nmain\n"})
    final = gate.repo.merge_main_into(12, mac_head)
    gate.set("GET pulls/12", pr_reply(final, ("macos",)))
    gate.set(f"GET commits/{mac_head}/check-runs", runs_reply(*MAC_GREEN))
    green = [(name, "completed", "success") for name in REQUIRED]
    # real shape: ci.yml's skipped job, a superseded cancelled duplicate, a newer skipped one, then the real run
    early = [*green, (MAC, "completed", "skipped"), (MAC, "completed", "cancelled"), (MAC, "completed", "skipped")]
    gate.set(f"GET commits/{final}/check-runs", runs_reply(*early), runs_reply(*early),
             runs_reply(*early, (MAC, "queued", None)), runs_reply(*early, *MAC_GREEN))
    code, output = gate.run("run", "12", "--lane", "a", "--macos-head", mac_head, macos_wait_seconds=10)
    assert code == 0, output
    assert [argv[5] for argv in gate.merges()] == [final]


def test_green_macos_head_stays_green_after_a_newer_skipped_run(gate: Harness) -> None:
    h12 = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(h12, ("macos",)))
    gate.set(f"GET commits/{h12}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in REQUIRED], *MAC_GREEN, (MAC, "completed", "skipped"),
    ))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0 and f"macOS green on {h12[:12]}" in output, output
    assert [argv[5] for argv in gate.merges()] == [h12]


COVERED_SKIP = runs_reply(("pytest (macos-latest, shard ${{ matrix.shard }}/2)", "completed", "skipped"),
                          (MAC, "completed", "success"))


@pytest.mark.parametrize(("case", "covered"), [
    ("covered", True),
    ("covered past a covered skip", True),
    ("main merge touches a PR file", False),
    ("main merge touches an environment file", False),
    ("main merge touches tests/support", False),
    ("no green ancestor", False),
    ("green ancestor red later", False),
    ("api failure", False),
    ("non-merge new commit", False),
])
def test_macos_cover_skips_only_a_green_head_plus_main_merges_that_touch_nothing_it_tested(
    gate: Harness, case: str, covered: bool
) -> None:
    mac = gate.repo.pull(12, {"a.txt": "pr\n2\n3\n4\n5\n"})
    gate.set(f"GET commits/{mac}/check-runs", runs_reply((MAC, "queued", None)) if case == "no green ancestor"
             else runs_reply(*MAC_GREEN))
    tip = mac
    if case in ("covered past a covered skip", "green ancestor red later"):
        gate.repo.advance_main({"c.txt": "c"})
        tip = gate.repo.merge_main_into(12, mac)
        gate.set(f"GET commits/{tip}/check-runs", COVERED_SKIP if case == "covered past a covered skip"
                 else runs_reply((MAC, "completed", "failure")))
    if case == "non-merge new commit":
        tip = gate.repo.pull(12, {"d.txt": "d"}, base=mac)
        gate.set(f"GET commits/{tip}/check-runs", runs_reply((MAC, "completed", "cancelled")))
    (gate.repo.work / "tests/support").mkdir(parents=True, exist_ok=True)
    gate.repo.advance_main({
        "main merge touches a PR file": {"a.txt": "1\n2\n3\n4\nmain\n"},
        "main merge touches an environment file": {"pyproject.toml": "x"},
        "main merge touches tests/support": {"tests/support/owned.py": "x"},
    }.get(case, {"e.txt": "e"}))
    final = gate.repo.merge_main_into(12, tip)
    # the PR workflow decides while its own macOS check on final is queued
    gate.set(f"GET commits/{final}/check-runs", {"status": 502, "body": {}} if case == "api failure"
             else runs_reply((MAC, "queued", None)))
    code, output = gate.run("macos-cover", "12", final)
    if covered:
        assert code == 0 and f"macOS covered by {mac} + main merge {final}" in output, output
    else:
        assert code != 0 and "macOS covered" not in output, output


@pytest.mark.parametrize("valid", [True, False])
def test_gate_settles_a_covered_skip_head_from_its_green_ancestor_and_never_from_the_skip(
    gate: Harness, valid: bool
) -> None:
    mac = gate.repo.pull(12, {"a.txt": "pr\n2\n3\n4\n5\n"})
    gate.repo.advance_main({"c.txt": "c"})
    final = gate.repo.merge_main_into(12, mac)
    gate.set("GET pulls/12", pr_reply(final, ("macos",)))
    gate.set(f"GET commits/{mac}/check-runs", runs_reply(*MAC_GREEN) if valid else runs_reply(*[
        (name, "completed", "success") for name in REQUIRED]))
    gate.set(f"GET commits/{final}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in REQUIRED],
        ("pytest (macos-latest, shard ${{ matrix.shard }}/2)", "completed", "skipped"), (MAC, "completed", "success"),
    ))
    code, output = gate.run("run", "12", "--lane", "a")
    if valid:
        assert code == 0 and f"macOS green on {mac[:12]} covers {final[:12]}" in output, output
        assert [argv[5] for argv in gate.merges()] == [final]
    else:
        assert code == 3 and "macOS not green" in output, output
        assert gate.merges() == []


def test_covered_skip_head_behind_an_environment_change_on_main_updates_and_waits_for_real_macos(
    gate: Harness,
) -> None:
    mac = gate.repo.pull(12, {"a.txt": "pr\n2\n3\n4\n5\n"})
    gate.repo.advance_main({"c.txt": "c"})
    skipped = gate.repo.merge_main_into(12, mac)
    gate.repo.advance_main({"pyproject.toml": "x"})
    new = gate.repo.merge_main_into(12, skipped)
    gate.set("GET pulls/12", *[pr_reply(skipped, ("macos",))] * 3, pr_reply(new, ("macos",)))
    gate.set("PUT pulls/12/update-branch", {"status": 202, "body": {"message": "Updating"}})
    gate.set(f"GET commits/{mac}/check-runs", runs_reply(*MAC_GREEN))
    gate.set(f"GET commits/{skipped}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in REQUIRED],
        ("pytest (macos-latest, shard ${{ matrix.shard }}/2)", "completed", "skipped"), (MAC, "completed", "success"),
    ))
    gate.set(f"GET commits/{new}/check-runs", runs_reply(
        *[(name, "completed", "success") for name in REQUIRED], *MAC_GREEN))
    code, output = gate.run("run", "12", "--lane", "a")
    assert code == 0, output
    assert f"waiting for macOS on {new[:12]}" in output, output
    assert [argv[5] for argv in gate.merges()] == [new]


@pytest.mark.parametrize("next_delta", [None, "disjoint", "overlap"])
def test_fresh_macos_keeps_its_queue_place_without_holding_the_merge_lock(
    gate: Harness, next_delta: str | None,
) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"pyproject.toml": "x"})
    fresh = gate.repo.merge_main_into(12, old)
    other = gate.repo.pull(13, {"c.txt": "c"})
    green = gate.tmp / "macos-green"
    after = fresh
    if next_delta:
        # Prepare the next update without moving main until the other PR has merged.
        git(gate.repo.work, "checkout", "-q", "main")
        next_main = gate.repo.commit("merge 13", {"c.txt": "c", **(
            {"pyproject.toml": "y"} if next_delta == "overlap" else {})})
        after = gate.repo.merge_main_into(12, fresh)
    labeled = ("macos",)
    gate.set("GET pulls/12", *[pr_reply(old, labeled)] * 3, pr_reply(fresh, labeled),
             {**pr_reply(fresh, labeled), "until": str(green)},
             *[pr_reply(fresh, labeled)] * 2, pr_reply(after, labeled))
    gate.set("PUT pulls/12/update-branch", {"status": 202})
    gate.set("GET pulls/13", pr_reply(other))
    required_green = [(name, "completed", "success") for name in REQUIRED]
    mac_green = runs_reply(*required_green, *MAC_GREEN)
    gate.set(f"GET commits/{old}/check-runs", mac_green)
    gate.set(f"GET commits/{fresh}/check-runs", {**runs_reply(
        *required_green, (MAC, "queued", None)), "until": str(green)}, mac_green)
    if next_delta:
        gate.set(f"GET commits/{after}/check-runs", runs_reply(
            *required_green, (MAC, "queued", None)), mac_green if next_delta == "overlap" else GREEN)

    a = gate.start("run", "12", "--head", old, fake_clock=True, macos_wait_seconds=2400)
    a.wait_for(f"waiting for macOS on {fresh[:12]}")
    assert gate.lock_free("merge.lock"), "queued macOS still holds the merge lock"
    assert gate.queue_prs() == [12]
    joined_at = json.loads((gate.state / "queue.json").read_text())[0]["joined_at"]
    b = gate.start("run", "13", "--head", other)
    assert b.finish() == 0, b.output
    assert gate.queue_prs() == [12]
    assert [args[2] for args in gate.merges()] == ["13"]
    if next_delta:
        git(gate.repo.work, "push", "-q", "origin", f"{next_main}:refs/heads/main")
    green.touch()
    assert a.finish() == 0, a.output
    assert [(args[2], args[5]) for args in gate.merges()] == [("13", other), ("12", after)]
    assert gate.receipt(merge_sha(12))["queued_at"] == joined_at
    assert gate.call_keys().count("PUT pulls/12/update-branch") == (2 if next_delta else 1)
    if next_delta:
        assert (f"waiting for macOS on {after[:12]}" in a.output) == (next_delta == "overlap")


@pytest.mark.parametrize("macos_wait,queue_max,why", [(60, "180", "macOS wait deadline"),
                                                     (2400, "1.5", "queue bound reached (1.5 min")])
def test_stuck_fresh_macos_gives_up_its_queue_place_and_records_why(
    gate: Harness, macos_wait: int, queue_max: str, why: str,
) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"pyproject.toml": "x"})
    fresh = gate.repo.merge_main_into(12, old)
    gate.set("GET pulls/12", *[pr_reply(old, ("macos",))] * 3, pr_reply(fresh, ("macos",)))
    gate.set("PUT pulls/12/update-branch", {"status": 202})
    gate.set(f"GET commits/{old}/check-runs", runs_reply(*MAC_GREEN))
    gate.set(f"GET commits/{fresh}/check-runs", runs_reply((MAC, "queued", None)))
    a = gate.start("run", "12", "--head", old, "--queue-max-min", queue_max, fake_clock=True,
                   macos_wait_seconds=macos_wait)
    assert a.finish() == 3, a.output
    assert gate.lock_free("merge.lock") and gate.queue_prs() == []
    assert gate.merges() == []
    receipt = gate.receipt(f"12-{fresh}")
    assert receipt is not None, "macOS deadline left no receipt"
    assert receipt["state"] == "abandoned"
    assert why in receipt["reason"] and "gave up its queue place" in receipt["reason"], receipt


def test_parking_for_macos_and_taking_the_lock_again_never_resets_the_queue_bound(gate: Harness) -> None:
    old = gate.repo.pull(12, {"b.txt": "b"})
    gate.repo.advance_main({"pyproject.toml": "x"})
    fresh = gate.repo.merge_main_into(12, old)
    git(gate.repo.work, "checkout", "-q", "main")
    next_main = gate.repo.commit("main moves again", {"pyproject.toml": "y"})
    after = gate.repo.merge_main_into(12, fresh)
    green = gate.tmp / "macos-green"
    labeled = ("macos",)
    gate.set("GET pulls/12", *[pr_reply(old, labeled)] * 3, pr_reply(fresh, labeled),
             {**pr_reply(fresh, labeled), "until": str(green)}, *[pr_reply(fresh, labeled)] * 2,
             pr_reply(after, labeled))
    gate.set("PUT pulls/12/update-branch", {"status": 202})
    required_green = [(name, "completed", "success") for name in REQUIRED]
    queued_mac = runs_reply(*required_green, (MAC, "queued", None))
    gate.set(f"GET commits/{old}/check-runs", runs_reply(*required_green, *MAC_GREEN))
    # the first park spends at least 12 polls (12 min) of the 30 min queue bound; the second park never sees green
    gate.set(f"GET commits/{fresh}/check-runs", {**queued_mac, "until": str(green)}, *[queued_mac] * 12,
             runs_reply(*required_green, *MAC_GREEN))
    gate.set(f"GET commits/{after}/check-runs", queued_mac)
    a = gate.start("run", "12", "--head", old, "--queue-max-min", "30", fake_clock=True,
                   github_poll_seconds=60, macos_wait_seconds=7200)
    a.wait_for(f"waiting for macOS on {fresh[:12]}")
    git(gate.repo.work, "push", "-q", "origin", f"{next_main}:refs/heads/main")
    green.touch()
    assert a.finish() == 3, a.output
    assert f"waiting for macOS on {after[:12]}" in a.output
    receipt = gate.receipt(f"12-{after}")
    assert receipt is not None and "queue bound reached (30 min" in receipt["reason"], receipt
    keys = gate.call_keys()
    parked = keys.count(f"GET commits/{fresh}/check-runs") + keys.count(f"GET commits/{after}/check-runs")
    # 60 s polls: both parks together fit in one 30 min bound (30 sleeps, plus one first read per park and the green)
    assert parked <= 33, parked
    assert gate.merges() == []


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
    green = runs_reply(*[(name, "completed", "success") for name in REQUIRED])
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
    gate.set("GET pulls/12", pr_reply(h12))
    gate.set("GET pulls/14", pr_reply(h14))
    assert gate.run("take", "12", "a")[0] == 0
    c = gate.start("run", "14", "--lane", "c")
    c.wait_for("#14 is #1 in the queue; lock owner #12")
    a = gate.start("run", "12", "--head", h12)
    assert [a.finish(), c.finish()] == [0, 0], a.output + c.output
    assert "#12 took over its hold" in a.output
    assert [argv[2] for argv in gate.merges()] == ["12", "14"]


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
    assert gate.receipt(main) | times == {
        "admission_key": gate.receipt(main)["admission_key"],
        "schema_version": 1, "state": "verifying", "pr": 12, "head": h12, "lane": "a", "merge_sha": main, **times}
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
    intent = gate.receipt(f"12-{h12}")
    assert intent["state"] == "merging"
    outcome_path = admission_path(gate, intent["admission_key"])
    assert json.loads(outcome_path.read_text())["state"] == "active"
    if landed:  # cut after promoting the canonical SHA, before removing the original intent
        target = gate.state / "receipts" / f"{merge_sha(12)}.json"
        target.write_text(json.dumps({**intent, "state": "verifying", "merge_sha": merge_sha(12)}))
    code, output = gate.run("verify")
    assert code == 0, output
    assert gate.receipt(f"12-{h12}") is None
    if landed:
        assert gate.receipt(merge_sha(12))["state"] == "green"
    else:
        assert "#12 did not merge" in output and gate.receipt(merge_sha(12)) is None
    outcome = json.loads(outcome_path.read_text())
    assert outcome["reviewed_head"] == h12
    assert outcome["state"] == ("green" if landed else "abandoned")
    before = outcome_path.read_bytes()
    assert gate.run("verify")[0] == 0
    assert outcome_path.read_bytes() == before
    assert len(gate.merges()) == 1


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
    # one read to see that no newer attempt exists, and no polling loop
    assert gate.call_keys()[calls:] == [f"GET commits/{main}/check-runs"]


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
    ("0 run unreadable", None, [OK, NOT_TAKEN], True, False, "red"),
    ("1 run or its rerun in progress", {"status": "in_progress", "run_attempt": 2}, [OK, NOT_TAKEN], True, True,
     "wait"),
    ("2 jobs unreadable", FRESH, None, True, False, "red"),
    ("2 failed shard, other not acquired, at the tip", FRESH, [FAIL, NOT_TAKEN], True, False, "red"),
    ("2 failed shard, other not acquired, below the tip", FRESH, [FAIL, NOT_TAKEN], False, False, "red"),
    ("2 failed shard in a replaced rerun", REPLACED, [FAIL, NOT_TAKEN], False, True, "red"),
    ("2 timed-out shard is a hang, not a cancel", FRESH, [OK, shard("timed_out")], True, False, "red"),
    ("3 every shard green, before the rerun's check is listed", USED | {"conclusion": "success"}, [OK, OK], True,
     True, "green"),
    ("4 fallback cancelled at the tip: the fallback reruns it", CANCELLED, [FELL_BACK, CANCEL], True, False, "wait"),
    ("4 fallback cancelled below the tip", CANCELLED, [FELL_BACK, CANCEL], False, False, "no result"),
    ("4 fallback cancelled beside a failed shard is red", CANCELLED, [FELL_BACK, FAIL], True, False, "red"),
    ("4 plain cancel in attempt 1 is not a fallback", CANCELLED, [OK, CANCEL], True, False, "red no tests"),
    ("5a not acquired at the tip", FRESH, [OK, NOT_TAKEN], True, False, "rerun"),
    ("5a rerun marked, its attempt not listed yet", FRESH, [OK, NOT_TAKEN], True, True, "wait"),
    ("5a not acquired again on a rerun", USED, [OK, NOT_TAKEN], True, False, "rerun"),
    ("5b not acquired below the tip", FRESH, [OK, NOT_TAKEN], False, False, "no result"),
    ("5c replaced rerun", REPLACED, [OK, NOT_TAKEN], False, True, "no result"),
    ("5c replaced rerun lists no jobs", REPLACED, [], True, True, "no result"),
    ("5d another cancel", FRESH, [OK, CANCEL], True, False, "red no tests"),
    ("5d another cancel beside a shard no runner took", FRESH, [NOT_TAKEN, CANCEL], True, False, "red no tests"),
])
def test_macos_decision_applies_its_rules_in_order(
    case: str, run: dict | None, shards: list | None, at_tip: bool, reran: bool, expected: str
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
])
def test_main_macos_verify_settles_from_the_commit_that_ran_it(
    gate: Harness, case: str, macs: list, target: int, run777: dict, shard1: str, marked: bool, code: int,
    expect: dict,
) -> None:
    commits = main_macos(gate, macs, run777, shard1)
    sha = commits[target]
    put_receipt(gate, sha, "verifying", 21 + target)
    if marked:  # its verifier reran this attempt: the receipt lists it
        path = gate.state / "receipts" / f"{sha}.json"
        done = {"run": 777, "attempt": run777["run_attempt"], "jobs": [972], "at": 0}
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


@pytest.mark.parametrize("case, attempts, reruns, stopped", [
    # each attempt of run 777 on the main tip: shard 1's annotations, shard 2's conclusion, verify --deadline-min
    ("not acquired at attempts 1, 2, 3", [AGAIN, AGAIN, AGAIN], [1, 2, 3], False),
    ("deadline reached", [AGAIN, (REAL_NOT_ACQUIRED_NOTES, "success", LATE)], [1], True),
    ("a rerun after a deadline stop clears the stop", [AGAIN, (REAL_NOT_ACQUIRED_NOTES, "success", LATE), AGAIN],
     [1, 3], False),
    ("a test failure beside a shard no runner took", [AGAIN, (REAL_NOT_ACQUIRED_NOTES, "failure", SETTLES)], [1],
     False),
    ("a concurrency cancel", [AGAIN, (CONCURRENCY, "success", SETTLES)], [1], False),
    ("a near-miss annotation", [(NEAR_MISS, "success", SETTLES)], [], False),
])
def test_main_tip_reruns_a_shard_no_runner_took_on_every_attempt_until_the_deadline(
    gate: Harness, case: str, attempts: list, reruns: list[int], stopped: bool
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
        rerun = attempt in reruns
        # a rerun waits for its result; a red that ran tests, or a cancel GitHub did not mark not-acquired, is red
        assert got == (5 if rerun or deadline == LATE else 6), (attempt, output)
        assert made == ([["run", "rerun", "777", "--failed"]] if rerun else []), (attempt, made)
    receipt = gate.receipt(tip)
    listed = [(entry["run"], entry["attempt"], entry["jobs"]) for entry in receipt.get("macos_reruns", [])]
    assert listed == [(777, attempt, [1000 + attempt]) for attempt in reruns], receipt
    assert all(isinstance(entry["at"], float) for entry in receipt.get("macos_reruns", [])), receipt
    assert ("deadline reached: no rerun of run 777 attempt 2" == receipt.get("macos_rerun_stopped")) == stopped, receipt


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
    got, output = gate.run("run", "30", "--lane", "a")
    assert got == code, output
    held = f"main macOS red on {red} (merged in range: {rng}) fails tests/test_x.py"
    if code:
        assert held in output and "add the `macos` label" in output and gate.merges() == [], output
        assert "took the merge lock" not in output, output  # refused before the queue
    elif "macos" in action:
        assert f"{held}; admitted: macOS green on {head[:12]}" in output, output
    elif "unreadable" in action:
        assert f"warning: main macOS red on {red} (merged in range: {rng}): no failing test file" in output, output
    else:
        assert "main macOS red" not in output or case == "hold admits an unrelated PR", output
    if not code:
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
    runs[13] = gate.start("run", "13", "--lane", "b", "--head", heads[13])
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
    receipt = gate.receipt(merge_sha(30)) or {}
    if case == "still valid":
        assert merged == ["12", "30", "13"] and receipt["priority"] == "red-main-fix", (merged, receipt)
        return
    assert merged == (["12", "13"] if case == "head moved" else ["12", "13", "30"]), merged
    assert "lock owner #13" in fix.output, fix.output  # it waited behind #13 after losing the front
    if case == "head moved":  # refused at its normal turn; the demotion names the moved head
        assert f"#30 lost its red-main-fix priority (head moved to {moved[:12]}" in fix.output, fix.output
        return
    reason = {"re-run without the flag": "re-run without --red-main-fix",
              "main turned green": "main is not red on macOS or a required check"}[case]
    assert "priority" not in receipt and receipt["priority_dropped"] == reason, receipt


def test_parked_red_main_fix_loses_priority_when_main_turns_green(gate: Harness) -> None:
    red_main(gate, "macos")
    old = gate.repo.pull(30, {"tests/test_x.py": "fixed\n"})
    main = gate.repo.advance_main({"pyproject.toml": "x"})
    fresh = gate.repo.merge_main_into(30, old)
    other = gate.repo.pull(13, {"c.txt": "c"})
    main_green = gate.tmp / "main-green"
    pr_green = gate.tmp / "pr-green"
    labeled = ("macos",)
    gate.set("GET pulls/30", *[pr_reply(old, labeled)] * 4, pr_reply(fresh, labeled))
    gate.set("PUT pulls/30/update-branch", {"status": 202})
    gate.set("GET pulls/13", pr_reply(other))
    gate.set(f"GET commits/{main}/check-runs", {**ci(None), "until": str(main_green)}, ci("success"))
    gate.set(f"GET commits/{old}/check-runs", GREEN)
    gate.set(f"GET commits/{fresh}/check-runs", {
        **runs_reply((MAC, "queued", None)), "until": str(pr_green),
    }, GREEN)

    fix = gate.start("run", "30", "--head", old, "--red-main-fix", fake_clock=True, macos_wait_seconds=2400)
    fix.wait_for(f"waiting for macOS on {fresh[:12]} outside the merge lock")
    assert gate.lock_free("merge.lock")
    assert gate.queue_prs() == [30]
    code, output = gate.run("run", "13", "--head", other, fake_clock=True)
    assert code == 0, output
    assert [args[2] for args in gate.merges()] == ["13"]

    main_green.touch()
    pr_green.touch()
    assert fix.finish() == 0, fix.output
    reason = "main is not red on macOS or a required check"
    assert f"#30 lost its red-main-fix priority ({reason})" in fix.output, fix.output
    assert fix.output.count("#30 took the merge lock") == 3, fix.output
    assert [(args[2], args[5]) for args in gate.merges()] == [("13", other), ("30", fresh)]
    receipt = gate.receipt(merge_sha(30))
    assert "priority" not in receipt and receipt["priority_dropped"] == reason, receipt
    assert receipt["solo"] == "resuming after fresh macOS", receipt


def admission_path(gate: Harness, key: str) -> Path:
    return gate.state / "receipts" / "admissions" / f"{key}.json"


@pytest.mark.parametrize("actual", ["merge", "missing", "other"])
def test_repeat_admission_retains_old_bytes_and_reports_actual_macos_sha(gate: Harness, actual: str) -> None:
    pr = 12
    head = gate.repo.pull(pr, {"b.txt": "b"})
    sha = merge_sha(pr)
    gate.set("GET pulls/12", pr_reply(head))
    gate.set(f"GET commits/{head}/check-runs", runs_reply(("ruff", "completed", "failure")), GREEN)
    main_runs = json.loads(json.dumps(GREEN))
    for check in main_runs["body"]["check_runs"]:
        if actual != "missing":
            check["head_sha"] = sha if actual == "merge" else "f" * 40
    gate.set(f"GET commits/{sha}/check-runs", main_runs)
    code, output = gate.run("run", str(pr), "--head", head)
    assert code == 1 and "required check failed: ruff" in output
    [old_path] = list(admission_path(gate, "*").parent.glob("*.json"))
    old = old_path.read_bytes()
    first = json.loads(old)
    assert first["state"] == "abandoned" and first["merge_sha"] is None
    assert first["required_check_conclusions"]["ruff"] == "failure"
    code, output = gate.run("run", str(pr), "--head", head)
    assert code == 0, output
    canonical = gate.receipt(sha)
    assert canonical["admission_key"] != first["admission_key"]
    assert old_path.read_bytes() == old
    second = json.loads(admission_path(gate, canonical["admission_key"]).read_text())
    assert second["schema_version"] == 1
    assert (second["state"], second["reviewed_head"], second["merge_sha"]) == ("green", head, sha)
    assert second["required_check_conclusions"] == {name: "success" for name in [*REQUIRED, MAC, PY312]}
    assert second["macos_covered_by"] == (sha if actual == "merge" else None)
    assert second["macos_exact_sha"] is (actual == "merge")
    assert "macos_covered_by" not in canonical


@pytest.mark.parametrize("maintenance", ["status", "verify"])
def test_torn_train_projection_is_repaired_before_canonical_prune(gate: Harness, maintenance: str) -> None:
    sha = merge_sha(TRAIN)
    keys = ["a" * 32, "b" * 32]
    members = [{"pr": pr, "head": str(pr % 10) * 40, "admission_key": key}
               for pr, key in zip((12, 13), keys, strict=True)]
    folder = admission_path(gate, keys[0]).parent
    folder.mkdir(parents=True)
    for member in members:
        admission_path(gate, member["admission_key"]).write_text(json.dumps({
            "schema_version": 1, "state": "active", "pr": member["pr"], "reviewed_head": member["head"],
            "admission_key": member["admission_key"],
        }))
    keep = 14 * 86400
    put_receipt(gate, sha, "red", TRAIN, age=keep + 60)
    target = gate.state / "receipts" / f"{sha}.json"
    receipt = {**gate.receipt(sha), "schema_version": 1, "merge_sha": sha, "members": members,
               "admission_terminal": {"state": "red", "required_check_conclusions": {"ruff": "failure", MAC: "pending"},
                                      "macos_covered_by": None}}
    target.write_text(json.dumps(receipt))
    first = admission_path(gate, keys[0])
    existing = {**json.loads(first.read_text()), "terminal_at": time.time() - keep + 60, "state": "red",
                "merge_sha": sha, "required_check_conclusions": {"ruff": "failure", MAC: "pending"},
                "macos_covered_by": None, "macos_exact_sha": False}
    first.write_text(json.dumps(existing))
    before = first.read_bytes()
    os.utime(first, (0, 0))  # mtime is not the retention clock
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert gate.run(maintenance)[0] == 0
        assert target.exists()
        assert json.loads(admission_path(gate, keys[1]).read_text())["state"] == "active"
    assert gate.run(maintenance)[0] == 0
    assert not target.exists()
    assert first.read_bytes() == before
    second = admission_path(gate, keys[1])
    facts = json.loads(second.read_text())
    assert facts["state"] == "red" and facts["merge_sha"] == sha
    assert facts["required_check_conclusions"] == {"ruff": "failure", MAC: "pending"}
    assert facts["macos_covered_by"] is None and facts["macos_exact_sha"] is False
    assert facts["terminal_at"] > receipt["updated_at"] + keep
    second.write_text(json.dumps({**facts, "terminal_at": time.time() - keep - 60}))
    target.write_text(json.dumps({**receipt, "updated_at": time.time()}))
    assert gate.run("status")[0] == 0
    assert not second.exists() and target.exists()
    assert gate.run("status")[0] == 0
    assert not second.exists() and first.read_bytes() == before


@pytest.mark.parametrize("location", ["wrong-name", "wrong-sha", "symlink"])
def test_unexpected_receipt_path_cannot_settle_or_claim_an_admission(gate: Harness, location: str) -> None:
    head = gate.repo.pull(12, {"b.txt": "b"})
    gate.set("GET pulls/12", pr_reply(head))
    sha, key = merge_sha(TRAIN), "a" * 32
    path = admission_path(gate, key)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema_version": 1, "admission_key": key, "pr": 12,
                                "reviewed_head": head, "state": "active"}))
    receipt_dir = path.parent.parent
    source = receipt_dir / (f"{'f' * 40}.json" if location == "wrong-sha" else "unexpected.json")
    source.write_text(json.dumps({
        "schema_version": 1, "pr": TRAIN, "head": "e" * 40, "state": "green", "merge_sha": sha,
        "members": [{"pr": 12, "head": head, "admission_key": key}], "updated_at": time.time(),
        "admission_terminal": {"state": "green", "required_check_conclusions": {}, "macos_covered_by": sha},
    }))
    if location == "symlink":
        (receipt_dir / f"{sha}.json").symlink_to(source)
    (gate.state / "outcome-12.json").write_text(json.dumps({"code": 0, "head": head, "train_pr": TRAIN,
                                                          "train_head": "e" * 40}))
    code, output = gate.run("run", "12", "--head", head)
    assert code == 0, output
    assert [argv[2] for argv in gate.merges()] == ["12"]
    assert json.loads(path.read_text())["state"] == "abandoned"
    assert gate.receipt(merge_sha(12))["admission_key"] != key


def test_first_red_facts_keep_the_later_macos_sha_after_exact_green_rerun(gate: Harness) -> None:
    sha = land(gate, 12)
    later = land(gate, 13)
    reviewed = git(gate.repo.origin, "rev-parse", f"{sha}^2")
    key = "a" * 32
    path = admission_path(gate, key)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema_version": 1, "pr": 12, "admission_key": key,
                                "reviewed_head": reviewed, "state": "active"}))
    put_receipt(gate, sha, "verifying", 12)
    (path.parent.parent / f"{sha}.json").write_text(json.dumps({
        **gate.receipt(sha), "schema_version": 1, "admission_key": key, "head": reviewed, "merge_sha": sha,
    }))
    red = runs_reply(*[(n, "completed", "success" if n != "ruff" else "failure") for n in [*REQUIRED, PY312]])
    covering = ci("success")
    covering["body"]["check_runs"][-1]["head_sha"] = later
    gate.set(f"GET commits/{sha}/check-runs", red)
    gate.set(f"GET commits/{later}/check-runs", covering)
    code, output = gate.run("verify", sha)
    assert code == 6, output
    first = path.read_bytes()
    facts = json.loads(first)
    assert facts["state"] == "red" and facts["required_check_conclusions"]["ruff"] == "failure"
    assert facts["macos_covered_by"] == later and facts["macos_exact_sha"] is False
    green = ci("success")
    for check in green["body"]["check_runs"]:
        check.update(head_sha=sha, id=check["id"] + 100)
    gate.set(f"GET commits/{sha}/check-runs", green)
    code, output = gate.run("verify", sha)
    assert code == 0 and gate.receipt(sha)["state"] == "green", output
    assert path.read_bytes() == first
