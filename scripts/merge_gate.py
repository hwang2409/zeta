#!/usr/bin/env python3
"""Fail-closed merge gate for protected main: one merge at a time per clone.

usage:
  merge_gate.py run <pr> [--lane <lane>] [--head <sha>] [--macos-head <sha>] [--deadline-min 50]
  merge_gate.py status
  merge_gate.py leave <pr>
  merge_gate.py take <pr> <lane> | renew <pr> | release <pr>

`run` waits in a FIFO queue, takes the merge lock, brings the PR up to date
with main, waits for the required checks (and macOS when the PR has the
`macos` label), verifies everything again, and merges with
`gh pr merge --merge --match-head-commit`. Ownership is a kernel flock on an
open file: a killed process frees it, and nothing takes over a live holder.

exit codes: 0 merged; 1 refused (check failed, head moved, base moved,
ownership lost, github 4xx); 2 usage, duplicate run, or environment;
3 requeue (deadline, macOS not ready, left the queue, github unreachable:
no parseable reply or a 5xx; nothing merges); 4 update-branch hit a
conflict that needs a merge by hand; 128+N stopped by signal N (0 when the
merge call had already returned success).
A cancelled required run is rerun at most twice, but a whole-run cancel leaves
the aggregate checks skipped, which is a failure: exit 1 (fail-closed).

Transition interface for the old shell callers (merge-lock.sh take/renew/
release/leave/status, same wording and exit codes): `take` is non-blocking
and polled. It starts one detached `hold` process per PR that waits in the
same queue and holds the same merge lock as `run`; `take` prints "taken by
#<pr> (<lane>)" (exit 0) or "held by ..."/"lock free, but ..." with "you are
#<k> in the queue; retry" (exit 1). A hold gives up by itself when no `take`
refreshes it for --queue-grace-seconds while queued, or no `take`/`renew` for
--hold-seconds while holding; `release` or SIGTERM ends it, a kill frees it.
`run <pr>` takes over the hold of the same PR inside one state.lock section:
the queue place, or the head of the queue when the hold owns the lock, so no
other waiter can take the lock in between. `release` never stops a `run`.
Standard library only, so it runs without the zeta install.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

REFUSED, USAGE, REQUEUE, NEEDS_MERGE = 1, 2, 3, 4
MACOS_LABEL = "macos"
MACOS_CHECK = "pytest (macos-latest)"
REPO = "repos/{owner}/{repo}"
MAX_DEADLINE_SECONDS = 3600
MAX_CANCELLED_RERUNS = 2
HEAD_MOVE_POLLS = 5
MERGE_RESERVE_SECONDS = 90  # time left needed to start the final checks and the merge call
LOCK_RETRY_SECONDS = 0.05
STOP_SECONDS = 30.0  # bound for a hold to start or to stop after SIGTERM
HOLD_INTERVALS = ("poll_seconds", "queue_grace_seconds", "hold_seconds")  # take passes them to its hold


class GateExit(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def say(message: str) -> None:
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} merge-gate: {message}", flush=True)


def try_flock(path: Path) -> int | None:
    """Return an fd holding an exclusive flock on path, or None when another holder has it."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


class State:
    """Files under the state dir. Ownership lives only in flocks; the json files are fairness and display."""

    def __init__(self, root: Path, sleep) -> None:
        self.root = root
        self.sleep = sleep
        root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / name

    def pr_lock(self, pr: int) -> Path:
        return self.path(f"pr-{pr}.lock")

    def pr_holder(self, pr: int) -> Path:
        """The pid of the process that holds pr's lock, written under state.lock by whoever took it."""
        return self.path(f"pr-{pr}.pid")

    def refreshed(self, pr: int) -> Path:
        """Its mtime is the last take or renew of pr: the idle clock of the pr's hold."""
        return self.path(f"hold-{pr}.seen")

    @contextlib.contextmanager
    def locked(self):
        fd = os.open(self.path("state.lock"), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            # non-blocking with deadline-bound retries: a stopped holder cannot block us past the deadline
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.sleep(LOCK_RETRY_SECONDS)
            yield
        finally:
            os.close(fd)

    def _read(self, name: str, valid) -> object | None:
        path = self.path(name)
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            data = None
        if data is not None and valid(data):
            return data
        corrupt = path.with_name(f"{name}.corrupt-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        os.replace(path, corrupt)
        say(f"warning: malformed {name} moved to {corrupt.name}; continuing without it")
        return None

    def _write(self, name: str, data: object) -> None:
        tmp = self.path(f".{name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path(name))

    def queue(self) -> list[dict]:
        def valid(data):
            return isinstance(data, list) and all(
                isinstance(e, dict) and isinstance(e.get("pr"), int) and isinstance(e.get("seen_at"), (int, float))
                for e in data
            )

        return self._read("queue.json", valid) or []

    def write_queue(self, queue: list[dict]) -> None:
        self._write("queue.json", queue)

    def owner(self) -> dict | None:
        return self._read("owner.json", lambda data: isinstance(data, dict))

    def write_owner(self, owner: dict) -> None:
        self._write("owner.json", owner)

    def lock_owner(self) -> dict | None:
        """The holder's owner record, or None when the merge lock is free; owner.json outlives its holder.
        Call under state.lock: the lock is only taken there, so a held lock always has its record written."""
        fd = try_flock(self.path("merge.lock"))
        if fd is not None:
            os.close(fd)
            return None
        return self.owner() or {}

    def live(self, pr: int) -> bool:
        """True when a run for pr holds its pr lock. Call under state.lock so it cannot race a new run."""
        fd = try_flock(self.pr_lock(pr))
        if fd is None:
            return True
        os.close(fd)
        return False


def parse_response(text: str) -> tuple[int, dict, object]:
    """Split `gh api --include` output into status, lowercased headers, and json body."""
    head, _, body = text.replace("\r\n", "\n").partition("\n\n")
    lines = head.split("\n")
    match = re.match(r"HTTP/\S+ (\d{3})", lines[0])
    status = int(match.group(1)) if match else 0
    headers = {}
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    try:
        parsed = json.loads(body) if body.strip() else None
    except ValueError:
        parsed = None
    return status, headers, parsed


def is_rate_limited(status: int, headers: dict, body: object) -> bool:
    """Only a real 429, or a 403 that GitHub marks as a rate limit; never a body that merely contains "403"."""
    if status == 429:
        return True
    if status != 403:
        return False
    message = body.get("message", "") if isinstance(body, dict) else ""
    return (
        headers.get("x-ratelimit-remaining") == "0"
        or "retry-after" in headers
        or "rate limit" in str(message).lower()
    )


class Gate:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.pr = getattr(args, "pr", None)
        self.deadline = time.monotonic() + getattr(args, "deadline_min", 50) * 60
        self.state = State(args.state_dir, self.sleep)
        self.nonce = secrets.token_hex(16)
        self.merge_fd: int | None = None
        self.merge_started = False
        self.merged = False

    # time

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def sleep(self, seconds: float) -> None:
        if self.remaining() <= seconds:
            raise GateExit(REQUEUE, "deadline reached; re-run to keep the queue place")
        time.sleep(seconds)

    # commands

    def command(self, args: list[str]) -> subprocess.CompletedProcess:
        timeout = max(1.0, min(300.0, self.remaining()))
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError as error:
            raise GateExit(USAGE, f"{args[0]} not found") from error
        except subprocess.TimeoutExpired as error:
            raise GateExit(REQUEUE, f"{' '.join(args[:3])} timed out") from error

    def git(self, *args: str) -> tuple[int, str]:
        proc = self.command(["git", *args])
        return proc.returncode, proc.stdout.strip()

    def is_ancestor(self, older: str, newer: str) -> bool:
        code, _ = self.git("merge-base", "--is-ancestor", older, newer)
        if code not in (0, 1):
            raise GateExit(REFUSED, f"git cannot compare {older} and {newer}")
        return code == 0

    def fetch(self) -> None:
        code, _ = self.git(
            "fetch", "-q", "origin", "+refs/heads/main:refs/remotes/origin/main", f"refs/pull/{self.pr}/head"
        )
        if code:
            raise GateExit(REFUSED, "git fetch origin failed")

    def api(self, path: str, method: str = "GET", fields: tuple[str, ...] = ()) -> tuple[int, object]:
        args = ["gh", "api", "--include", "-X", method, f"{REPO}/{path}"]
        for field in fields:
            args += ["-f", field]
        while True:
            status, headers, body = parse_response(self.command(args).stdout)
            if status == 0 or status >= 500:
                raise GateExit(REQUEUE, f"github {method} {path} transient error: HTTP {status}; re-run")
            if not is_rate_limited(status, headers, body):
                return status, body
            say(f"github rate limit (HTTP {status}); next call in {self.args.rate_limit_seconds:g}s")
            self.sleep(self.args.rate_limit_seconds)

    def get(self, path: str) -> dict:
        status, body = self.api(path)
        if status != 200 or not isinstance(body, dict):
            raise GateExit(REFUSED, f"github GET {path}: HTTP {status}")
        return body

    def read_pr(self) -> dict:
        pr = self.get(f"pulls/{self.pr}")
        if not isinstance(pr.get("head"), dict) or not isinstance(pr["head"].get("sha"), str):
            raise GateExit(REFUSED, "unexpected pull request shape")
        return pr

    def check_runs(self, sha: str) -> dict[str, dict]:
        runs = self.get(f"commits/{sha}/check-runs?per_page=100").get("check_runs")
        if not isinstance(runs, list):
            raise GateExit(REFUSED, "unexpected check-runs shape")
        latest: dict[str, dict] = {}
        for run in runs:
            name = run.get("name")
            # ci.yml and duplicate label events add skipped macOS runs; a skipped run is never a macOS result
            if name == MACOS_CHECK and run.get("conclusion") == "skipped":
                continue
            if name not in latest or run.get("id", 0) > latest[name].get("id", 0):
                latest[name] = run
        return latest

    # merge lock

    def try_take(self) -> bool:
        fd = try_flock(self.state.path("merge.lock"))
        if fd is None:
            return False
        self.merge_fd = fd
        self.state.write_owner(
            {
                "pr": self.pr,
                "kind": self.args.command,
                "lane": self.args.lane,
                "head": getattr(self.args, "head", None),
                "pid": os.getpid(),
                "nonce": self.nonce,
                "inode_of_merge_lock": os.fstat(fd).st_ino,
                "taken_at": time.time(),
            }
        )
        return True

    def self_check(self) -> None:
        try:
            inode = os.stat(self.state.path("merge.lock")).st_ino
        except FileNotFoundError:
            inode = None
        owner = self.state.owner()
        if inode != os.fstat(self.merge_fd).st_ino or not owner or owner.get("nonce") != self.nonce:
            raise GateExit(REFUSED, "merge lock ownership lost (lock file or owner.json replaced)")

    def release(self) -> None:
        if self.merge_fd is not None:
            os.close(self.merge_fd)
            self.merge_fd = None
            say(f"#{self.pr} released the merge lock")


def outcome(run: dict | None) -> str:
    if run is None:
        return "missing"
    if run.get("status") != "completed":
        return "pending"
    if run.get("conclusion") == "success":
        return "success"
    return "cancelled" if run.get("conclusion") == "cancelled" else "failure"


# run steps


def macos_precondition(gate: Gate, pr: dict) -> str | None:
    """Return a head with green macOS when the PR needs macOS. Runs before the queue, so it never holds the lock."""
    labels = {label.get("name") for label in pr.get("labels", []) if isinstance(label, dict)}
    if MACOS_LABEL not in labels:
        return None
    for head in dict.fromkeys(h for h in (pr["head"]["sha"], gate.args.macos_head) if h):
        if outcome(gate.check_runs(head).get(MACOS_CHECK)) == "success":
            say(f"macOS green on {head[:12]}")
            return head
    raise GateExit(REQUEUE, "macOS not green on a head with all PR changes")


def join_queue(gate: Gate) -> None:
    queue = gate.state.queue()
    now = time.time()
    entry = next((e for e in queue if e["pr"] == gate.pr), None)
    if entry is None:
        entry = {"pr": gate.pr, "lane": gate.args.lane, "joined_at": now}
        queue.append(entry)
    entry["seen_at"] = now
    if gate.args.command == "hold":
        entry["hold_pid"] = os.getpid()
    gate.state.write_queue(queue)


def turn_once(gate: Gate) -> str | None:
    """One locked queue step. Return None after taking the lock, else a waiting message."""
    queue = gate.state.queue()
    now = time.time()
    mine = next((e for e in queue if e["pr"] == gate.pr), None)
    if mine is None:
        raise GateExit(REQUEUE, f"#{gate.pr} left the queue")
    if gate.args.command == "hold" and mine.get("hold_pid") != os.getpid():
        raise GateExit(REQUEUE, f"a run for #{gate.pr} took over the queue place")
    mine["seen_at"] = now
    queue = [
        e for e in queue
        if e is mine or gate.state.live(e["pr"]) or now - e["seen_at"] <= gate.args.queue_grace_seconds
    ]
    if queue[0] is mine and gate.try_take():
        queue.remove(mine)
        gate.state.write_queue(queue)
        return None
    gate.state.write_queue(queue)
    owner = gate.state.lock_owner()
    holder = "lock free" if owner is None else f"lock owner #{owner.get('pr', '?')}"
    return f"#{gate.pr} is #{queue.index(mine) + 1} in the queue; {holder}"


def wait_turn(gate: Gate) -> None:
    last = None
    while True:
        with gate.state.locked():
            waiting = turn_once(gate)
        if waiting is None:
            say(f"#{gate.pr} took the merge lock")
            return
        if waiting != last:
            say(waiting)
            last = waiting
        gate.sleep(gate.args.poll_seconds)


def bring_up_to_date(gate: Gate, head: str) -> str:
    gate.fetch()
    if gate.is_ancestor("origin/main", head):
        return head
    say(f"{head[:12]} is behind main; updating the branch")
    status, body = gate.api(f"pulls/{gate.pr}/update-branch", "PUT", (f"expected_head_sha={head}",))
    message = str(body.get("message", "")) if isinstance(body, dict) else ""
    if status == 422 and "conflict" in message.lower():
        raise GateExit(NEEDS_MERGE, f"update-branch conflict: {message}; merge main into the branch by hand")
    if status != 202:
        raise GateExit(REFUSED, f"update-branch refused: HTTP {status} {message}")
    for _ in range(HEAD_MOVE_POLLS):
        gate.sleep(gate.args.github_poll_seconds)
        new = gate.read_pr()["head"]["sha"]
        if new != head:
            gate.fetch()
            if not gate.is_ancestor("origin/main", new):
                raise GateExit(REFUSED, f"updated head {new[:12]} is still behind main")
            say(f"head moved to {new[:12]}")
            return new
    raise GateExit(REFUSED, "head did not move after update-branch")


def macos_covers(gate: Gate, mac_head: str, head: str) -> bool:
    """True when head is mac_head plus main merges only, and main since then touches no PR file."""
    if mac_head == head:
        return True
    code, _ = gate.git("merge-base", "--is-ancestor", mac_head, head)
    extra_code, extra = gate.git("rev-list", "--no-merges", f"{mac_head}..{head}", "^origin/main")
    base_code, mac_base = gate.git("merge-base", mac_head, "origin/main")
    pr_base_code, pr_base = gate.git("merge-base", head, "origin/main")
    if code or extra_code or extra or base_code or pr_base_code:
        return False
    main_code, main_files = gate.git("diff", "--name-only", mac_base, "origin/main")
    pr_code, pr_files = gate.git("diff", "--name-only", pr_base, head)
    if main_code or pr_code:
        return False
    return not set(main_files.split()) & set(pr_files.split())


def wait_macos(gate: Gate, mac_head: str | None, head: str, taken: float) -> None:
    if mac_head is None:
        return
    if macos_covers(gate, mac_head, head):
        say(f"macOS green on {mac_head[:12]} covers {head[:12]}")
        return
    say(f"main since {mac_head[:12]} overlaps the PR; waiting for macOS on {head[:12]}")
    while True:
        state = outcome(gate.check_runs(head).get(MACOS_CHECK))
        if state == "success":
            return
        if state == "failure":  # cancelled is a superseded duplicate: keep waiting
            raise GateExit(REFUSED, f"{MACOS_CHECK} {state} on {head[:12]}")
        if time.monotonic() - taken >= gate.args.macos_wait_seconds:
            raise GateExit(REQUEUE, "macOS still queued; released the lock to requeue")
        gate.sleep(gate.args.github_poll_seconds)


def required_checks(gate: Gate) -> list[str]:
    contexts = gate.get("branches/main/protection/required_status_checks").get("contexts")
    if not isinstance(contexts, list) or not contexts or not all(isinstance(c, str) for c in contexts):
        raise GateExit(REFUSED, "cannot read the required checks of main")
    return contexts


def rerun_cancelled(gate: Gate, head: str, runs: list[dict], attempt: int) -> None:
    if attempt > MAX_CANCELLED_RERUNS:
        raise GateExit(REFUSED, f"required checks cancelled again after {MAX_CANCELLED_RERUNS} reruns")
    # a push cancels the old head's run; rerunning it would cancel the new head's CI in the same group
    moved = gate.read_pr()["head"]["sha"]
    if moved != head:
        raise GateExit(REFUSED, f"head moved to {moved[:12]} while waiting for checks")
    run_ids = set()
    for run in runs:
        match = re.search(r"/actions/runs/(\d+)", str(run.get("details_url", "")))
        if not match:
            raise GateExit(REFUSED, f"cannot find the workflow run of cancelled {run.get('name')}")
        run_ids.add(match.group(1))
    for run_id in sorted(run_ids):
        if gate.command(["gh", "run", "rerun", run_id]).returncode:
            raise GateExit(REFUSED, f"gh run rerun {run_id} failed")
    say(f"reran cancelled required checks ({attempt}/{MAX_CANCELLED_RERUNS})")


def classify(states: dict[str, str]) -> str:
    values = set(states.values())
    if "failure" in values:
        return "fail"
    if "cancelled" in values:
        return "rerun"
    return "done" if values == {"success"} else "wait"


def wait_required(gate: Gate, head: str, required: list[str]) -> None:
    reruns = 0
    while True:
        gate.self_check()
        runs = gate.check_runs(head)
        states = {name: outcome(runs.get(name)) for name in required}
        say(" ".join(f"{name}={state}" for name, state in states.items()))
        verdict = classify(states)
        if verdict == "done":
            return
        if verdict == "fail":
            failed = [name for name, state in states.items() if state == "failure"]
            raise GateExit(REFUSED, f"required check failed: {', '.join(failed)}")
        if verdict == "rerun":
            reruns += 1
            rerun_cancelled(gate, head, [runs[n] for n, s in states.items() if s == "cancelled"], reruns)
        gate.sleep(gate.args.github_poll_seconds)


def verify_and_merge(gate: Gate, head: str) -> None:
    """Every check right before the merge call, with no wait between them."""
    if gate.remaining() < MERGE_RESERVE_SECONDS:
        raise GateExit(REQUEUE, "too close to the deadline to merge; re-run to keep the queue place")
    gate.self_check()
    pr = gate.read_pr()
    if pr["head"]["sha"] != head or pr.get("state") != "open" or pr.get("draft"):
        raise GateExit(REFUSED, f"pull request changed before merge (head {pr['head']['sha'][:12]})")
    behind = gate.get(f"compare/main...{head}").get("behind_by")
    if behind != 0:
        raise GateExit(REFUSED, f"{head[:12]} is behind main by {behind}; re-run to update")
    gate.merge_started = True
    proc = gate.command(["gh", "pr", "merge", str(gate.pr), "--merge", "--match-head-commit", head])
    if proc.returncode:
        raise GateExit(REFUSED, f"gh pr merge refused: {proc.stderr.strip()}")
    gate.merged = True
    say(f"merged #{gate.pr} at head {head[:12]}")


def hold(gate: Gate, mac_head: str | None) -> None:
    taken = time.monotonic()
    head = gate.read_pr()["head"]["sha"]
    if gate.args.head and head != gate.args.head:
        raise GateExit(REFUSED, f"head moved to {head[:12]}, expected {gate.args.head[:12]}")
    head = bring_up_to_date(gate, head)
    wait_macos(gate, mac_head, head, taken)
    wait_required(gate, head, required_checks(gate))
    verify_and_merge(gate, head)


def merged_sha(pr: dict) -> str | None:
    return pr.get("merge_commit_sha") if pr.get("merged") else None


def own_pr_lock(gate: Gate, pid: int) -> None:
    """Under state.lock, right after pid took the pr lock: record it and drop an earlier holder's queue pid."""
    gate.state.pr_holder(gate.pr).write_text(str(pid))
    queue = gate.state.queue()
    stale = [e for e in queue if e["pr"] == gate.pr and e.get("hold_pid", pid) != pid]
    for entry in stale:
        del entry["hold_pid"]
    if stale:
        gate.state.write_queue(queue)


def stop_hold(gate: Gate, pid: int) -> bool:
    """Under state.lock: SIGTERM pid only when it is proven to hold the pr lock now, never a reused pid."""
    path = gate.state.pr_holder(gate.pr)
    try:
        proven = int(path.read_text()) == pid and gate.state.live(gate.pr)
    except (FileNotFoundError, ValueError):
        proven = False
    if proven:
        path.unlink()  # the next holder records itself
        with contextlib.suppress(ProcessLookupError):  # already gone: its locks are free
            os.kill(pid, signal.SIGTERM)
    return proven


def wait_pr_lock(gate: Gate, pid: int) -> int:
    """Return the pr lock once the stopped hold pid has exited."""
    end = time.monotonic() + STOP_SECONDS
    while (fd := try_flock(gate.state.pr_lock(gate.pr))) is None:
        if time.monotonic() > end:
            raise GateExit(REFUSED, f"hold pid {pid} of #{gate.pr} did not stop")
        time.sleep(LOCK_RETRY_SECONDS)
    return fd


def take_over_hold(gate: Gate) -> int | None:
    """Under state.lock: give this run the place of the live hold of its PR and stop it; None if there is none.
    A hold that owns the merge lock hands over the head of the queue, so no other waiter can take the lock."""
    queue = gate.state.queue()
    now = time.time()
    entry = next((e for e in queue if e["pr"] == gate.pr), None)
    owner = gate.state.lock_owner()
    if owner and owner.get("pr") == gate.pr and owner.get("kind") == "hold" and isinstance(owner.get("pid"), int):
        pid, lane = owner["pid"], owner.get("lane")
        queue = [e for e in queue if e is not entry]
        queue.insert(0, {"pr": gate.pr, "lane": gate.args.lane or lane, "joined_at": now, "seen_at": now})
    elif entry and isinstance(entry.get("hold_pid"), int):
        pid, lane = entry.pop("hold_pid"), entry.get("lane")
        entry["seen_at"] = now
    else:
        return None
    if not stop_hold(gate, pid):
        return None
    gate.args.lane = gate.args.lane or lane
    gate.state.write_queue(queue)
    return pid


def claim(gate: Gate) -> int:
    """Take the pr lock: a run for one PR at a time, which replaces a hold of that PR."""
    with gate.state.locked():
        fd = try_flock(gate.state.pr_lock(gate.pr))
        if fd is not None:
            own_pr_lock(gate, os.getpid())
            return fd
        pid = take_over_hold(gate)
    if pid is None:
        raise GateExit(USAGE, f"duplicate: another run for #{gate.pr} is live")
    say(f"#{gate.pr} took over its hold (pid {pid})")
    fd = wait_pr_lock(gate, pid)
    with gate.state.locked():
        own_pr_lock(gate, os.getpid())
    return fd


def run(gate: Gate) -> int:
    pr = gate.read_pr()
    if merged_sha(pr):
        say(f"#{gate.pr} already merged as {merged_sha(pr)}")
        return 0
    # before claim: a refused run must not take over a hold and then leave its place
    mac_head = macos_precondition(gate, pr)
    pr_fd = claim(gate)
    gate.args.lane = gate.args.lane or "unknown"
    try:
        with gate.state.locked():
            join_queue(gate)
        wait_turn(gate)
        try:
            hold(gate, mac_head)
        finally:
            gate.release()
        if gate.remaining() < gate.args.github_poll_seconds + 30:
            say("merged; merge commit read skipped near the deadline")
            return 0
        time.sleep(gate.args.github_poll_seconds)  # shared api budget: one PR read a poll after the merge
        try:
            say(f"merge commit {merged_sha(gate.read_pr())}")
        except GateExit as error:
            say(f"merged; cannot read the merge commit yet: {error}")
        return 0
    finally:
        os.close(pr_fd)


def status(gate: Gate) -> int:
    with gate.state.locked():
        owner = gate.state.lock_owner()
        if owner is None:
            print("held: free")
        else:
            print(f"held: {owner.get('pr', '?')} {owner.get('lane', '?')} {int(owner.get('taken_at', 0))}")
        print("queue:")
        now = time.time()
        for index, entry in enumerate(gate.state.queue(), 1):
            liveness = "live" if gate.state.live(entry["pr"]) else "dead"
            print(f"{index}. #{entry['pr']} ({entry.get('lane', '?')}) {liveness}, seen {now - entry['seen_at']:.0f}s ago")
        if owner is not None:
            print(f"owner: {owner.get('kind', 'run')} pid {owner.get('pid', '?')}")
    return 0


def leave(gate: Gate) -> int:
    with gate.state.locked():
        queue = gate.state.queue()
        entry = next((e for e in queue if e["pr"] == gate.pr), None)
        gate.state.write_queue([e for e in queue if e is not entry])
        pid = entry.get("hold_pid") if entry else None
        stopped = isinstance(pid, int) and stop_hold(gate, pid)
    if stopped:
        os.close(wait_pr_lock(gate, pid))
    say(f"#{gate.pr} left the queue")
    return 0


def not_held(gate: Gate, owner: dict | None) -> int:
    print(f"not held by #{gate.pr} (owner #{owner.get('pr', '?') if owner is not None else 'none'})")
    return REFUSED


def renew(gate: Gate) -> int:
    with gate.state.locked():
        owner = gate.state.lock_owner()
        if owner is None or owner.get("pr") != gate.pr:
            return not_held(gate, owner)
        if owner.get("kind") == "hold":
            gate.state.refreshed(gate.pr).touch()
    return 0


def release(gate: Gate) -> int:
    with gate.state.locked():
        owner = gate.state.lock_owner()
        if owner is None or owner.get("pr") != gate.pr:
            return not_held(gate, owner)
        pid = owner.get("pid")
        if owner.get("kind") != "hold" or not isinstance(pid, int):
            print(f"#{gate.pr} is held by its merge run (pid {pid}); the run releases the lock itself")
            return REFUSED
        if not stop_hold(gate, pid):
            print(f"#{gate.pr} hold pid {pid} does not hold the pr lock; not stopped")
            return REFUSED
    os.close(wait_pr_lock(gate, pid))
    print(f"released #{gate.pr}")
    return 0


def interval_flags(args: argparse.Namespace) -> list[str]:
    return [f"--{name.replace('_', '-')}={getattr(args, name)}" for name in HOLD_INTERVALS]


def start_hold(gate: Gate, pr_fd: int) -> subprocess.Popen:
    """A detached hold for the PR; it inherits the pr lock, so a second take cannot start a second hold."""
    command = [
        sys.executable, os.path.abspath(__file__), "--state-dir", str(gate.state.root.absolute()),
        "hold", str(gate.pr), "--lane", gate.args.lane, "--pr-fd", str(pr_fd), *interval_flags(gate.args),
    ]
    with open(gate.state.path(f"hold-{gate.pr}.log"), "a") as log:
        return subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            pass_fds=(pr_fd,), start_new_session=True,
        )


def wait_hold_started(gate: Gate, proc: subprocess.Popen) -> None:
    end = time.monotonic() + STOP_SECONDS
    while True:
        with gate.state.locked():
            owner = gate.state.lock_owner()
            if (owner and owner.get("pid") == proc.pid) or any(
                e.get("hold_pid") == proc.pid for e in gate.state.queue()
            ):
                return
        if proc.poll() is not None or time.monotonic() > end:
            raise GateExit(USAGE, f"hold for #{gate.pr} did not start; see hold-{gate.pr}.log")
        time.sleep(LOCK_RETRY_SECONDS)


def take_report(gate: Gate) -> tuple[int, str]:
    owner = gate.state.lock_owner()
    if owner is not None and owner.get("pr") == gate.pr:
        return 0, f"taken by #{gate.pr} ({owner.get('lane', '?')})"
    queue = gate.state.queue()
    place = next((i for i, e in enumerate(queue, 1) if e["pr"] == gate.pr), None)
    if place is None:
        return REFUSED, f"#{gate.pr} is not in the queue; retry"
    if owner is not None:
        age = time.time() - owner.get("taken_at", time.time())
        return REFUSED, (
            f"held by #{owner.get('pr', '?')} ({owner.get('lane', '?')}) for {age:.0f}s; "
            f"you are #{place} in the queue; retry"
        )
    first = "" if place == 1 else f", but #{queue[0]['pr']} is first"  # first: its hold takes it on its next poll
    return REFUSED, f"lock free{first}; you are #{place} in the queue; retry"


def take(gate: Gate) -> int:
    with gate.state.locked():
        gate.state.refreshed(gate.pr).touch()
        pr_fd = try_flock(gate.state.pr_lock(gate.pr))
        proc = None
        if pr_fd is not None:  # no hold or run for this PR yet
            try:
                proc = start_hold(gate, pr_fd)
                own_pr_lock(gate, proc.pid)
            finally:
                os.close(pr_fd)
    if proc is not None:
        wait_hold_started(gate, proc)
    with gate.state.locked():
        code, message = take_report(gate)
    print(message)
    return code


def keep_hold(gate: Gate) -> int:
    """The process behind `take`: wait in the queue, take the merge lock, keep it until released or idle."""
    gate.deadline = math.inf  # bounded by idle expiry instead
    refreshed = gate.state.refreshed(gate.pr)

    def idle() -> float:
        try:
            return time.time() - refreshed.stat().st_mtime
        except FileNotFoundError:
            return math.inf

    with gate.state.locked():
        join_queue(gate)
        waiting = turn_once(gate)
    while waiting is not None:
        gate.sleep(gate.args.poll_seconds)
        with gate.state.locked():
            if idle() > gate.args.queue_grace_seconds:
                gate.state.write_queue([e for e in gate.state.queue() if e["pr"] != gate.pr])
                say(f"#{gate.pr} not refreshed by take; left the queue")
                return 0
            waiting = turn_once(gate)
    say(f"#{gate.pr} took the merge lock")
    while idle() <= gate.args.hold_seconds:
        gate.sleep(gate.args.poll_seconds)
        gate.self_check()
    say(f"#{gate.pr} not renewed")
    gate.release()
    return 0


def default_state_dir() -> Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if proc.returncode:
        raise GateExit(USAGE, "run merge_gate.py inside a checkout of the repository")
    return Path(proc.stdout.strip()) / "merge-gate"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="merge_gate.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-dir", type=Path, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="queue, verify, and merge one PR")
    run_parser.add_argument("pr", type=int)
    run_parser.add_argument("--lane", help="default: the lane of the PR's hold it takes over")
    run_parser.add_argument("--head", help="refuse unless the PR head is this sha")
    run_parser.add_argument("--macos-head", help="an earlier head with green macOS")
    run_parser.add_argument("--deadline-min", type=float, default=50.0)
    # test-only intervals; the defaults are the shared GitHub polling rules
    for flag, default in (
        ("--poll-seconds", 5.0),
        ("--github-poll-seconds", 60.0),
        ("--rate-limit-seconds", 300.0),
        ("--macos-wait-seconds", 900.0),
        ("--queue-grace-seconds", 900.0),
    ):
        run_parser.add_argument(flag, type=float, default=default, help=argparse.SUPPRESS)
    commands.add_parser("status", help="show the lock holder and the queue")
    for name, text in (
        ("leave", "drop a PR from the queue"),
        ("renew", "keep a held take alive"),
        ("release", "stop the hold of a PR that took the lock"),
    ):
        commands.add_parser(name, help=text).add_argument("pr", type=int)
    take_parser = commands.add_parser("take", help="non-blocking: queue a hold for the PR and report its state")
    take_parser.add_argument("pr", type=int)
    take_parser.add_argument("lane")
    hold_parser = commands.add_parser("hold", help=argparse.SUPPRESS)
    hold_parser.add_argument("pr", type=int)
    hold_parser.add_argument("--lane", required=True)
    hold_parser.add_argument("--pr-fd", type=int, required=True)
    for sub in (take_parser, hold_parser):
        # test-only; the defaults are the old merge-lock.sh windows
        for flag, default in (("--poll-seconds", 5.0), ("--queue-grace-seconds", 900.0), ("--hold-seconds", 2700.0)):
            sub.add_argument(flag, type=float, default=default, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "run" and not 0 < args.deadline_min * 60 < MAX_DEADLINE_SECONDS:
        parser.error(f"--deadline-min must be above 0 and below {MAX_DEADLINE_SECONDS // 60}")
    return args


def stop(signum: int, _frame: object) -> None:
    raise GateExit(128 + signum, f"stopped by signal {signum}")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        if args.state_dir is None:
            args.state_dir = default_state_dir()
        gate = Gate(args)
        if args.command in ("run", "hold"):
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
        commands = {"run": run, "hold": keep_hold, "take": take, "renew": renew,
                    "release": release, "leave": leave, "status": status}
        return commands[args.command](gate)
    except GateExit as error:
        if error.code > 128:
            if gate.merged:
                say(f"{error} after the merge call succeeded; merged")
                return 0
            note = "merge may have landed; re-run to read the PR state" if gate.merge_started else "no merge started"
            error = GateExit(error.code, f"{error}; {note}")
        say(f"exit {error.code}: {error}")
        return error.code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
