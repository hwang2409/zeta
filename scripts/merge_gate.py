#!/usr/bin/env python3
"""Fail-closed merge gate for protected main: one merge at a time per clone.

usage:
  merge_gate.py run <pr> [--lane <lane>] [--head <sha>] [--macos-head <sha>] [--red-main-fix]
                     [--deadline-min 50] [--queue-max-min 180]
  merge_gate.py verify [<merge-sha>] [--deadline-min 50]
  merge_gate.py status
  merge_gate.py macos-cover <pr> <head>
  merge_gate.py leave <pr>
  merge_gate.py take <pr> <lane> | renew <pr> | release <pr>

`run` waits in a FIFO queue, takes the merge lock, brings the PR up to date
with main, waits for the required checks (and macOS when the PR has the
`macos` label), verifies everything again, and merges with
`gh pr merge --merge --match-head-commit`. Ownership is a kernel flock on an
open file: a killed process frees it, and nothing takes over a live holder.
If the updated head needs fresh macOS, `run` releases the merge lock and
keeps its place in the same queue. Other entries may pass it while it waits;
green makes it eligible for a solo turn at its original position, and a
macOS wait deadline removes it with an `abandoned` receipt.

Gate trains: the run that takes the merge lock (the captain) merges itself and
the ready `run --head` entries queued after it (at most MAX_TRAIN; a hold or a
run without --head never rides) as one PR, train/gate-<n>: a --no-ff merge of
each head onto origin/main made with git merge-tree and commit-tree, so no
checkout is touched. Ready: open at the queued head, required checks green on
it, not held by red main macOS; a labeled member also needs macos_covers to
accept the train head against its macOS-green head, else it stays queued for a
solo turn (the reason lands in its receipt). A member that needs a hand merge
exits 4; a second WRITER_EPOCH bumper stays queued. The captain waits for the
required checks and `merge resolution` on the train, re-reads every member,
merges the train PR, comments on each source PR and closes it. Members wait
for their keyed admission outcome and exit like the captain (0, 5, or 6). Any
failure before the merge fails closed: the train PR is closed, a member whose
head moved exits 1, every other member exits 3 with its queue place kept, and a
red train marks them all solo. No bisect yet.

Red-main fix: `run --red-main-fix` queues ahead of every entry that is not a
red-main fix (FIFO among fixes; the lock holder keeps the lock) and takes a
solo turn, never a train. The gate admits it only while main is red on macOS
or a required check and the PR changes a test file that red run failed, or a
src/zeta file that test file imports directly on origin/main; else it exits 7
before the queue, so a hold of the PR keeps its place (a caller must not
release it). The run admits it again when it takes the lock: a moved head or a
main no longer red in those files gives the lock back, and a re-run without
the flag does the same at once; the entry returns to its FIFO place by
joined_at with the reason in `priority_dropped`. The receipt records priority,
red_main, red_check, matched, and fix_head. A fix parks for fresh macOS like
any labeled PR; parked fixes do not block the queue. On resume the gate
rechecks admission on the head it parked; a demoted fix resumes solo in FIFO
order.

Every merge leaves a durable receipt under receipts/: `merging` is written
before the merge call, `verifying` (named by the merge sha) once the merge
commit is known, then `green` or `red` (with the failing check names) when
main's required checks, `pytest (macos-latest)`, and the main-only check
`pytest (ubuntu-latest)` (the Python 3.12 shards)
finish on that commit.

Receipt read contract (ZETA-629): JSON objects in `<git-common-dir>/merge-gate/receipts/`
(or `<state-dir>/receipts/` when overridden). Only `*.json` files are receipts.
`<pr>-<head>.json` holds `merging` or `abandoned`; `<merge-sha>.json` holds
`verifying`, `green` or `red`. A merge publishes the SHA-keyed receipt before
removing the `merging` one, so readers may briefly see both. Each file is
published by atomic replacement and terminal receipts expire after 14 days.

- `schema_version`: JSON integer 1. Missing means the original schema (also 1).
  The gate adds the field when it publishes, not when it reads an existing file.
- `pr`: JSON integer PR number. `head`: string, the full 40-character lowercase hex
  commit SHA of that PR (the final head when merging). `state`: string, one of
  `merging`, `abandoned`, `verifying`, `green`, `red`. `abandoned` does not record
  a completed merge. `green` and `red` are settled main results.
- `merge_sha`: full SHA string matching the filename stem in `verifying`, `green`
  and `red`. Absent in `merging` and `abandoned`.
- `macos_covered_by`: optional full SHA string. At the top level of a settled
  receipt it identifies a later main commit whose result covers `merge_sha`.
  Absent or JSON null means no covering SHA is recorded; that alone is not a
  macOS verdict. It is not a pre-merge macOS result.
- A train's top-level `pr` and `head` identify the train PR, not its source PRs.
  It also has `train` (branch-name string) and `members` (array of objects in train
  order). Each member has its own `pr` (integer) and `head` (full SHA string), plus
  optional `macos_covered_by` (the PR head used for pre-merge macOS coverage;
  absent or null means none recorded). Members inherit the outer merge SHA and
  state; they have no separate SHA-keyed receipts. Non-train receipts omit these
  train fields. Additional diagnostic fields may be present.

Coalesced main macOS: a merge commit with no macOS result of its own (missing or
cancelled before it ran) settles from the nearest later first-parent main commit
with a completed one (`macos_covered_by`); only a completed success is green. A
red macOS names every PR in its range (from the last commit with its own macOS
result, exclusive) in `suspects`, and until a later main commit has green macOS
`run` refuses PRs that change a test file the red job failed, unless the PR is
green on macOS itself. Every other check is the commit's own result, unless
its workflow (`CI`, or `CI py3.12` for `pytest (ubuntu-latest)`) never ran jobs
on the commit: no run 20 min after it landed, or every run ended
startup_failure, completed with no jobs, or sat queued with no jobs over 20 min.
Then the nearest later first-parent main commit with those checks all green
covers them (`checks_covered_by`); a red or missing later result never covers.
`run` has two clocks. --queue-max-min bounds its time without the merge lock (queued, or parked for macOS) and
pauses while it holds the lock; past it the run exits 3 before taking the lock, with the reason in an `abandoned`
receipt and its queue place kept for a re-run. --deadline-min (the lock-hold bound) restarts at each lock
acquisition and covers the update, checks, train, and merge (past it: exit 3, "lock-hold bound reached").
`run` releases the merge lock, hands its verifier lock to a detached worker, and waits for
its result until the verification deadline. The worker survives the caller exiting.
`verify` adopts one receipt (or every pending one), holding a flock per
receipt; it settles a `merging` receipt from the PR state first. Plain
`verify` skips and names a receipt that another live process owns.
`status` starts one bounded background recovery batch for unowned `verifying` receipts.
It does not wait for GitHub. A later status can retry after a five-minute cooldown;
its log is `verify-recovery.log` in the gate state directory. `verify` still handles
uncertain `merging` receipts. Both commands prune terminal receipts older than 14 days.

exit codes: 0 merged and main green (verify: every adopted receipt green);
1 refused (check failed, head moved, base moved, ownership lost, github 4xx);
2 usage, duplicate run or verifier, or environment;
3 requeue (deadline, macOS not ready, left the queue, github unreachable:
no parseable reply or a 5xx); 4 update-branch hit a conflict that needs a
merge by hand; 5 merged, main not verified yet (deadline, github error,
another verifier, or an unexpected error, named on stderr): re-run verify; 6 merged and main red (red wins: 6 even when
a deadline, github error, or signal stops the wait for other receipts);
7 --red-main-fix not admitted, before the queue: the PR's hold, if any, keeps
its place, so the caller must not release it;
128+N stopped by signal N (5 once merged). Exits 1, 3, and 128+N merge nothing unless the
message says the merge call had started: then it may have landed, and the
next run or verify settles its receipt from the PR state.
A cancelled required run is rerun at most twice before the merge, but a
whole-run cancel leaves the aggregate checks skipped, which is a failure:
exit 1 (fail-closed). On main a cancelled check is red; nothing is cancelled
there. One exception on both routes: a failed macOS run whose only unfinished
shards GitHub never ran (cancelled, no runner, no step, and GitHub's exact
annotation "The job was not acquired by Runner of type hosted even after
multiple attempts") gets those jobs rerun, once per run attempt, on every
attempt that again ends this way, until the gate deadline: a rerun the gate
could not poll for before its deadline is not made, and the receipt names why
(`macos_rerun_stopped`). A shard with a failed test, a timeout, or any other
cancel keeps the run red with no rerun. Each rerun is listed in the receipt
(`macos_reruns`: run, attempt, jobs, at). The deadline is the one of the
invocation that reruns: on main the verification deadline; on the PR route
(before the queue, or parked for fresh macOS) each run's own queue or macOS
wait bound, and every re-run gets a new one. Before the queue the PR run then
requeues (exit 3); parked, it keeps waiting with its queue place. A PR head's
reruns are listed in its `<pr>-<head>` receipt until the PR merges: the merge
receipt (each member of a gate train) then lists every rerun of the PR and
replaces those receipts. Main verification waits for the rerun's result.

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
PR macOS is green only when the shards of its run passed. The shards run the
platform subset (tests/support/platform_marks.py) plus every test file the PR
changes, not the full suite (ZETA-470); main runs the full macOS suite. The PR
workflow skips the shards on a head that `macos-cover` (exit 0) accepts, and the
gate settles that head by the same rule (`macos_cover`), never from the skipped run.
Standard library only, so it runs without the zeta install.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import fcntl
import fnmatch
import itertools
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

REFUSED, USAGE, REQUEUE, NEEDS_MERGE, PENDING, MAIN_RED, NOT_ADMITTED = 1, 2, 3, 4, 5, 6, 7
RECEIPT_SCHEMA_VERSION = 1
RECEIPT_STATES = ("merging", "verifying", "green", "red", "abandoned")
MACOS_LABEL = "macos"
MACOS_CHECK = "pytest (macos-latest)"
MACOS_SHARD_PREFIX = "pytest (macos-latest, shard "
SHARD_RED = ("failure", "timed_out")  # shard conclusions that are a test result: a failed test or a hang
# GitHub's exact annotation on a job no hosted runner took; a loose match would rerun other cancels
NOT_ACQUIRED = "The job was not acquired by Runner of type hosted even after multiple attempts"
# label of the self-hosted macOS runner (ZETA-583); ci-macos-fallback.yml cancels and reruns a run whose job waits on it
SELF_HOSTED_LABEL = "zeta-mini"
# Main-push-only aggregate (ci-py312.yml) of the Python 3.12 shards (ZETA-70).
# Not required, but a red one is the merging lane's.
MAIN_PY312_CHECK = "pytest (ubuntu-latest)"
MAIN_PY312_WORKFLOW = "CI py3.12"  # runs MAIN_PY312_CHECK; every other required check comes from MAIN_WORKFLOW
MAIN_WORKFLOW = "CI"
NO_RUN_SECONDS = 20 * 60  # a main commit's workflow with no run, or no jobs, this long never gives a result
MAIN_WALK = 20  # first-parent main commits one covering or suspect walk reads at most
# Files that shape the macOS test run itself: a main change to one needs a fresh macOS run (fnmatch: * spans /).
MACOS_ENV_FILES = (".github/*", "pyproject.toml", "uv.lock", ".python-version", "conftest.py", "*/conftest.py",
                   "tests/support/*", "scripts/smoke_old_home.py", "scripts/storage_format_compatibility.py")
REPO = "repos/{owner}/{repo}"
MAX_DEADLINE_SECONDS = 3600
MAX_CANCELLED_RERUNS = 2
HEAD_MOVE_POLLS = 5
MERGE_RESERVE_SECONDS = 90  # time left needed to start the final checks and the merge call
LOCK_RETRY_SECONDS = 0.05
QUEUE_GRACE_SECONDS = 900.0
STOP_SECONDS = 30.0  # bound for a hold to start or to stop after SIGTERM
HOLD_INTERVALS = ("poll_seconds", "queue_grace_seconds", "hold_seconds")  # take passes them to its hold
MAX_TRAIN = 6  # PRs one gate train merges at most
MERGE_RESOLUTION_CHECK = "merge resolution"  # not required on main; a gate train waits for it too
EPOCH_FILE = "src/zeta/storage_format.py"  # two PRs that each bump WRITER_EPOCH never share a train
EPOCH_LINE = re.compile(r"^WRITER_EPOCH: Final = (\d+)$", re.MULTILINE)
RECEIPT_KEEP_SECONDS = 14 * 86400
RECOVERY_COOLDOWN_SECONDS = 300
ADMISSION_SCHEMA_VERSION = 1
TERMINAL = ("green", "red", "abandoned")


class GateExit(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Deadline(GateExit):
    """A gate sleep would cross its deadline."""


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


def hex_key(value: object, length: int = 40) -> bool:
    return isinstance(value, str) and len(value) == length and re.fullmatch(r"[0-9a-f]+", value) is not None


def bindings(receipt: dict) -> list[dict]:
    return receipt.get("members") if isinstance(receipt.get("members"), list) else [receipt]


def keyed_receipt(path: str, receipt: dict) -> bool:
    """Only canonical, versioned locations can establish a keyed merge intent or landing."""
    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION or not hex_key(receipt.get("head")):
        return False
    members = bindings(receipt)
    if not members or not all(isinstance(m, dict) and type(m.get("pr")) is int
                              and hex_key(m.get("head")) and hex_key(m.get("admission_key"), 32) for m in members):
        return False
    if len({m["admission_key"] for m in members}) != len(members) or len({m["pr"] for m in members}) != len(members):
        return False
    if receipt["state"] == "merging":
        return path == f"{receipt['pr']}-{receipt['head']}"
    return receipt["state"] in ("verifying", "green", "red") and hex_key(path) and receipt.get("merge_sha") == path


def same_admission(a: dict, b: dict) -> bool:
    return bool(a.get("admission_key")) and (a["admission_key"], a["pr"]) == (b.get("admission_key"), b.get("pr"))


class State:
    """Files under the state dir. Ownership lives only in flocks; the json files are fairness and display."""

    def __init__(self, root: Path, sleep) -> None:
        self.root = root
        self.sleep = sleep
        receipts = root / "receipts"
        if receipts.is_symlink():
            raise GateExit(REFUSED, "unexpected receipts directory")
        receipts.mkdir(parents=True, exist_ok=True)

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
        corrupt = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        os.replace(path, corrupt)
        say(f"warning: malformed {name} moved to {corrupt.name}; continuing without it")
        return None

    def _write(self, name: str, data: object) -> None:
        target = self.path(name)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, target)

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

    def receipt(self, key: str) -> dict | None:
        if (not re.fullmatch(r"(?:[0-9]+-)?[0-9a-f]{40}", key) or self.path("receipts").is_symlink()
                or self.path(f"receipts/{key}.json").is_symlink()):
            return None
        return self._read(
            f"receipts/{key}.json",
            lambda data: isinstance(data, dict) and data.get("state") in RECEIPT_STATES and isinstance(data.get("pr"), int),
        )

    def receipts(self) -> dict[str, dict]:
        found = {path.stem: self.receipt(path.stem) for path in sorted(self.path("receipts").glob("*.json"))}
        return {key: receipt for key, receipt in found.items() if receipt}

    def write_receipt(self, key: str, receipt: dict) -> None:
        self._write(f"receipts/{key}.json", {
            **receipt, "schema_version": RECEIPT_SCHEMA_VERSION, "updated_at": time.time(),
        })

    def drop_receipt(self, key: str) -> None:
        self.path(f"receipts/{key}.json").unlink(missing_ok=True)

    def verifier_lock(self, sha: str) -> Path:
        return self.path(f"receipts/{sha}.lock")

    def outcome(self, pr: int) -> dict | None:
        """How a gate train settled pr: written by the train's captain for the member's waiting run, or its re-run."""
        return self._read(f"outcome-{pr}.json", lambda data: isinstance(data, dict) and isinstance(data.get("code"), int))

    # Admission transitions are serialized by state.lock. Canonical receipts are the
    # index of committed keys, not a second mutable PR-to-result pointer.
    def admission(self, key: object) -> dict | None:
        if not hex_key(key, 32):
            return None
        path = self.path(f"receipts/admissions/{key}.json")
        if path.parent.is_symlink() or path.parent.parent.is_symlink() or path.is_symlink():
            return None
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if (isinstance(record, dict) and record.get("schema_version") == ADMISSION_SCHEMA_VERSION
                and record.get("admission_key") == key and type(record.get("pr")) is int
                and record.get("state") in ("active", *TERMINAL)):
            return record
        return None

    def admissions(self):
        for path in self.path("receipts/admissions").glob("*.json"):
            if record := self.admission(path.stem):
                yield record

    def active(self, binding: dict) -> dict | None:
        record = self.admission(binding.get("admission_key"))
        return record if record and record["state"] == "active" and record["pr"] == binding["pr"] else None

    def write_admission(self, record: dict) -> None:
        self._write(f"receipts/admissions/{record['admission_key']}.json", record)

    def admit(self, entry: dict, reviewed: str | None) -> dict:
        key = secrets.token_hex(16)
        folder = self.path("receipts/admissions")
        if folder.is_symlink() or folder.parent.is_symlink():
            raise GateExit(REFUSED, "unexpected admissions directory")
        folder.mkdir(exist_ok=True)
        while os.path.lexists(folder / f"{key}.json"):
            key = secrets.token_hex(16)
        entry["admission_key"] = key
        record = {"schema_version": ADMISSION_SCHEMA_VERSION, "admission_key": key, "pr": entry["pr"],
                  "reviewed_head": reviewed, "state": "active"}
        self.write_admission(record)
        return record

    def observe(self, binding: dict, sha: str, states: dict[str, str]) -> None:
        if record := self.active(binding):
            fields = {"checks_sha": sha, "required_check_conclusions": states}
            if any(record.get(k) != v for k, v in fields.items()):
                self.write_admission({**record, **fields})

    def terminal(self, binding: dict, state: str, **facts: object) -> None:
        if record := self.active(binding):
            self.write_admission({"merge_sha": None, "macos_covered_by": None, "macos_exact_sha": False,
                                  "required_check_conclusions": {}, **record, **facts,
                                  "state": state, "terminal_at": time.time()})

    def intents(self):
        return ((path, receipt) for path, receipt in self.receipts().items() if keyed_receipt(path, receipt))

    def committed(self, *, key: str | None = None, pr: int | None = None) -> tuple[str, dict] | None:
        """Prefer the landed copy during promotion; never follow an arbitrary path from JSON."""
        matches = [(path, receipt) for path, receipt in self.intents()
                   if any((m["admission_key"] == key if key else m["pr"] == pr) and self.active(m)
                           for m in bindings(receipt))]
        return min(matches, key=lambda pair: pair[1]["state"] == "merging", default=None)

    def project(self, sha: str, receipt: dict) -> None:
        payload = receipt.get("admission_terminal")
        if not isinstance(payload, dict) or not keyed_receipt(sha, receipt) or receipt["state"] not in ("green", "red"):
            return
        state = payload.get("state")
        if state not in ("green", "red") or not isinstance(payload.get("required_check_conclusions"), dict):
            return
        cover = payload.get("macos_covered_by")
        for member in bindings(receipt):
            self.terminal(member, state, merge_sha=sha, checks_sha=sha,
                          required_check_conclusions=payload["required_check_conclusions"],
                          macos_covered_by=cover if hex_key(cover) else None, macos_exact_sha=cover == sha,
                          **({"train_pr": receipt["pr"]} if "members" in receipt else {}))

    def maintain_admissions(self, grace: float, *, joining: int | None = None) -> set[str]:
        now = time.time()
        queue = self.queue()
        live = {}
        kept = []
        committed = {m["admission_key"] for _, receipt in self.intents() for m in bindings(receipt)}
        for row in queue:
            pr = row["pr"]
            live[pr] = pr != joining and self.live(pr)
            key = row.get("admission_key")
            if ((isinstance(key, str) and key in committed and self.active(row)) or live[pr]
                    or (not row.get("macos_wait") and now - row["seen_at"] <= grace)):
                kept.append(row)
        waiting = {r.get("admission_key") for r in kept if self.active(r) and "hold_pid" not in r}
        for record in self.admissions():
            pr, key = record["pr"], record["admission_key"]
            if record["state"] != "active" or key in committed or key in waiting:
                continue
            if pr not in live:
                live[pr] = pr != joining and self.live(pr)
            if not live[pr]:
                self.terminal(record, "abandoned", reason="admission no longer has a live gate or queue place",
                              exit_code=REQUEUE)
        if kept != queue:
            self.write_queue(kept)
        return committed

    def next_train(self) -> int:
        """The number of a new gate train; call under state.lock."""
        counter = self.path("train-counter")
        try:
            number = int(counter.read_text()) + 1
        except (FileNotFoundError, ValueError):
            number = 1
        counter.write_text(str(number))
        return number

    def prune(self) -> None:
        """Drop old green and red receipts with their verifier lock (a live verifier keeps its receipt), and old
        train outcomes."""
        for path in self.root.glob("outcome-*.json"):
            if time.time() - path.stat().st_mtime > RECEIPT_KEEP_SECONDS:
                path.unlink(missing_ok=True)
        for key, receipt in self.receipts().items():
            if receipt["state"] not in TERMINAL:
                continue
            fd = try_flock(self.verifier_lock(key))
            if fd is None:
                continue
            try:
                receipt = self.receipt(key) or {}
                self.project(key, receipt)
                if receipt.get("state") in TERMINAL and time.time() - receipt.get("updated_at", 0) > RECEIPT_KEEP_SECONDS:
                    self.drop_receipt(key)
                    self.verifier_lock(key).unlink(missing_ok=True)
                    self.path(f"receipts/{key}.log").unlink(missing_ok=True)
            finally:
                os.close(fd)
        for record in self.admissions():
            at = record.get("terminal_at")
            if record["state"] in TERMINAL and isinstance(at, (int, float)) and time.time() - at > RECEIPT_KEEP_SECONDS:
                self.path(f"receipts/admissions/{record['admission_key']}.json").unlink(missing_ok=True)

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
        # two clocks for `run`: deadline bounds the time without the merge lock (--queue-max-min: queued, parked for
        # macOS), paused while it holds the lock; hold_deadline (--deadline-min) restarts at each lock
        # acquisition and covers the hold, then the main verification after a merge. Other commands: deadline only.
        bound = getattr(args, "queue_max_min", None) or getattr(args, "deadline_min", 50)
        self.deadline = time.monotonic() + bound * 60
        self.hold_deadline: float | None = None
        self.held_since = 0.0
        self.state = State(args.state_dir, self.sleep)
        self.admission_key: str | None = None
        self.nonce = secrets.token_hex(16)
        self.merge_fd: int | None = None
        self.merge_started = False
        self.merged = False
        self.times: dict[str, object] = {}  # queued_at, lock_at, and a solo reason of this turn, for the merge receipt
        self.entry: dict = {}  # this run's queue entry when it took the merge lock
        self.priority_ahead: set[int] = set()  # earlier parked fixes passed on this turn

    # time

    def remaining(self) -> float:
        return (self.deadline if self.hold_deadline is None else self.hold_deadline) - time.monotonic()

    def start_hold(self) -> None:
        """`run` took the merge lock: the lock-hold bound starts, and the clock without the lock pauses."""
        self.held_since = time.monotonic()
        self.hold_deadline = self.held_since + self.args.deadline_min * 60

    def sleep(self, seconds: float) -> None:
        if self.remaining() <= seconds:
            queued = self.args.command == "run" and not self.merged
            if self.hold_deadline is not None and self.merge_fd is not None:
                reached = f"lock-hold bound reached ({self.args.deadline_min:g} min since #{self.pr} took the merge lock)"
            elif queued and self.hold_deadline is None:
                reached = f"queue bound reached ({self.args.queue_max_min:g} min without the merge lock)"
            else:
                reached = "deadline reached"
            raise Deadline(REQUEUE, reached + ("; re-run to keep the queue place" if queued else ""))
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
        pull = [f"refs/pull/{self.pr}/head"] if self.pr else []
        code, _ = self.git("fetch", "-q", "origin", "+refs/heads/main:refs/remotes/origin/main", *pull)
        if code:
            raise GateExit(REFUSED, "git fetch origin failed")

    def api(self, path: str, method: str = "GET", fields: tuple[str, ...] = ()) -> tuple[int, object]:
        args = ["gh", "api", "--include", "-X", method, f"{REPO}/{path}"]
        for field in fields:
            args += ["-f", field]
        while True:
            proc = self.command(args)
            status, headers, body = parse_response(proc.stdout)
            if status == 0 or status >= 500:
                detail = f" ({proc.stderr.strip()})" if status == 0 and proc.stderr.strip() else ""
                raise GateExit(REQUEUE, f"github {method} {path} transient error: HTTP {status}{detail}; re-run")
            if not is_rate_limited(status, headers, body):
                return status, body
            say(f"github rate limit (HTTP {status}); next call in {self.args.rate_limit_seconds:g}s")
            self.sleep(self.args.rate_limit_seconds)

    def get(self, path: str) -> dict:
        status, body = self.api(path)
        if status != 200 or not isinstance(body, dict):
            raise GateExit(REFUSED, f"github GET {path}: HTTP {status}")
        return body

    def read_pr(self, number: int | None = None) -> dict:
        pr = self.get(f"pulls/{number or self.pr}")
        if not isinstance(pr.get("head"), dict) or not isinstance(pr["head"].get("sha"), str):
            raise GateExit(REFUSED, "unexpected pull request shape")
        return pr

    def check_run_list(self, sha: str) -> list[dict]:
        runs = self.get(f"commits/{sha}/check-runs?per_page=100").get("check_runs")
        if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
            raise GateExit(REFUSED, "unexpected check-runs shape")
        return runs

    def check_runs(self, sha: str) -> dict[str, dict]:
        latest: dict[str, dict] = {}
        for run in self.check_run_list(sha):
            name = run.get("name")
            # duplicate label events add skipped macOS runs; a skipped run is never a macOS result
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
                "admission_key": self.admission_key,
                "entry": self.entry,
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
        if self.hold_deadline is not None and not self.merged:  # the clock without the lock resumes
            self.deadline += time.monotonic() - self.held_since
            self.hold_deadline = None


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
    gate.fetch()
    for head in dict.fromkeys(h for h in (pr["head"]["sha"], gate.args.macos_head) if h):
        cover = macos_cover(gate, head)
        if cover:
            say(f"macOS green on {cover[:12]}" + (f" covers {head[:12]}" if cover != head else ""))
            return cover
        if head == pr["head"]["sha"]:
            pr_macos_verdict(gate, head, "macOS not green: a shard no runner took")
    raise GateExit(REQUEUE, "macOS not green on a head with all PR changes")


def pr_macos_verdict(gate: Gate, head: str, reason: str) -> str:
    """macos_verdict of the PR head's macOS check, acted on: for "rerun" the result of rerun_not_acquired, which
    lists the rerun in head's `<pr>-<head>` receipt, written abandoned for reason when it is new."""
    check = gate.check_runs(head).get(MACOS_CHECK)
    key = f"{gate.pr}-{head}"
    receipt = gate.state.receipt(key) or {"pr": gate.pr, "head": head, "lane": gate.args.lane}
    verdict, attempt = macos_verdict(gate, head, check, receipt)
    if verdict != "rerun":
        return verdict
    receipt |= {"state": "abandoned", "reason": reason}
    return rerun_not_acquired(gate, key, receipt, check, attempt)


def pr_macos_reruns(gate: Gate, pr: int) -> tuple[dict, list[str]]:
    """The macOS reruns the gate made for pr's heads, as merge receipt fields, and the `<pr>-<head>` receipts that
    listed them: the merge receipt replaces those once the PR merged."""
    listed = {key: receipt["macos_reruns"] for key, receipt in gate.state.receipts().items()
              if key.startswith(f"{pr}-") and receipt.get("macos_reruns")}
    reruns = sorted((rerun for each in listed.values() for rerun in each), key=lambda rerun: rerun.get("at", 0))
    return ({"macos_reruns": reruns} if reruns else {}), list(listed)


def macos_decision(run: dict | None, shards: list[dict] | None, at_tip: bool, reran: bool) -> str:
    """Decide a red or cancelled macOS check from facts already loaded: its run (status, run_attempt, conclusion),
    the shard jobs of the run's latest attempt (conclusion, not_acquired, fallback), whether its commit is the
    first-parent main tip (a PR head counts as the tip), and whether its receipt lists a rerun of this attempt.
    Rule order is fixed:
    0. run unreadable: "red" (never hide a test failure)
    1. run not completed: "wait" (the aggregate check finishes about 1 s before the run, or a rerun runs)
    2. a shard failed or timed out (a hang), or the jobs are unreadable: "red", always; never rerun, never
       "no result"
    3. every shard succeeded: "green" (a rerun's run is green before GitHub lists its new check)
    4. no shard failed, attempt 1, a shard is one ci-macos-fallback cancelled (it waited for the self-hosted
       runner): "wait" at the tip (the fallback reruns it, never the gate), "no result" below the tip
    5. no shard failed, one did not finish:
       a. every unfinished shard is one no runner took (any attempt), at the tip: "rerun"; "wait" once the
          receipt lists a rerun of this attempt. A rerun that again finds no runner is a new attempt, rerun
          again; the gate deadline bounds the loop (rerun_not_acquired)
       b. the same below the tip: "no result" (one macOS group: a later run replaces its rerun, and the later
          commit's run covers it)
       c. attempt >= 2, run cancelled: "no result" (a later push replaced the rerun)
       d. else "red no tests": red, but no test ran (another cancel); it holds no test file
    Only "red" and "green" are a macOS result that tests ran for."""
    if run is None:
        return "red"
    if run.get("status") != "completed":
        return "wait"
    if shards is None or any(job["conclusion"] in SHARD_RED for job in shards):
        return "red"
    if shards and all(job["conclusion"] == "success" for job in shards):
        return "green"
    if run.get("run_attempt") == 1 and any(job["fallback"] for job in shards):
        return "wait" if at_tip else "no result"
    if shards and all(job["conclusion"] == "success" or job["not_acquired"] for job in shards):
        return ("wait" if reran else "rerun") if at_tip else "no result"
    if run.get("run_attempt") != 1 and run.get("conclusion") == "cancelled":
        return "no result"
    return "red no tests"


def run_id(check: dict | None) -> str | None:
    match = re.search(r"/actions/runs/(\d+)", str((check or {}).get("details_url", "")))
    return match.group(1) if match else None


def macos_verdict(gate: Gate, sha: str, check: dict | None, receipt: dict | None = None) -> tuple[str, int | None]:
    """macos_decision for the macOS check of sha, and the run attempt it read (None when it read none): green,
    wait while pending or missing, else loads the facts of its run; receipt's `macos_reruns` tell whether this
    attempt was rerun. A cancelled check keeps only a "wait", "no result" or "green" decision (a fallback or a
    rerun in progress, which leave the cancelled check listed); else it is "red no tests". The caller fetched
    origin/main (the tip fact reads it)."""
    state = outcome(check)
    if state not in ("failure", "cancelled"):
        return {"success": "green", "pending": "wait", "missing": "wait"}[state], None
    run_number = run_id(check)
    run_status, run = gate.api(f"actions/runs/{run_number}") if run_number else (0, None)
    jobs = shard_jobs(gate, check)
    shards = [{"conclusion": job.get("conclusion"), "not_acquired": not_acquired(gate, job),
               "fallback": fallback(job)} for job in jobs] if jobs is not None else None
    run = run if run_status == 200 and isinstance(run, dict) else None
    attempt = run.get("run_attempt") if run else None
    reran = any((done.get("run"), done.get("attempt")) == (int(run_number) if run_number else None, attempt)
                for done in (receipt or {}).get("macos_reruns", []))
    verdict = macos_decision(run, shards, not later_main(gate, sha), reran)
    if state == "cancelled" and verdict not in ("wait", "no result", "green"):
        return "red no tests", attempt
    return verdict, attempt


def rerun_not_acquired(gate: Gate, key: str, receipt: dict, check: dict, attempt: int) -> str:
    """Rerun the failed jobs of check's run at attempt (macos_verdict said "rerun" and read attempt: only shards no
    runner took are unfinished) and list the rerun in receipt, written under key. "rerun" when gh accepted it,
    "failed" when gh refused it, "stopped" when the gate cannot poll before its deadline: the deadline bounds the
    reruns, and receipt names why until a later rerun or result replaces it."""
    run_number = run_id(check)
    where = f"run {run_number} attempt {attempt}"
    if gate.remaining() <= gate.args.github_poll_seconds:
        receipt["macos_rerun_stopped"] = f"deadline reached: no rerun of {where}"
        gate.state.write_receipt(key, receipt)
        say(f"macOS shard not acquired by a runner: {receipt['macos_rerun_stopped']}")
        return "stopped"
    jobs = [job.get("id") for job in shard_jobs(gate, check) or [] if not_acquired(gate, job)]
    if gate.command(["gh", "run", "rerun", str(run_number), "--failed"]).returncode:
        say(f"macOS shard not acquired by a runner: gh run rerun failed for {where}")
        return "failed"
    entry = {"run": int(run_number), "attempt": attempt, "jobs": jobs, "at": time.time()}
    receipt["macos_reruns"] = [*receipt.get("macos_reruns", []), entry]
    receipt.pop("macos_rerun_stopped", None)
    gate.state.write_receipt(key, receipt)
    say(f"macOS shard not acquired by a runner: reran jobs {', '.join(map(str, jobs))} of {where}")
    return "rerun"


def fallback(job: dict) -> bool:
    """ci-macos-fallback cancelled job: cancelled with no runner and no step, and it asked for the self-hosted runner."""
    return (job.get("conclusion") == "cancelled" and not job.get("runner_name") and not job.get("steps")
            and SELF_HOSTED_LABEL in (job.get("labels") or []))


def not_acquired(gate: Gate, job: dict) -> bool:
    """GitHub never ran job: cancelled with no runner and no step, and it carries GitHub's exact not-acquired note."""
    if job.get("conclusion") != "cancelled" or job.get("runner_name") or job.get("steps"):
        return False
    status, notes = gate.api(f"check-runs/{job.get('id')}/annotations")
    return status == 200 and isinstance(notes, list) and any(
        isinstance(note, dict) and note.get("message") == NOT_ACQUIRED for note in notes
    )


def later_main(gate: Gate, sha: str) -> list[str]:
    """First-parent commits of the fetched origin/main after sha, nearest first; [] when sha is not on main."""
    on_main, _ = gate.git("merge-base", "--is-ancestor", sha, "origin/main")
    code, out = gate.git("rev-list", "--first-parent", "--reverse", f"{sha}..origin/main")
    return out.split()[:MAIN_WALK] if not code and not on_main else []


def first_result(gate: Gate, sha: str, runs: dict[str, dict], verdict, none: object = "wait") -> tuple:
    """The first of sha and its later first-parent main commits, nearest first, that verdict(commit, its check runs)
    gives a result for (not None): that commit, its check runs, and the result; (sha, {}, none) when none has.
    The caller fetches origin/main first, once per poll."""
    candidates = itertools.chain([(sha, runs)], ((later, gate.check_runs(later)) for later in later_main(gate, sha)))
    for commit, commit_runs in candidates:
        result = verdict(commit, commit_runs)
        if result is not None:
            return commit, commit_runs, result
    return sha, {}, none


def macos_result(
    gate: Gate, sha: str, runs: dict[str, dict], receipt: dict
) -> tuple[str, dict | None, str, int | None]:
    """The commit whose macOS check settles sha, its check, and its macos_verdict (verdict and attempt): sha while it
    has a macOS run (a shard or the aggregate), else the nearest later main commit with one; cancelled or
    "no result" never covers."""
    def verdict(commit: str, commit_runs: dict[str, dict]) -> tuple[str, int | None] | None:
        check = commit_runs.get(MACOS_CHECK)
        if not has_macos(commit_runs) or (commit != sha and outcome(check) == "cancelled"):
            return None
        result, attempt = macos_verdict(gate, commit, check, receipt if commit == sha else None)
        # a later commit's red with no test run is its own receipt's red, not a result for the code it covers
        return None if result == "no result" or (commit != sha and result == "red no tests") else (result, attempt)

    commit, commit_runs, (result, attempt) = first_result(gate, sha, runs, verdict, ("wait", None))
    return commit, commit_runs.get(MACOS_CHECK), result, attempt


def own_result(runs: list[dict], landed_age: float) -> str:
    """Whether a main commit has a usable own result for one workflow, from that workflow's runs on the commit
    ({"status", "conclusion", "age" in seconds, "jobs": count, None when unreadable}) and the seconds since the
    commit landed. Rule order is fixed:
    1. a run has jobs, or its jobs are unreadable: "own" (its checks decide; red stays red)
    2. no run: "none" after NO_RUN_SECONDS, else "wait"
    3. every run ended startup_failure, completed with no jobs, or has no jobs after NO_RUN_SECONDS: "none"
    4. else "wait" (a run may still start its jobs)
    Only "none" lets a later commit cover the workflow's checks."""
    if any(run["jobs"] != 0 for run in runs):
        return "own"
    if not runs:
        return "none" if landed_age > NO_RUN_SECONDS else "wait"
    dead = all(run["conclusion"] == "startup_failure" or run["status"] == "completed" or run["age"] > NO_RUN_SECONDS
               for run in runs)
    return "none" if dead else "wait"


def run_age(run: dict) -> float:
    """Seconds since run's current attempt started (run_started_at, else created_at); 0.0 when neither parses:
    an unknown age is young (wait), never old (which would let a later commit cover the checks)."""
    for key in ("run_started_at", "created_at"):
        stamp = run.get(key)
        if isinstance(stamp, str):
            try:
                # fromisoformat parses "Z" only on py3.11+; the gate may run under /usr/bin/python3 (3.9)
                started = datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))  # noqa: FURB162
            except ValueError:
                continue
            return time.time() - started.timestamp()
    return 0.0


def workflow_of(check: str) -> str:
    return MAIN_PY312_WORKFLOW if check == MAIN_PY312_CHECK else MAIN_WORKFLOW


def listed_runs(gate: Gate, sha: str) -> list[dict] | None:
    """Every workflow run on sha, of any event (a dispatched run is sha's own result too); None when unreadable."""
    status, body = gate.api(f"actions/runs?head_sha={sha}&per_page=100")
    listed = body.get("workflow_runs") if status == 200 and isinstance(body, dict) else None
    return listed if isinstance(listed, list) else None


def own_workflow_result(gate: Gate, sha: str, workflow: str, listed: list[dict] | None) -> str:
    """own_result for workflow's runs in listed; "wait" when github cannot list them (never cover from unknown)."""
    code, landed = gate.git("log", "-1", "--format=%ct", sha)
    if listed is None or code:
        return "wait"
    runs = []
    for run in listed:
        if not isinstance(run, dict) or run.get("name") != workflow:
            continue
        jobs = 0
        if run.get("conclusion") != "startup_failure":
            status, body = gate.api(f"actions/runs/{run.get('id')}/jobs?per_page=1")
            jobs = body.get("total_count") if status == 200 and isinstance(body, dict) else None
        # run_started_at is the current attempt: a re-run or re-queue gets its own 20 min to start jobs
        runs.append({"status": run.get("status"), "conclusion": run.get("conclusion"), "jobs": jobs,
                     "age": run_age(run)})
    return own_result(runs, time.time() - int(landed))


def checks_cover(gate: Gate, sha: str, runs: dict[str, dict], names: list[str]) -> dict[str, str]:
    """For each workflow with a check missing on sha and no own result there, copy its missing checks from the
    nearest later main commit where all its checks are green into runs; return {workflow: that commit}. A check
    present on sha is sha's own result and is never replaced."""
    missing = [name for name in names if name not in runs]
    listed = listed_runs(gate, sha) if missing else None
    covered = {}
    for workflow in dict.fromkeys(map(workflow_of, missing)):
        if own_workflow_result(gate, sha, workflow, listed) != "none":
            continue
        checks = [name for name in names if workflow_of(name) == workflow]
        commit, commit_runs, result = first_result(gate, sha, runs, lambda commit, commit_runs, checks=checks: (
            "green" if commit != sha and all(outcome(commit_runs.get(name)) == "success" for name in checks) else None
        ))
        if result == "green":
            runs.update({name: commit_runs[name] for name in checks if name not in runs})
            covered[workflow] = commit
    return covered


def has_macos(runs: dict[str, dict]) -> bool:
    return any(name == MACOS_CHECK or name.startswith(MACOS_SHARD_PREFIX) for name in runs)


def macos_suspects(gate: Gate, red: str) -> list[int]:
    """PRs merged in (last commit with its own macOS result, red]: the code red is the first macOS run of."""
    code, out = gate.git("log", "--first-parent", f"-{MAIN_WALK}", "--format=%H %s", red)
    suspects = []
    for index, line in enumerate(out.splitlines() if not code else []):
        sha, _, subject = line.partition(" ")
        if index and macos_ran(gate, sha, gate.check_runs(sha).get(MACOS_CHECK)):
            break
        if match := re.match(r"Merge pull request #(\d+)", subject):
            suspects += [int(match.group(1)), *train_members(gate, sha)]
    return suspects


def train_members(gate: Gate, sha: str) -> list[int]:
    """The member PRs of a gate train merged as sha, in queue order: from its merge receipt, else from the member
    merge subjects on sha^1..sha^2; [] for any other merge."""
    members = (gate.state.receipt(sha) or {}).get("members")
    if isinstance(members, list):
        return [m["pr"] for m in members if isinstance(m, dict) and isinstance(m.get("pr"), int)]
    # no count limit: a train that bring_up_to_date updated has a main merge on top of its member merges
    code, out = gate.git("log", "--first-parent", "--format=%s", f"{sha}^1..{sha}^2")
    found = re.findall(r"^Merge pull request #(\d+) \(\w+\) into train/gate-\d+$", out if not code else "", re.MULTILINE)
    return [int(pr) for pr in reversed(found)]


def main_check_red(gate: Gate, name: str = MACOS_CHECK) -> tuple[str, dict] | None:
    """The newest main commit with a completed result of check name (macOS: one that ran tests, macos_ran), when
    that result is red."""
    gate.fetch()
    code, out = gate.git("rev-list", "--first-parent", f"-{MAIN_WALK}", "origin/main")
    for sha in out.split() if not code else []:
        check = gate.check_runs(sha).get(name)
        if macos_ran(gate, sha, check) if name == MACOS_CHECK else outcome(check) in ("success", "failure"):
            return None if outcome(check) == "success" else (sha, check)
    return None


def shard_jobs(gate: Gate, check: dict | None, name: str = MACOS_CHECK) -> list[dict] | None:
    """The shard jobs of check's run (`<name minus ")">, shard ...`); None when the run or its jobs are unreadable."""
    run_number = run_id(check)
    status, body = gate.api(f"actions/runs/{run_number}/jobs?per_page=100") if run_number else (0, None)
    jobs = body.get("jobs") if status == 200 and isinstance(body, dict) else None
    if not isinstance(jobs, list):
        return None
    prefix = f"{name.removesuffix(')')}, shard "
    return [job for job in jobs if isinstance(job, dict) and str(job.get("name", "")).startswith(prefix)]


def macos_ran(gate: Gate, sha: str, check: dict | None) -> bool:
    """macOS tests ran for sha's check: its macos_verdict is green or red (a red no runner took ran nothing)."""
    return macos_verdict(gate, sha, check)[0] in ("green", "red")


def failing_tests(gate: Gate, check: dict, name: str = MACOS_CHECK) -> set[str]:
    """Test files named by `FAILED tests/...` lines in the failed shard logs of check name; empty when unreadable."""
    files: set[str] = set()
    for job in [job for job in shard_jobs(gate, check, name) or [] if job.get("conclusion") in SHARD_RED]:
        # gh refuses to print a log with terminal escape sequences without this flag (gh 2.106)
        proc = gate.command(["gh", "api", "--allow-escape-sequences", f"{REPO}/actions/jobs/{job.get('id')}/logs"])
        if proc.returncode:
            return set()
        files |= set(re.findall(r"FAILED (tests/[^\s:]+\.py)", proc.stdout))
    return files


def macos_red_tests(gate: Gate) -> tuple[str, set[str]] | None:
    """Red main macOS as (what names it, its failing test files), or None when it holds nothing."""
    red = main_check_red(gate)
    if red is None:
        return None
    sha, check = red
    named = f"main macOS red on {sha[:12]} (merged in range: {', '.join(f'#{n}' for n in macos_suspects(gate, sha))})"
    tests = failing_tests(gate, check)
    if not tests:
        say(f"warning: {named}: no failing test file read from its job log; holding nothing")
        return None
    return named, tests


def macos_hold(gate: Gate, head: str, mac_head: str | None, red: tuple[str, set[str]] | None | bool = True) -> None:
    """Refuse a PR that changes a test file red main macOS fails, until a later main commit is green on macOS.
    A PR green on macOS itself (the label route) is the fix path and passes. red: macos_red_tests when the caller
    read it once for several PRs; True reads it here."""
    red = macos_red_tests(gate) if red is True else red
    if red is None:
        return
    named, tests = red
    _, base = gate.git("merge-base", head, "origin/main")
    code, files = gate.git("diff", "--name-only", base, head)
    held = sorted(tests & set(files.split())) if not code else sorted(tests)
    if held and mac_head is None:
        raise GateExit(
            REFUSED, f"{named} fails {', '.join(held)}, which this PR changes; merge after main macOS is green, "
            f"or add the `{MACOS_LABEL}` label and merge once macOS is green on the PR head",
        )
    if held:
        say(f"{named} fails {', '.join(held)}; admitted: macOS green on {mac_head[:12]}")


def imported_modules(source: str) -> set[str]:
    """The absolute module names python source imports: `import a.b` gives a.b; `from a import b` gives a and a.b
    (b may be a module). Empty when it does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    return modules


def red_sources(gate: Gate, test: str) -> set[str]:
    """The src/zeta files a test file imports directly on origin/main: zeta.a is src/zeta/a.py or
    src/zeta/a/__init__.py. Direct imports only, not their imports."""
    code, text = gate.git("show", f"origin/main:{test}")
    stems = ["src/" + m.replace(".", "/") for m in (set() if code else imported_modules(text)) if m.split(".")[0] == "zeta"]
    return {path for stem in stems for path in (f"{stem}.py", f"{stem}/__init__.py")}


def red_main_fix(gate: Gate, head: str) -> dict:
    """Admit `run --red-main-fix`: main is red on macOS or a required check (main_check_red), and head changes a
    test file the red run failed (failing_tests) or a src/zeta file that test file imports (red_sources). Return
    the record its queue entry and merge receipt keep; else refuse before the queue."""
    gate.fetch()
    code, base = gate.git("merge-base", head, "origin/main")
    code, files = (code, "") if code else gate.git("diff", "--name-only", base, head)
    changed = set(files.split()) if not code else set()
    reds = []
    for name in dict.fromkeys([MACOS_CHECK, *required_checks(gate)]):
        red = main_check_red(gate, name)
        if red is None:
            continue
        sha, check = red
        tests = failing_tests(gate, check, name)
        reds.append(f"{name} on {sha[:12]} fails {', '.join(sorted(tests)) or 'no test file read from its log'}")
        matched = sorted(changed & {path for test in tests for path in (test, *red_sources(gate, test))})
        if matched:
            say(f"red-main fix: main {name} red on {sha[:12]}; #{gate.pr} changes {', '.join(matched)}")
            return {"priority": "red-main-fix", "red_main": sha, "red_check": name, "matched": matched,
                    "fix_head": head}
    why = ("main red: " + "; ".join(reds) + "; this PR changes none of those test files or the src/zeta files they "
           "import") if reds else "main is not red on macOS or a required check"
    raise GateExit(REFUSED, why)


def prioritize(queue: list[dict], entry: dict, fix: dict | None, dropped: str) -> None:
    """The one priority transition of a queue entry. With fix: ahead of every entry but earlier red-main fixes
    (FIFO among them), solo, so never in a gate train. Without: a former fix goes back to its FIFO place by
    joined_at, with the reason (dropped) kept for its receipt. entry may be out of the queue (it took the lock)."""
    was = entry.pop("red_main_fix", None)
    if fix:
        entry["red_main_fix"], entry["solo"] = fix, "red-main-fix"
        entry.pop("priority_dropped", None)
        if was:
            return  # a re-admitted fix keeps its place among the fixes
    elif not was:
        return
    else:
        entry["priority_dropped"] = dropped
        if entry.get("solo") == "red-main-fix":
            del entry["solo"]
    queue[:] = [e for e in queue if e is not entry]

    def ahead(e: dict) -> bool:
        return "red_main_fix" in e or (not fix and e.get("joined_at", 0) <= entry.get("joined_at", 0))

    queue.insert(next((i for i, e in enumerate(queue) if not ahead(e)), len(queue)), entry)


def lost_priority(gate: Gate, resumed_head: str | None) -> bool:
    """Re-admit a fix on its original head or the exact head the gate parked for macOS.
    Return True after giving up a stale priority turn and going back to FIFO."""
    fix = gate.entry.get("red_main_fix")
    if not fix:
        return False
    try:
        head = gate.read_pr()["head"]["sha"]
        expected = resumed_head or fix["fix_head"]
        if head != expected:
            raise GateExit(REFUSED, f"head moved to {head[:12]} since its admission on {expected[:12]}")
        current = red_main_fix(gate, head)
        gate.entry["red_main_fix"] = current
        gate.times.update(current)  # the facts this turn merges on
        return False
    except GateExit as error:
        if error.code != REFUSED:
            raise
        reason = str(error)
    with gate.state.locked():
        queue = gate.state.queue()
        gate.entry["seen_at"] = time.time()
        prioritize(queue, gate.entry, None, reason)
        if resumed_head is not None:
            gate.entry.setdefault("solo", "resuming after fresh macOS")
        gate.state.write_queue(queue)
    gate.release()
    say(f"#{gate.pr} lost its red-main-fix priority ({reason}); back to its queue place")
    return True


def join_queue(gate: Gate, mac_head: str | None = None, fix: dict | None = None,
               reviewed: str | None = None) -> None:
    if gate.state.committed(pr=gate.pr):
        raise GateExit(PENDING, "admission merge already in flight; run verify")
    gate.state.maintain_admissions(gate.args.queue_grace_seconds, joining=gate.pr)
    queue = gate.state.queue()
    now = time.time()
    entry = next((e for e in queue if e["pr"] == gate.pr), None)
    if entry is None:
        entry = {"pr": gate.pr, "lane": gate.args.lane, "joined_at": now}
        queue.append(entry)
    record = gate.state.active(entry)
    if record and record["reviewed_head"] is not None and reviewed not in (
        record["reviewed_head"], record.get("updated_head", record["reviewed_head"]),
    ):
        gate.state.terminal(entry, "abandoned", reason="admission superseded", exit_code=REQUEUE)
        record = None
    if record is None:
        record = gate.state.admit(entry, reviewed)
    elif reviewed is not None and record["reviewed_head"] is None:
        gate.state.write_admission({**record, "reviewed_head": reviewed})
    gate.admission_key = record["admission_key"]
    gate.entry = entry
    entry["seen_at"] = now
    entry.pop("macos_wait", None)  # a new claimant is not polling the previous run's head
    if gate.args.command == "run":
        if entry.get("head") != gate.args.head:
            entry.pop("solo", None)  # a new reviewed head earns a new chance to ride a train
        entry["head"], entry["mac_head"] = gate.args.head, mac_head
        prioritize(queue, entry, fix, "re-run without --red-main-fix")
    if gate.args.command == "hold":  # a hold never rides a train: drop the head an earlier run left on the entry
        prioritize(queue, entry, None, "a hold took the queue place")
        entry["hold_pid"] = os.getpid()
        entry.pop("head", None)
        entry.pop("mac_head", None)
    gate.state.write_queue(queue)


def turn_once(gate: Gate) -> str | None:
    """One locked queue step. Return None after taking the lock, else a waiting message."""
    queue = gate.state.queue()
    now = time.time()
    mine = next((e for e in queue if e["pr"] == gate.pr), None)
    if mine is None or not same_admission(gate.entry, mine):
        raise GateExit(REQUEUE, f"#{gate.pr} left the queue")
    if gate.args.command == "hold" and mine.get("hold_pid") != os.getpid():
        raise GateExit(REQUEUE, f"a run for #{gate.pr} took over the queue place")
    mine["seen_at"] = now
    committed = gate.state.maintain_admissions(gate.args.queue_grace_seconds)
    queue = [mine if same_admission(mine, e) else e for e in gate.state.queue()]
    if next((e for e in queue if not e.get("macos_wait") and (not hex_key(e.get("admission_key"), 32)
             or e["admission_key"] not in committed or not gate.state.active(e))), None) is mine:
        gate.entry = mine
        taken = gate.try_take()
    else:
        taken = False
    if taken:
        gate.priority_ahead = {e["pr"] for e in queue[:queue.index(mine)] if "red_main_fix" in e}
        gate.times = {"queued_at": mine.get("joined_at"), "lock_at": time.time(),
                      **{key: mine[key] for key in ("solo", "priority_dropped") if key in mine},
                      **mine.get("red_main_fix", {})}
        queue.remove(mine)
        gate.state.write_queue(queue)
        return None
    gate.state.write_queue(queue)
    owner = gate.state.lock_owner()
    holder = "lock free" if owner is None else f"lock owner #{owner.get('pr', '?')}"
    return f"#{gate.pr} is #{queue.index(mine) + 1} in the queue; {holder}"


def wait_turn(gate: Gate, head: str) -> int | None:
    """Wait for the turn or for this exact admission to settle in a train."""
    last = None
    while True:
        with gate.state.locked():
            settled = gate.state.admission(gate.admission_key)
            committed = gate.state.committed(key=gate.admission_key)
            waiting = None if committed or (settled and settled["state"] in TERMINAL) else turn_once(gate)
        if settled and settled["state"] in TERMINAL:
            return admission_exit(gate, settled)
        if committed:
            result = follow_admission(gate, committed)
            if result is not None:
                return result
        elif waiting is None:
            gate.start_hold()
            say(f"#{gate.pr} took the merge lock")
            return None
        elif waiting != last:
            say(waiting)
            last = waiting
        try:
            gate.sleep(gate.args.poll_seconds)
        except Deadline as error:
            reason = f"{error}; queue place kept for a re-run within --queue-grace-seconds"
            with gate.state.locked():
                if gate.state.committed(key=gate.admission_key):
                    raise GateExit(PENDING, "admission merge in flight; run verify") from error
                settled = gate.state.admission(gate.admission_key)
                if settled and settled["state"] in TERMINAL:
                    return admission_exit(gate, settled)
                abandon(gate, head, reason)
                gate.state.terminal(gate.entry, "abandoned", reason=reason, exit_code=error.code)
            raise


def abandon(gate: Gate, head: str, reason: str, **fields: object) -> None:
    """Write head's `<pr>-<head>` receipt abandoned for reason; it keeps the macOS reruns listed there for the merge
    receipt (pr_macos_reruns)."""
    key = f"{gate.pr}-{head}"
    reruns = (gate.state.receipt(key) or {}).get("macos_reruns")
    gate.state.write_receipt(key, {"state": "abandoned", "pr": gate.pr, "head": head, "lane": gate.args.lane,
                                   **fields, "reason": reason, **({"macos_reruns": reruns} if reruns else {})})


def bring_up_to_date(gate: Gate, head: str, number: int | None = None) -> str:
    gate.fetch()
    if gate.is_ancestor("origin/main", head):
        return head
    say(f"{head[:12]} is behind main; updating the branch")
    status, body = gate.api(f"pulls/{number or gate.pr}/update-branch", "PUT", (f"expected_head_sha={head}",))
    message = str(body.get("message", "")) if isinstance(body, dict) else ""
    if status == 422 and "conflict" in message.lower():
        raise GateExit(NEEDS_MERGE, f"update-branch conflict: {message}; merge main into the branch by hand")
    if status != 202:
        raise GateExit(REFUSED, f"update-branch refused: HTTP {status} {message}")
    for _ in range(HEAD_MOVE_POLLS):
        gate.sleep(gate.args.github_poll_seconds)
        new = gate.read_pr(number)["head"]["sha"]
        if new != head:
            gate.fetch()
            if not gate.is_ancestor("origin/main", new):
                raise GateExit(REFUSED, f"updated head {new[:12]} is still behind main")
            say(f"head moved to {new[:12]}")
            return new
    raise GateExit(REFUSED, "head did not move after update-branch")


def macos_state(runs: list[dict]) -> str | None:
    """The PR macOS result in one commit's check runs: "green" when its newest macOS check passed and every shard
    of that run (same check suite) passed, "red" when it failed; None while missing or pending, when cancelled,
    and for a skipped run: a covered skip passes its check with skipped shards and is never green itself."""
    checks = [run for run in runs if run.get("name") == MACOS_CHECK and run.get("conclusion") != "skipped"]
    if not checks:
        return None
    check = max(checks, key=lambda run: run.get("id", 0))
    state = outcome(check)
    if state != "success":
        return "red" if state == "failure" else None
    suite = (check.get("check_suite") or {}).get("id")
    shards = {  # newest run per shard name
        run["name"]: run for run in sorted(runs, key=lambda run: run.get("id", 0))
        if str(run.get("name", "")).startswith(MACOS_SHARD_PREFIX) and (run.get("check_suite") or {}).get("id") == suite
    }
    return "green" if shards and all(outcome(run) == "success" for run in shards.values()) else None


def macos_cover(gate: Gate, head: str) -> str | None:
    """The macOS-green commit that covers head (head itself when green), else None. It is the nearest first-parent
    PR commit with a macOS result, when that result is green and macos_covers accepts it: a nearer red never lets
    an older green cover. One rule for the gate and the PR workflow's skip; the caller fetched origin/main."""
    code, out = gate.git("rev-list", "--first-parent", f"-{MAIN_WALK}", head, "^origin/main")
    for sha in out.split() if not code else []:
        state = macos_state(gate.check_run_list(sha))
        if state is not None:
            return sha if state == "green" and macos_covers(gate, sha, head) else None
    return None


def macos_covers(gate: Gate, mac_head: str, head: str, final: str | None = None) -> bool:
    """True when head is mac_head plus main merges only, and nothing between mac_head and final (default head: the
    main that final contains, a merge's own edit, and in a gate train the other members) touches a PR file or a
    macOS test-environment file (MACOS_ENV_FILES). Main commits that final does not contain yet do not count: they
    are not in what final tests, and the gate brings final up to date and checks the cover again before it merges,
    so the merged head is judged against all of main."""
    final = final or head
    if mac_head == head == final:
        return True
    code, _ = gate.git("merge-base", "--is-ancestor", mac_head, head)
    extra_code, extra = gate.git("rev-list", "--no-merges", f"{mac_head}..{head}", "^origin/main")
    base_code, mac_base = gate.git("merge-base", mac_head, "origin/main")
    pr_base_code, pr_base = gate.git("merge-base", head, "origin/main")
    final_base_code, final_base = gate.git("merge-base", final, "origin/main")
    if code or extra_code or extra or base_code or pr_base_code or final_base_code:
        return False
    main_code, main_files = gate.git("diff", "--name-only", mac_base, final_base)
    merged_code, merged_files = gate.git("diff", "--name-only", mac_head, final)
    pr_code, pr_files = gate.git("diff", "--name-only", pr_base, head)
    if main_code or merged_code or pr_code:
        return False
    touched = set(main_files.split()) | set(merged_files.split())
    if any(fnmatch.fnmatchcase(name, env) for name in touched for env in MACOS_ENV_FILES):
        return False
    return not touched & set(pr_files.split())


def park_for_macos(gate: Gate, head: str) -> None:
    """Restore the entry at its original position, but make it ineligible until fresh macOS passes."""
    with gate.state.locked():
        queue = gate.state.queue()
        entry = {**gate.entry, "seen_at": time.time(), "head": head, "macos_wait": True}
        entry.setdefault("solo", "resuming after fresh macOS")
        # Restore the fix after the earlier fixes it passed, even if they resumed meanwhile.
        if "red_main_fix" in entry:
            index = next((i for i, other in enumerate(queue) if "red_main_fix" not in other
                          or other["pr"] not in gate.priority_ahead), len(queue))
        else:
            joined = entry.setdefault("joined_at", gate.entry["seen_at"])
            index = next((i for i, other in enumerate(queue) if "red_main_fix" not in other
                          and other.get("joined_at", other["seen_at"]) > joined), len(queue))
        queue.insert(index, entry)
        gate.state.write_queue(queue)


def wait_parked_macos(gate: Gate, head: str) -> None:
    """Poll without the merge lock. Clear the wait on green; keep waiting while macOS runs or a rerun of a shard
    no runner took is due (pr_macos_verdict); otherwise surrender the queue place."""
    say(f"waiting for macOS on {head[:12]} outside the merge lock; queue place kept")
    deadline = gate.deadline
    gate.deadline = min(deadline, time.monotonic() + gate.args.macos_wait_seconds)
    try:
        try:
            while gate.remaining() > 0:
                state = macos_state(gate.check_run_list(head))
                if state == "green" and gate.remaining() > 0:
                    break
                if state == "red":  # cancelled is a superseded duplicate: keep waiting
                    verdict = pr_macos_verdict(gate, head, "macOS shard no runner took: rerun while parked")
                    if verdict == "failed":
                        raise GateExit(REFUSED, f"gh run rerun of {MACOS_CHECK} failed")
                    if verdict not in ("green", "wait", "rerun", "stopped"):  # green: the next poll reads it
                        raise GateExit(REFUSED, f"{MACOS_CHECK} failure")
                gate.sleep(gate.args.github_poll_seconds)
            else:
                raise Deadline(REQUEUE, "deadline reached")
        finally:
            gate.deadline = deadline
    except GateExit as error:
        why = str(error)
        if isinstance(error, Deadline):  # the macOS wait or the queue bound, whichever ends first
            queue_bound = deadline - time.monotonic() <= gate.args.github_poll_seconds
            why = (f"queue bound reached ({gate.args.queue_max_min:g} min without the merge lock)" if queue_bound
                   else "macOS wait deadline reached (macOS still queued or unfinished)")
        reason = f"{why} on {head[:12]}; gave up its queue place"
        with gate.state.locked():
            if gate.state.active(gate.entry):
                abandon(gate, head, reason, **gate.times)
                gate.state.terminal(gate.entry, "abandoned", reason=reason, exit_code=error.code)
            gate.state.write_queue([e for e in gate.state.queue() if not same_admission(gate.entry, e)])
        raise GateExit(error.code, reason) from error
    with gate.state.locked():
        queue = gate.state.queue()
        for entry in queue:
            if same_admission(gate.entry, entry):
                entry.pop("macos_wait", None)
                entry["mac_head"] = head
        gate.state.write_queue(queue)


def required_checks(gate: Gate) -> list[str]:
    contexts = gate.get("branches/main/protection/required_status_checks").get("contexts")
    if not isinstance(contexts, list) or not contexts or not all(isinstance(c, str) for c in contexts):
        raise GateExit(REFUSED, "cannot read the required checks of main")
    return contexts


def rerun_cancelled(gate: Gate, head: str, runs: list[dict], attempt: int, number: int | None = None) -> None:
    if attempt > MAX_CANCELLED_RERUNS:
        raise GateExit(REFUSED, f"required checks cancelled again after {MAX_CANCELLED_RERUNS} reruns")
    # a push cancels the old head's run; rerunning it would cancel the new head's CI in the same group
    moved = gate.read_pr(number)["head"]["sha"]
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


def wait_required(gate: Gate, head: str, required: list[str], number: int | None = None,
                  members: list[dict] | None = None) -> None:
    reruns = 0
    while True:
        gate.self_check()
        runs = gate.check_runs(head)
        states = {name: outcome(runs.get(name)) for name in required}
        with gate.state.locked():
            for member in members or [gate.entry]:
                gate.state.observe(member, head, states)
        say(" ".join(f"{name}={state}" for name, state in states.items()))
        verdict = classify(states)
        if verdict == "done":
            return
        if verdict == "fail":
            failed = [name for name, state in states.items() if state == "failure"]
            raise GateExit(REFUSED, f"required check failed: {', '.join(failed)}")
        if verdict == "rerun":
            reruns += 1
            rerun_cancelled(gate, head, [runs[n] for n, s in states.items() if s == "cancelled"], reruns, number)
        gate.sleep(gate.args.github_poll_seconds)


def verify_and_merge(gate: Gate, head: str, number: int | None = None, extra: dict | None = None,
                     replaced: list[str] = ()) -> None:
    """Every check right before the merge call, with no wait between them. Once merged, drop the receipts in
    replaced: the merge receipt lists their macOS reruns."""
    number = number or gate.pr
    if gate.remaining() < MERGE_RESERVE_SECONDS:
        raise GateExit(REQUEUE, "too close to the deadline to merge; re-run to keep the queue place")
    gate.self_check()
    pr = gate.read_pr(number)
    if pr["head"]["sha"] != head or pr.get("state") != "open" or pr.get("draft"):
        raise GateExit(REFUSED, f"pull request changed before merge (head {pr['head']['sha'][:12]})")
    behind = gate.get(f"compare/main...{head}").get("behind_by")
    if behind != 0:
        raise GateExit(REFUSED, f"{head[:12]} is behind main by {behind}; re-run to update")
    key = f"{number}-{head}"
    receipt = {"state": "merging", "pr": number, "head": head, "lane": gate.args.lane, **gate.times, **(extra or {})}
    with gate.state.locked():
        owner = gate.state.lock_owner() or {}
        queue = gate.state.queue()
        if "members" not in receipt:
            receipt["admission_key"] = gate.admission_key
        for member in bindings(receipt):
            captain = member["pr"] == gate.pr
            current = gate.entry if captain else next((e for e in queue if same_admission(member, e)), {})
            if (not gate.state.active(member) or gate.state.committed(key=member["admission_key"])
                    or (captain and owner.get("admission_key") != member["admission_key"])
                    or (not captain and (current.get("head") != member["head"] or current.get("macos_wait")
                                         or "hold_pid" in current))):
                raise GateExit(REQUEUE, "admission changed before merge")
        if not hex_key(head):
            raise GateExit(REFUSED, "unexpected merge head")
        gate.state.write_receipt(key, receipt)
    say(f"merging #{number} at head {head[:12]}")
    gate.merge_started = True
    proc = gate.command(["gh", "pr", "merge", str(number), "--merge", "--match-head-commit", head])
    if proc.returncode:
        raise GateExit(REFUSED, f"gh pr merge refused: {proc.stderr.strip()}")
    gate.merged = True
    gate.state.write_receipt(key, {**receipt, "merged_at": time.time()})
    for done in replaced:
        if done != key:
            gate.state.drop_receipt(done)
    say(f"merged #{number} at head {head[:12]}")


def merge_solo(gate: Gate, expected: str | None, mac_head: str | None) -> str | None:
    """Merge solo, or park and return the exact head that needs fresh macOS."""
    head = gate.read_pr()["head"]["sha"]
    if expected and head != expected:
        raise GateExit(REFUSED, f"head moved to {head[:12]}, expected {expected[:12]}")
    head = bring_up_to_date(gate, head)
    with gate.state.locked():
        if record := gate.state.active(gate.entry):
            gate.state.write_admission({**record, "updated_head": head})
    if mac_head is not None:
        if not macos_covers(gate, mac_head, head, final=head):
            park_for_macos(gate, head)
            return head
        say(f"macOS green on {mac_head[:12]} covers {head[:12]}")
    wait_required(gate, head, required_checks(gate))
    macos_hold(gate, head, mac_head)
    reruns, replaced = pr_macos_reruns(gate, gate.pr)
    verify_and_merge(gate, head, extra=reruns, replaced=replaced)
    return None


# gate trains


class Dropped(GateExit):
    """A gate train member that cannot merge in its train: it exits with code (marked solo when solo is set), and
    the train fails closed."""

    def __init__(self, pr: int, code: int, message: str, solo: bool = False) -> None:
        super().__init__(code, message)
        self.pr = pr
        self.solo = solo


def not_ready(gate: Gate, entry: dict, required: list[str], red: tuple[str, set[str]] | None) -> str | None:
    """Why a queue entry cannot ride a gate train now, or None: its PR must be open at the reviewed head, with the
    required checks passed on that head (one read, no wait), and red main macOS must not hold it."""
    try:
        pr = gate.read_pr(entry["pr"])
        if pr["head"]["sha"] != entry["head"] or pr.get("state") != "open" or pr.get("draft"):
            return f"not open at its reviewed head {entry['head'][:12]}"
        runs = gate.check_runs(entry["head"])
        states = {name: outcome(runs.get(name)) for name in required}
        with gate.state.locked():
            gate.state.observe(entry, entry["head"], states)
        if classify(states) != "done":
            return "required checks not green on its head"
        macos_hold(gate, entry["head"], entry.get("mac_head"), red)
    except GateExit as error:
        if error.code != REFUSED:
            raise
        return str(error)
    return None


def train_candidates(gate: Gate) -> list[dict]:
    """This run's entry and the ready queue entries after it, in queue order, at most MAX_TRAIN; [] for a solo
    turn. Only `run --head` entries ride (the head is the post-review readiness record; holds never do), and
    none marked solo. An entry that is not ready stays queued."""
    if not gate.entry.get("head") or "solo" in gate.entry:
        return []
    with gate.state.locked():
        others = [e for e in gate.state.queue()
                  if e.get("head") and "hold_pid" not in e and "solo" not in e and not e.get("macos_wait")
                  and gate.state.active(e) and not gate.state.committed(key=e["admission_key"])
                  and gate.state.live(e["pr"])]
    if not others:
        return []
    required, red = required_checks(gate), macos_red_tests(gate)
    ready = []
    for entry in [gate.entry, *others]:
        reason = not_ready(gate, entry, required, red)
        if reason is None:
            ready.append(entry)
        elif entry is gate.entry:
            say(f"#{gate.pr} goes solo: {reason}")
            return []
        else:
            say(f"#{entry['pr']} stays queued: {reason}")
        if len(ready) == MAX_TRAIN:
            break
    return ready if len(ready) > 1 else []


def writer_epoch(gate: Gate, rev: str) -> str | None:
    code, text = gate.git("show", f"{rev}:{EPOCH_FILE}")
    match = None if code else EPOCH_LINE.search(text)
    return match.group(1) if match else None


def bumps_epoch(gate: Gate, head: str) -> bool:
    code, base = gate.git("merge-base", head, "origin/main")
    return not code and writer_epoch(gate, head) != writer_epoch(gate, base)


def drop_conflict(gate: Gate, member: dict, joined: list[dict]) -> None:
    """A member whose merge needs a hand edit leaves the queue and goes back to its lane (exit 4)."""
    pr, head = member["pr"], member["head"]
    code, _ = gate.git("merge-tree", "--write-tree", "origin/main", head)
    against = "main" if code == 1 else ", ".join(f"#{m['pr']}" for m in joined)
    message = f"#{pr} conflicts with {against}; merge by hand, then re-run"
    if member is gate.entry:
        raise GateExit(NEEDS_MERGE, message)
    say(f"#{pr} dropped from the gate train: {message}")
    with gate.state.locked():
        gate.state.terminal(member, "abandoned", reason=message, exit_code=NEEDS_MERGE)
        gate.state.write_queue([e for e in gate.state.queue() if not same_admission(member, e)])


def build_train(gate: Gate, members: list[dict], branch: str) -> tuple[str, list[dict]]:
    """Merge each member onto origin/main in queue order with a --no-ff merge commit, through git merge-tree and
    commit-tree, so no checkout is touched. A member that needs a hand-made merge is dropped (drop_conflict); a
    second WRITER_EPOCH bumper stays queued. Return the train head and the members in it."""
    code, chain = gate.git("rev-parse", "origin/main")
    if code:
        raise GateExit(REFUSED, "cannot read origin/main")
    joined: list[dict] = []
    bumper = None
    for member in members:
        pr, head = member["pr"], member["head"]
        bumps = bumps_epoch(gate, head)
        if bumps and bumper:
            say(f"#{pr} stays queued: #{bumper} in this train already bumps WRITER_EPOCH")
            continue
        code, tree = gate.git("merge-tree", "--write-tree", chain, head)
        if code == 1:
            drop_conflict(gate, member, joined)
            continue
        message = f"Merge pull request #{pr} ({head[:12]}) into {branch}"
        code, chain = (code, "") if code else gate.git("commit-tree", tree.split()[0], "-p", chain, "-p", head,
                                                        "-m", message)
        if code:
            raise GateExit(REFUSED, f"cannot build {branch} with #{pr}")
        joined.append(member)
        bumper = pr if bumps else bumper
    return chain, joined


def go_solo(gate: Gate, member: dict, reason: str) -> None:
    """Keep member queued for a solo turn; its merge receipt records the reason."""
    say(f"#{member['pr']} stays queued for a solo turn: {reason}")
    if member is gate.entry:
        gate.times["solo"] = reason
        return
    with gate.state.locked():
        queue = gate.state.queue()
        for entry in queue:
            if same_admission(member, entry):
                entry["solo"] = reason
        gate.state.write_queue(queue)


def form_train(gate: Gate) -> tuple[str, str, list[dict]] | None:
    """The gate train this run captains, as (branch, head, members with the captain first), or None to go solo.
    A labeled member rides only when macos_covers accepts the train head against its macOS-green head (the other
    members count like main commits); else it stays queued for a solo turn."""
    members = train_candidates(gate)
    if not members:
        return None
    gate.fetch()
    if gate.git("fetch", "-q", "origin", *[f"refs/pull/{m['pr']}/head" for m in members])[0]:
        raise GateExit(REFUSED, "git fetch of the train members failed")
    with gate.state.locked():
        branch = f"train/gate-{gate.state.next_train()}"
    while len(members) > 1:
        head, members = build_train(gate, members, branch)
        uncovered = [m for m in members if m.get("mac_head") and not macos_covers(gate, m["mac_head"], m["head"], head)]
        if not uncovered:
            return (branch, head, members) if len(members) > 1 else None
        for member in uncovered:
            go_solo(gate, member, f"macOS green on {member['mac_head'][:12]} does not cover {branch}")
        if any(m is gate.entry for m in uncovered):
            return None
        members = [m for m in members if not any(m is u for u in uncovered)]
    return None


def train_body(branch: str, base: str, members: list[dict]) -> str:
    rows = "\n".join(f"| #{m['pr']} | {m.get('lane') or '?'} | `{m['head']}` | MERGE-READY (gate entry) |"
                     for m in members)
    return (f"Gate train `{branch}`, built by `scripts/merge_gate.py` from origin/main `{base}` with a `--no-ff` "
            f"merge of each PR head. Each head is the one its lane queued with `merge_gate.py run --head` after "
            f"its review.\n\n| PR | lane | head | review |\n|---|---|---|---|\n{rows}\n\n"
            f"Each source PR gets a comment with this merge and is closed.")


def close_train(gate: Gate, branch: str, number: int | None, why: str) -> None:
    """Best effort: comment and close a train PR that failed, and delete its branch."""
    with contextlib.suppress(GateExit):
        if number:
            gate.api(f"issues/{number}/comments", "POST", (f"body=Gate train failed closed: {why}",))
            gate.api(f"pulls/{number}", "PATCH", ("state=closed",))
        gate.git("push", "-q", "origin", "--delete", branch)


def release_train(gate: Gate, members: list[dict], error: GateExit) -> None:
    """Fail closed and raise: a Dropped member exits with its code; every other member exits requeue (3) with its
    queue place kept, the captain first. A refused (red) train marks every member solo, for a solo turn each."""
    culprit = error.pr if isinstance(error, Dropped) else None
    red = f"gate train refused: {error}" if culprit is None and error.code == REFUSED else None
    now = time.time()
    with gate.state.locked():
        queue = gate.state.queue()
        for member in members:
            pr = member["pr"]
            code = error.code if pr == culprit else REQUEUE
            solo = red or (str(error) if pr == culprit and error.solo else None)
            marks = {"seen_at": now, **({"solo": solo} if solo else {})}
            message = str(error) if pr == culprit else f"gate train failed closed ({error}); re-run to keep the place"
            gate.state.terminal(member, "abandoned", reason=message, exit_code=code)
            if member is gate.entry:
                if code == REQUEUE:
                    queue.insert(0, {**member, **marks})
                continue
            entry = next((e for e in queue if same_admission(member, e)), None)
            if code != REQUEUE:
                queue = [e for e in queue if e is not entry]
            elif entry:
                entry.update(marks)
        gate.state.write_queue(queue)
    if culprit == gate.pr:
        raise error
    raise GateExit(error.code if error.code > 128 else REQUEUE,
                   f"gate train failed closed ({error}); queue place kept: re-run")


def merge_train(gate: Gate, branch: str, head: str, members: list[dict]) -> dict:
    """Push the train, open its PR, wait for its checks and merge resolution, and merge it under the merge lock;
    any failure before the merge closes the train and releases its members (release_train). Return what the
    steps after the lock need."""
    number = pr_fd = None
    base = gate.git("rev-parse", "origin/main")[1]
    try:
        if gate.git("push", "-q", "origin", f"{head}:refs/heads/{branch}")[0]:
            raise GateExit(REFUSED, f"git push of {branch} failed")
        prs = ", ".join(f"#{m['pr']}" for m in members)
        status, body = gate.api("pulls", "POST", (f"title=chore(train): gate train {branch.rsplit('-', 1)[1]} ({prs})",
                                                  f"head={branch}", "base=main", f"body={train_body(branch, base, members)}"))
        if status != 201 or not isinstance(body, dict) or not isinstance(body.get("number"), int):
            raise GateExit(REFUSED, f"github POST pulls for {branch}: HTTP {status}")
        number = body["number"]
        with gate.state.locked():
            pr_fd = try_flock(gate.state.pr_lock(number))
        if pr_fd is None:
            raise GateExit(REQUEUE, f"train #{number} already has a gate owner")
        say(f"gate train #{number} ({branch}): {prs}")
        final = bring_up_to_date(gate, head, number)
        for member in members if final != head else []:
            if member.get("mac_head") and not macos_covers(gate, member["mac_head"], member["head"], final):
                raise Dropped(member["pr"], REQUEUE, f"macOS green on {member['mac_head'][:12]} does not cover "
                              f"{branch} after main moved", solo=True)
        wait_required(gate, final, [*required_checks(gate), MERGE_RESOLUTION_CHECK], number, members)
        red = macos_red_tests(gate)
        for member in members:
            try:
                macos_hold(gate, member["head"], member.get("mac_head"), red)
            except GateExit as error:
                raise Dropped(member["pr"], error.code, str(error)) if error.code == REFUSED else error
            pr = gate.read_pr(member["pr"])
            if pr["head"]["sha"] != member["head"] or pr.get("state") != "open" or pr.get("draft"):
                raise Dropped(member["pr"], REFUSED, f"#{member['pr']} changed before the train merged "
                              f"(head {pr['head']['sha'][:12]}, {pr.get('state')})")
        records, replaced = [], []
        for m in members:
            reruns, listed = pr_macos_reruns(gate, m["pr"])
            records.append({"pr": m["pr"], "head": m["head"], "admission_key": m["admission_key"],
                            "lane": m.get("lane"), "queued_at": m.get("joined_at"),
                            **({"macos_covered_by": m["mac_head"]} if m.get("mac_head") else {}), **reruns})
            replaced += listed
        verify_and_merge(gate, final, number, {"lane": "gate", "train": branch, "members": records}, replaced)
    except GateExit as error:
        if pr_fd is not None:
            os.close(pr_fd)
        if gate.merge_started:
            raise
        close_train(gate, branch, number, str(error))
        release_train(gate, members, error)
    return {"number": number, "branch": branch, "members": members, "pr_fd": pr_fd}


def close_sources(gate: Gate, train: dict, sha: str) -> list[int]:
    """Comment the train merge on each member PR and close it unless GitHub marked it merged; return the PRs not
    cleanly closed (a warning in the receipt, never a failure)."""
    unclosed = []
    for member in train["members"]:
        pr = member["pr"]
        note = f"body=Merged to main in #{train['number']} (gate train `{train['branch']}`) as {sha}."
        try:
            commented, _ = gate.api(f"issues/{pr}/comments", "POST", (note,))
            closed = gate.read_pr(pr).get("merged") or gate.api(f"pulls/{pr}", "PATCH", ("state=closed",))[0] == 200
        except GateExit as error:
            say(f"warning: #{pr} not closed: {error}")
            commented, closed = 0, False
        if commented != 201 or not closed:
            unclosed.append(pr)
    return unclosed


def finish_train(gate: Gate, train: dict) -> int:
    """After the lock: settle the train's merge receipt, close its source PRs, and verify main."""
    try:
        gate.sleep(gate.args.github_poll_seconds)  # shared api budget: one PR read a poll after the merge
        pr = gate.read_pr(train["number"])
        if merged_sha(pr) is None:
            raise GateExit(PENDING, "merge commit not visible yet")
        sha, fd = reconcile(gate, train["number"], pr)
    finally:
        os.close(train["pr_fd"])
    say(f"#{gate.pr} merged in gate train #{train['number']} as {sha}")
    unclosed = close_sources(gate, train, sha)
    if unclosed:
        gate.state.write_receipt(sha, {**(gate.state.receipt(sha) or {}), "unclosed": unclosed})
    return handoff_verification(gate, sha, fd)


def admission_exit(gate: Gate, settled: dict) -> int:
    if settled["state"] == "abandoned":
        raise GateExit(settled.get("exit_code", REQUEUE), settled.get("reason", "admission abandoned"))
    say(f"#{gate.pr} merged in gate train #{settled.get('train_pr')} as {settled['merge_sha']}; main {settled['state']}")
    return MAIN_RED if settled["state"] == "red" else 0


def follow_admission(gate: Gate, committed: tuple[str, dict]) -> int | None:
    """Follow an intent through its actual target PR, never the member's source PR."""
    path, receipt = committed
    if receipt["state"] != "merging":
        if not gate.merged:
            gate.merged = True
            gate.deadline = time.monotonic() + gate.args.deadline_min * 60
        fd = adopt(gate, path)
        if fd is None:
            return None
        if gate.admission_key:
            with gate.state.locked():
                gate.state.project(path, gate.state.receipt(path) or {})
                settled = gate.state.admission(gate.admission_key)
            if settled and settled["state"] in TERMINAL:
                os.close(fd)
                return admission_exit(gate, settled)
        say(f"#{gate.pr} merged in gate train #{receipt['pr']} as {path}")
        return handoff_verification(gate, path, fd)
    number = receipt["pr"]
    with gate.state.locked():
        fd = try_flock(gate.state.pr_lock(number))
    if fd is None:
        return None
    try:
        result = reconcile(gate, number, gate.read_pr(number))
    except Owned:
        return None
    finally:
        os.close(fd)
    if result:
        gate.merged = True
        gate.deadline = time.monotonic() + gate.args.deadline_min * 60
        return handoff_verification(gate, *result)
    return None


def closed_train(gate: Gate, pr: dict) -> tuple[str, dict] | None:
    """A closed source can report a landed train; an open PR must not inherit old success."""
    if pr.get("state") != "closed" or not gate.args.head:
        return None
    legacy = gate.state.outcome(gate.pr) or {}
    for sha, receipt in gate.state.receipts().items():
        if (not hex_key(sha) or receipt.get("merge_sha") != sha or receipt["state"] not in ("verifying", "red", "green")
                or not isinstance(receipt.get("members"), list)):
            continue
        for member in bindings(receipt):
            if not isinstance(member, dict) or (member.get("pr"), member.get("head")) != (gate.pr, gate.args.head):
                continue
            if keyed_receipt(sha, receipt):
                record = gate.state.admission(member["admission_key"])
                if (record and record["pr"] == gate.pr and record["reviewed_head"] == gate.args.head
                        and (record["state"] == "active" or record.get("merge_sha") == sha)):
                    return sha, receipt
            elif (not member.get("admission_key") and receipt.get("schema_version", 1) == 1
                  and (legacy.get("code"), legacy.get("head"), legacy.get("train_pr"), legacy.get("train_head"))
                  == (0, gate.args.head, receipt["pr"], receipt.get("head"))):
                return sha, receipt
    return None


def cover_command(gate: Gate) -> int:
    """Exit 0 and print why when the PR workflow may skip macOS on head; any other exit runs macOS."""
    gate.fetch()
    head = gate.args.head
    cover = macos_cover(gate, head)
    if cover is None or cover == head:
        say(f"no macOS cover for {head[:12]}; run macOS")
        return REFUSED
    print(f"macOS covered by {cover} + main merge {head}")
    return 0


def merged_sha(pr: dict) -> str | None:
    return pr.get("merge_commit_sha") if pr.get("merged") else None


def own_pr_lock(gate: Gate, pid: int) -> None:
    """Under state.lock, right after pid took the pr lock: record it and drop an earlier holder's queue pid."""
    gate.state.pr_holder(gate.pr).write_text(str(pid))
    queue = gate.state.queue()
    stale = [e for e in queue if e["pr"] == gate.pr and e.get("hold_pid", pid) != pid]
    for entry in stale:
        gate.state.terminal(entry, "abandoned", reason="hold process gone", exit_code=REQUEUE)
        del entry["hold_pid"]
    if stale:
        gate.state.write_queue(queue)


def hold_owns_pr(gate: Gate, pid: int) -> bool:
    try:
        return int(gate.state.pr_holder(gate.pr).read_text()) == pid and gate.state.live(gate.pr)
    except (FileNotFoundError, ValueError):
        return False


def stop_hold(gate: Gate, pid: int) -> bool:
    """Under state.lock: SIGTERM pid only when it is proven to hold the pr lock now, never a reused pid."""
    if not hold_owns_pr(gate, pid):
        return False
    gate.state.pr_holder(gate.pr).unlink()
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGTERM)
    return True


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
        held = owner.get("entry") or {"pr": gate.pr, "joined_at": now}
        queue.insert(0, {**held, "lane": gate.args.lane or lane, "seen_at": now})
        queue[0].pop("hold_pid", None)
    elif entry and isinstance(entry.get("hold_pid"), int):
        pid, lane = entry.pop("hold_pid"), entry.get("lane")
        entry["seen_at"] = now
    else:
        return None
    if not hold_owns_pr(gate, pid):
        return None
    gate.args.lane = gate.args.lane or lane
    gate.state.write_queue(queue)
    stop_hold(gate, pid)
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


# receipts and main verification


def record_verifier_pid(fd: int) -> None:
    os.ftruncate(fd, 0)
    os.pwrite(fd, str(os.getpid()).encode(), 0)


def adopt(gate: Gate, sha: str) -> int | None:
    """Hold the verifier lock of a merge sha, or None when another live process verifies it."""
    fd = try_flock(gate.state.verifier_lock(sha))
    if fd is not None:
        try:
            record_verifier_pid(fd)
        except BaseException:
            os.close(fd)
            raise
    return fd


def verifier_pid(gate: Gate, sha: str) -> str:
    try:
        return gate.state.verifier_lock(sha).read_text().strip() or "?"
    except FileNotFoundError:
        return "?"  # the last owner settled and its lock was pruned


class Owned(GateExit):
    """Another live process holds the verifier lock of sha."""

    def __init__(self, gate: Gate, sha: str) -> None:
        super().__init__(USAGE, f"duplicate: verification of {sha[:12]} owned by pid {verifier_pid(gate, sha)}")
        self.sha = sha


def reconcile(gate: Gate, number: int, pr: dict) -> tuple[str, int] | None:
    """Settle #number's merging receipts from its PR state; return the adopted merge sha and its lock fd.
    The caller holds the PR lock, so no merge call for #number is in flight."""
    head = pr["head"]["sha"]
    sha = merged_sha(pr)
    with gate.state.locked():
        intents = {k: r for k, r in gate.state.receipts().items() if r["state"] == "merging" and r["pr"] == number
                   and k.startswith(f"{number}-")}
        source = intents.get(f"{number}-{head}")
        keyed = {k: r for k, r in intents.items() if keyed_receipt(k, r)}
        if any(any(isinstance(m, dict) and "admission_key" in m for m in bindings(r)) and k not in keyed
               for k, r in intents.items()):
            raise GateExit(PENDING, "invalid keyed merge intent")
        if sha is None:
            if keyed and (pr.get("merged") is not False or pr.get("state") not in ("open", "closed")
                          or any(r.get("merged_at") for r in keyed.values())):
                raise GateExit(PENDING, "merge status uncertain; kept the admission intent")
            for key, intent in intents.items():
                if key in keyed:
                    for member in bindings(intent):
                        gate.state.terminal(member, "abandoned", reason=f"#{number} did not merge", exit_code=REQUEUE)
                gate.state.drop_receipt(key)
                say(f"#{number} did not merge; dropped receipt {key}")
            return None
        if not hex_key(sha):
            raise GateExit(PENDING, "unexpected merge SHA")
        if keyed and set(keyed) != {f"{number}-{head}"}:
            raise GateExit(PENDING, "landed head does not match keyed merge intent")
        # With state.lock held this acquisition must be nonblocking.
        fd = adopt(gate, sha)
        if fd is None:
            raise Owned(gate, sha)
        try:
            existing = gate.state.receipt(sha)
            if keyed and existing and (not keyed_receipt(sha, existing) or existing["pr"] != number
                                       or existing["head"] != head or bindings(existing) != bindings(source)
                                       and ("members" in source or not same_admission(source, existing))):
                raise GateExit(PENDING, "landed receipt conflicts with keyed merge intent")
            if not existing:
                source = source or next(iter(intents.values()), None) or {"pr": number, "head": head, "lane": getattr(gate.args, "lane", None)}
                gate.state.write_receipt(sha, {**source, "state": "verifying", "merge_sha": sha})
            if keyed:
                gate.state.write_queue([e for e in gate.state.queue()
                                        if not any(same_admission(e, m) for m in bindings(source))])
            for key in intents:
                gate.state.drop_receipt(key)
        except BaseException:
            os.close(fd)
            raise
    say(f"#{number} merged as {sha}")
    return sha, fd


def macos_wait(gate: Gate, sha: str, receipt: dict, mac_sha: str, mac: dict | None, verdict: str,
               attempt: int | None, alone: bool) -> str:
    """The poll state of mac_sha's macOS check from its verdict. When macOS is the only red check, the verifier of
    mac_sha reruns the shards no runner took, once per attempt until its deadline, and a commit it covers waits."""
    if verdict == "rerun" and alone:
        if mac_sha != sha:
            return "pending"
        # the caller holds the verifier lock of sha, so this is the only rerun of this attempt for this merge
        done = rerun_not_acquired(gate, sha, receipt, mac, attempt)
        return {"rerun": "rerun", "stopped": "pending"}.get(done, "failure")
    return {"green": "success", "wait": "pending"}.get(verdict, "failure")


def poll_once(gate: Gate, sha: str, receipt: dict, names: list[str]) -> str | None:
    """Write and return green or red once main's checks on sha finish; None while any is pending."""
    gate.fetch()
    runs = gate.check_runs(sha)
    covered = checks_cover(gate, sha, runs, [name for name in names if name != MACOS_CHECK])
    mac_sha, runs[MACOS_CHECK], verdict, attempt = macos_result(gate, sha, runs, receipt)
    states = {name: outcome(runs.get(name)) for name in names}
    alone = not any(state in ("failure", "cancelled") for name, state in states.items() if name != MACOS_CHECK)
    states[MACOS_CHECK] = macos_wait(gate, sha, receipt, mac_sha, runs[MACOS_CHECK], verdict, attempt, alone)
    failing = [name for name, state in states.items() if state in ("failure", "cancelled")]
    if not failing and set(states.values()) != {"success"}:
        say(f"main {sha[:12]}: " + " ".join(f"{name}={state}" for name, state in states.items()))
        return None
    state = "red" if failing else "green"
    # the check-run ids that made sha red: a rerun makes new ones, so `verify <sha>` can tell a newer attempt
    failed_runs = {name: runs[name].get("id") for name in failing}
    macos = {"macos_covered_by": mac_sha} if mac_sha != sha else {}
    macos |= {"checks_covered_by": covered} if covered else {}
    if MACOS_CHECK in failing:
        macos |= {"macos_red": mac_sha, "suspects": macos_suspects(gate, mac_sha)}
    receipt.pop("macos_rerun_stopped", None)  # settled: a stop of an earlier poll no longer holds
    if keyed_receipt(sha, receipt) and "admission_terminal" not in receipt:
        mac = runs[MACOS_CHECK] or {}
        actual = mac.get("head_sha")
        cover = actual if (actual == mac_sha and mac.get("status") == "completed"
                           and mac.get("conclusion") in ("success", "failure") and verdict in ("green", "red")) else None
        receipt["admission_terminal"] = {"state": state, "required_check_conclusions": states, "macos_covered_by": cover}
    gate.state.write_receipt(sha, {
        **receipt, **macos, "state": state, "failing": failing, "failed_runs": failed_runs, "finished_at": time.time()
    })
    with gate.state.locked():
        gate.state.project(sha, {**receipt, "state": state})
    say(f"main {sha[:12]} (#{receipt['pr']}) {state}" + (f": {', '.join(failing)}" if failing else "")
        + (f"; macOS from {mac_sha[:12]}" if mac_sha != sha else "")
        + "".join(f"; {workflow} from {commit[:12]}" for workflow, commit in covered.items())
        + (f"; macOS red range: {', '.join(f'#{n}' for n in macos['suspects'])}" if "suspects" in macos else ""))
    return state


def wait_main(gate: Gate, receipts: dict[str, dict], states: dict[str, str | None]) -> None:
    """Poll until every verifying receipt is green or red, updating states as each one settles."""
    pending = [sha for sha, state in states.items() if state == "verifying"]
    names = list(dict.fromkeys([*required_checks(gate), MACOS_CHECK, MAIN_PY312_CHECK])) if pending else []
    while pending:
        for sha in list(pending):
            states[sha] = poll_once(gate, sha, receipts[sha], names) or "verifying"
            if states[sha] != "verifying":
                pending.remove(sha)
        if pending:
            gate.sleep(gate.args.github_poll_seconds)


def newer_attempt(gate: Gate, sha: str, receipt: dict) -> bool:
    """True when a check that made sha red has a newer check run on main; a receipt with no record may have one."""
    recorded = receipt.get("failed_runs")
    if recorded is None:
        return True
    runs = gate.check_runs(sha)
    return any((runs.get(name) or {}).get("id") != run_id for name, run_id in recorded.items())


def verify(gate: Gate, shas: list[str]) -> int:
    """Verify main on each merge commit (the caller holds their verifier locks) until green or red.
    Red wins: once any receipt is red, a stop before the rest finish still exits MAIN_RED."""
    receipts = {sha: gate.state.receipt(sha) or {} for sha in shas}
    with gate.state.locked():
        for sha, receipt in receipts.items():
            gate.state.project(sha, receipt)
    states = {sha: receipt.get("state") for sha, receipt in receipts.items()}
    for sha, state in states.items():
        if state == "red" and newer_attempt(gate, sha, receipts[sha]):
            states[sha] = "verifying"
            say(f"main {sha[:12]} (#{receipts[sha]['pr']}) red on an older CI attempt; checking the newer one")
        elif state in TERMINAL:
            say(f"main {sha[:12]} (#{receipts[sha]['pr']}) already {state} {', '.join(receipts[sha].get('failing', []))}")
    try:
        wait_main(gate, receipts, states)
    except GateExit as error:
        if "red" not in states.values():
            raise
        unsettled = list(states.values()).count("verifying")
        say(f"{error}; main red, {unsettled} receipt(s) not verified yet: re-run verify")
    return MAIN_RED if "red" in states.values() else 0


def verify_held(gate: Gate, sha: str, fd: int) -> int:
    try:
        return verify(gate, [sha])
    finally:
        os.close(fd)


def settle_merging(gate: Gate, held: dict[str, int], skipped: set[str]) -> None:
    """Settle every merging receipt whose run is gone; hold the verifier lock of each merge it finds."""
    for key, receipt in gate.state.receipts().items():
        if receipt["state"] != "merging" or gate.state.receipt(key) is None:
            continue  # gone: an earlier receipt of the same PR settled it
        with gate.state.locked():
            pr_fd = try_flock(gate.state.pr_lock(receipt["pr"]))
        if pr_fd is None:
            say(f"#{receipt['pr']} has a live gate run; it owns receipt {key}")
            skipped.add(key)
            continue
        try:
            sha, fd = reconcile(gate, receipt["pr"], gate.read_pr(receipt["pr"])) or (None, None)
        except Owned as error:
            say(str(error))
            skipped.add(error.sha)
            continue
        finally:
            os.close(pr_fd)
        if sha:
            held[sha] = fd


def adopt_pending(gate: Gate, held: dict[str, int], skipped: set[str], *, quiet: bool = False) -> None:
    for key, receipt in gate.state.receipts().items():
        if receipt["state"] != "verifying" or key in held or key in skipped or not re.fullmatch(r"[0-9a-f]{40}", key):
            continue
        fd = adopt(gate, key)
        if fd is None:
            if not quiet:
                say(str(Owned(gate, key)))
            skipped.add(key)
        elif (gate.state.receipt(key) or {}).get("state") == "verifying":
            held[key] = fd
        else:
            # The old owner finished after our scan. Do not reopen its terminal result.
            os.close(fd)


def verify_command(gate: Gate) -> int:
    with gate.state.locked():  # as in status: one prune at a time
        gate.state.prune()
        gate.state.maintain_admissions(QUEUE_GRACE_SECONDS)
    sha = gate.args.sha
    if sha:
        if (gate.state.receipt(sha) or {}).get("state") in (None, "merging"):
            raise GateExit(USAGE, f"no merge receipt for {sha}; `verify` without a sha settles merging receipts")
        fd = adopt(gate, sha)
        if fd is None:
            raise Owned(gate, sha)
        return verify_held(gate, sha, fd)
    held: dict[str, int] = {}
    skipped: set[str] = set()
    try:
        settle_merging(gate, held, skipped)
        adopt_pending(gate, held, skipped)
        if not held and skipped:
            raise GateExit(USAGE, "duplicate: every pending receipt has a live owner")
        if not held:
            say("no receipt left to verify")
            return 0
        return verify(gate, list(held))
    finally:
        for fd in held.values():
            os.close(fd)


def resume_train_member(gate: Gate, pending: tuple[str, dict]) -> int:
    gate.admission_key = next(m["admission_key"] for m in bindings(pending[1]) if m["pr"] == gate.pr)
    while True:
        with gate.state.locked():
            record = gate.state.admission(gate.admission_key)
            committed = gate.state.committed(key=gate.admission_key)
        if record and record["state"] in TERMINAL:
            return admission_exit(gate, record)
        if committed is None:
            raise GateExit(PENDING, "train admission changed while settling; run verify")
        if (result := follow_admission(gate, committed)) is not None:
            return result
        try:
            gate.sleep(gate.args.poll_seconds)
        except Deadline as error:
            raise GateExit(PENDING, "admission merge in flight; run verify") from error


def run(gate: Gate) -> int:
    pr = gate.read_pr()
    if history := closed_train(gate, pr):
        while (result := follow_admission(gate, history)) is None:
            gate.sleep(gate.args.poll_seconds)
        return result
    with gate.state.locked():
        pending = gate.state.committed(pr=gate.pr)
    if pending and pending[1]["pr"] != gate.pr:
        pr_fd = claim(gate)
        try:
            return resume_train_member(gate, pending)
        finally:
            os.close(pr_fd)
    if not merged_sha(pr) and gate.args.head and pr["head"]["sha"] != gate.args.head:
        raise GateExit(REFUSED, f"head moved to {pr['head']['sha'][:12]}, expected {gate.args.head[:12]}")
    # before claim: a refused run must not take over a hold and then leave its place, nor hold the merge lock
    mac_head = None
    if not merged_sha(pr):
        mac_head = macos_precondition(gate, pr)
        macos_hold(gate, pr["head"]["sha"], mac_head)
    fix = None
    if gate.args.red_main_fix and not merged_sha(pr):
        try:
            fix = red_main_fix(gate, pr["head"]["sha"])
        except GateExit as error:  # before claim: a hold of this PR keeps its place, and the caller must keep it
            if error.code != REFUSED:
                raise
            raise GateExit(NOT_ADMITTED, f"--red-main-fix refused: {error}; re-run without it to queue in normal "
                                         "order") from error
    pr_fd = claim(gate)
    gate.args.lane = gate.args.lane or "unknown"
    try:
        mine = [r for r in gate.state.receipts().values() if r["state"] == "merging" and r["pr"] == gate.pr]
        if mine and merged_sha(pr) is None:
            pr = gate.read_pr()  # the read before claim may predate the merge call of the run that held the pr lock
        adopted = reconcile(gate, gate.pr, pr)
        if adopted:
            gate.merged = True
            gate.deadline = min(gate.deadline, time.monotonic() + gate.args.deadline_min * 60)  # verify like a merge
            return handoff_verification(gate, *adopted, pr_fd=pr_fd)
        with gate.state.locked():
            join_queue(gate, mac_head, fix, gate.args.head or pr["head"]["sha"])
        expected = gate.args.head
        fresh = None
        while True:
            settled = wait_turn(gate, expected or pr["head"]["sha"])
            if settled is not None:
                return settled
            try:
                if lost_priority(gate, fresh):
                    continue
                formed = form_train(gate)
                if formed:
                    train = merge_train(gate, *formed)
                else:
                    fix_head = gate.entry.get("red_main_fix", {}).get("fix_head")
                    fresh = merge_solo(gate, expected or fix_head, mac_head)
            finally:
                gate.release()
            if formed:
                return finish_train(gate, train)
            if fresh is None:
                break
            wait_parked_macos(gate, fresh)
            expected = mac_head = fresh
        gate.sleep(gate.args.github_poll_seconds)  # shared api budget: one PR read a poll after the merge
        pr = gate.read_pr()
        if merged_sha(pr) is None:
            raise GateExit(PENDING, "merge commit not visible yet")
        return handoff_verification(gate, *reconcile(gate, gate.pr, pr), pr_fd=pr_fd)
    except GateExit as error:
        if gate.admission_key:
            with gate.state.locked():
                if gate.state.committed(key=gate.admission_key):
                    if not gate.merge_started and not gate.merged:
                        raise GateExit(PENDING, "admission merge in flight; run verify") from error
                elif not gate.merged and not gate.merge_started:
                    queued = any(same_admission(gate.entry, e) for e in gate.state.queue())
                    if error.code <= 128 or not queued:
                        gate.state.terminal(gate.entry, "abandoned", reason=str(error), exit_code=error.code)
        raise
    finally:
        os.close(pr_fd)


def start_verifier(gate: Gate, held: dict[str, int], log, *extra_fds: int) -> subprocess.Popen:
    """Transfer the same locked open files, not the lock paths, across process creation."""
    command = [
        sys.executable, os.path.abspath(__file__), "--state-dir", str(gate.state.root.absolute()),
        "verify-worker", f"--budget={gate.remaining()}",
        f"--github-poll-seconds={getattr(gate.args, 'github_poll_seconds', 60.0)}",
        f"--rate-limit-seconds={getattr(gate.args, 'rate_limit_seconds', 300.0)}",
        *(f"{sha}:{fd}" for sha, fd in held.items()),
    ]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            pass_fds=(*held.values(), *extra_fds), start_new_session=True)


def verify_worker(gate: Gate) -> int:
    shas = []
    for item in gate.args.held:
        sha, _, raw_fd = item.partition(":")
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise GateExit(USAGE, "bad inherited verifier lock key")
        fd = int(raw_fd)
        if not os.path.samestat(os.fstat(fd), gate.state.verifier_lock(sha).stat()):
            raise GateExit(USAGE, f"wrong inherited verifier lock for {sha}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_verifier_pid(fd)
        shas.append(sha)
    gate.deadline = time.monotonic() + gate.args.budget
    say(f"verifying main in pid {os.getpid()}: {', '.join(shas)}")
    gate.sleep(0)  # do not start an external call on an exhausted budget
    return verify(gate, shas)


def handoff_verification(gate: Gate, sha: str, fd: int, pr_fd: int | None = None) -> int:
    path = gate.state.path(f"receipts/{sha}.log")
    # Keep waiting for the normal exit code and output, but the child never writes to our pipe or terminal.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with contextlib.ExitStack() as stack:
        try:
            with tmp.open("wb") as writer:
                # Replace rather than truncate: the previous caller may still be reading its worker's log.
                os.replace(tmp, path)
                reader = stack.enter_context(path.open("r", errors="replace"))
                proc = start_verifier(gate, {sha: fd}, writer, *((pr_fd,) if pr_fd is not None else ()))
        finally:
            os.close(fd)
            tmp.unlink(missing_ok=True)
        while True:
            try:
                code = proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                code = None
            print(reader.read(), end="", flush=True)
            if code in (0, MAIN_RED):
                return code
            if code is not None:
                raise GateExit(PENDING, f"verifier exited {code} (log: {path})")


def recover_verification(gate: Gate) -> None:
    """Start at most one recovery batch, without holding state.lock or waiting for CI."""
    batch_fd = try_flock(gate.state.path("verify-recovery.lock"))
    if batch_fd is None:
        return
    held: dict[str, int] = {}
    path = gate.state.path("verify-recovery.log")
    try:
        if path.exists() and time.time() - path.stat().st_mtime < RECOVERY_COOLDOWN_SECONDS:
            return
        adopt_pending(gate, held, set(), quiet=True)
        if held:
            with path.open("wb") as log:
                proc = start_verifier(gate, held, log, batch_fd)
            print(f"verification recovery started (pid {proc.pid}, log: {path})")
    except OSError as error:
        say(f"could not start verification recovery: {error}; run verify")
    finally:
        for fd in held.values():
            os.close(fd)
        os.close(batch_fd)


def receipt_owner(gate: Gate, key: str, receipt: dict) -> str:
    if receipt["state"] == "merging":
        return "live run" if gate.state.live(receipt["pr"]) else "no run: verify settles it"
    fd = try_flock(gate.state.verifier_lock(key))
    if fd is None:
        return f"verifier pid {verifier_pid(gate, key)}"
    os.close(fd)
    return "no verifier: see verify-recovery.log or run verify"


def status(gate: Gate) -> int:
    with gate.state.locked():
        gate.state.prune()
        gate.state.maintain_admissions(QUEUE_GRACE_SECONDS)
        owner = gate.state.lock_owner()
        if owner is None:
            print("held: free")
        else:
            print(f"held: {owner.get('pr', '?')} {owner.get('lane', '?')} {int(owner.get('taken_at', 0))}")
        print("queue:")
        now = time.time()
        for index, entry in enumerate(gate.state.queue(), 1):
            liveness = "live" if gate.state.live(entry["pr"]) else "dead"
            waiting = ", waiting for macOS" if entry.get("macos_wait") else ""
            print(f"{index}. #{entry['pr']} ({entry.get('lane', '?')}) {liveness}, "
                  f"seen {now - entry['seen_at']:.0f}s ago{waiting}")
        if owner is not None:
            print(f"owner: {owner.get('kind', 'run')} pid {owner.get('pid', '?')}")
    recover_verification(gate)
    print("receipts:")
    for key, receipt in gate.state.receipts().items():
        if receipt["state"] not in TERMINAL:
            print(f"{key} {receipt['state']} #{receipt['pr']} ({receipt.get('lane') or '?'}) "
                  f"{receipt_owner(gate, key, receipt)}")
    return 0


def leave(gate: Gate) -> int:
    with gate.state.locked():
        queue = gate.state.queue()
        entry = next((e for e in queue if e["pr"] == gate.pr), None)
        if gate.state.committed(pr=gate.pr):
            raise GateExit(PENDING, "admission merge already in flight; run verify")
        if entry:
            gate.state.terminal(entry, "abandoned", reason="left the queue", exit_code=REQUEUE)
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
        if not gate.state.live(gate.pr) and gate.state.committed(pr=gate.pr):
            raise GateExit(PENDING, "admission merge already in flight; run verify")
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

    try:
        with gate.state.locked():
            join_queue(gate)
            waiting = turn_once(gate)
        while waiting is not None:
            gate.sleep(gate.args.poll_seconds)
            with gate.state.locked():
                if idle() > gate.args.queue_grace_seconds:
                    say(f"#{gate.pr} not refreshed by take; left the queue")
                    return 0
                waiting = turn_once(gate)
        say(f"#{gate.pr} took the merge lock")
        while idle() <= gate.args.hold_seconds:
            gate.sleep(gate.args.poll_seconds)
            gate.self_check()
        say(f"#{gate.pr} not renewed")
        return 0
    finally:
        if gate.admission_key:
            with gate.state.locked():
                owner = gate.state.lock_owner() or {}
                queue = gate.state.queue()
                row = next((e for e in queue if same_admission(gate.entry, e)), None)
                # A takeover has already transferred the row without hold_pid.
                if ((row is not None and row.get("hold_pid") == os.getpid())
                        or (row is None and owner.get("nonce") == gate.nonce)):
                    gate.state.terminal(gate.entry, "abandoned", reason="hold ended", exit_code=REQUEUE)
                    if row is not None:
                        gate.state.write_queue([e for e in queue if e is not row])
        gate.release()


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
    run_parser.add_argument("--red-main-fix", action="store_true",
                            help="queue ahead of every non-fix entry: main is red and the PR changes a failing test")
    run_parser.add_argument("--queue-max-min", type=float, default=180.0,
                            help="bound on the time without the merge lock (queued or parked for macOS)")
    verify_parser = commands.add_parser("verify", help="verify main's checks on merge commits with receipts")
    verify_parser.add_argument("sha", nargs="?", help="one merge sha; default: every pending receipt")
    worker_parser = commands.add_parser("verify-worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("--budget", type=float, required=True)
    worker_parser.add_argument("--github-poll-seconds", type=float, required=True)
    worker_parser.add_argument("--rate-limit-seconds", type=float, required=True)
    worker_parser.add_argument("held", nargs="+")
    # test-only intervals; the defaults are the shared GitHub polling rules
    for sub, flags in (
        (run_parser, (("--poll-seconds", 5.0), ("--github-poll-seconds", 60.0), ("--rate-limit-seconds", 300.0),
                      ("--macos-wait-seconds", 2400.0), ("--queue-grace-seconds", QUEUE_GRACE_SECONDS))),
        (verify_parser, (("--github-poll-seconds", 60.0), ("--rate-limit-seconds", 300.0))),
    ):
        sub.add_argument("--deadline-min", type=float, default=50.0)
        for flag, default in flags:
            sub.add_argument(flag, type=float, default=default, help=argparse.SUPPRESS)
    commands.add_parser("status", help="show the lock holder, the queue, and pending receipts")
    cover_parser = commands.add_parser("macos-cover", help="exit 0 when green macOS on an earlier head covers head")
    cover_parser.add_argument("pr", type=int)
    cover_parser.add_argument("head")
    # a rate-limit wait outlasts the deadline: it exits 3, and the workflow runs macOS
    cover_parser.set_defaults(deadline_min=5.0, rate_limit_seconds=300.0)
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
        for flag, default in (("--poll-seconds", 5.0), ("--queue-grace-seconds", QUEUE_GRACE_SECONDS), ("--hold-seconds", 2700.0)):
            sub.add_argument(flag, type=float, default=default, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "verify" and args.sha and not re.fullmatch(r"[0-9a-f]{40}", args.sha):
        parser.error("verify takes a full 40-character merge sha")
    if args.command in ("run", "verify") and not 0 < args.deadline_min * 60 < MAX_DEADLINE_SECONDS:
        parser.error(f"--deadline-min must be above 0 and below {MAX_DEADLINE_SECONDS // 60}")
    if args.command == "verify-worker" and not -MAX_DEADLINE_SECONDS < args.budget < MAX_DEADLINE_SECONDS:
        parser.error("invalid inherited verifier budget")
    if args.command == "run" and not args.queue_max_min > 0:
        parser.error("--queue-max-min must be above 0")
    return args


def stop(signum: int, _frame: object) -> None:
    raise GateExit(128 + signum, f"stopped by signal {signum}")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    gate = None
    try:
        if args.state_dir is None:
            args.state_dir = default_state_dir()
        gate = Gate(args)
        if args.command in ("run", "verify", "verify-worker", "hold"):
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
        commands = {"run": run, "verify": verify_command, "verify-worker": verify_worker,
                    "hold": keep_hold, "take": take, "renew": renew,
                    "release": release, "leave": leave, "status": status, "macos-cover": cover_command}
        return commands[args.command](gate)
    except GateExit as error:
        if gate is not None and gate.merged:
            error = GateExit(PENDING, f"{error}; merged, main not verified yet: run verify")
        elif args.command in ("verify", "verify-worker") and error.code != USAGE:  # refused, requeue, or a signal
            error = GateExit(error.code if error.code > 128 else PENDING, f"{error}; main not verified yet: re-run verify")
        elif gate is not None and gate.merge_started:
            error = GateExit(error.code, f"{error}; merge may have landed: the next run or verify settles its receipt")
        elif error.code > 128:
            error = GateExit(error.code, f"{error}; no merge started")
        say(f"exit {error.code}: {error}")
        return error.code
    except Exception as error:  # a bug after the merge must not report the merged PR as refused
        if gate is None or not gate.merged:
            raise
        print(f"merge-gate: unexpected {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        say(f"exit {PENDING}: unexpected error; merged, main not verified yet: run verify")
        return PENDING


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
