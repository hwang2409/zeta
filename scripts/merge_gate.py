#!/usr/bin/env python3
"""Fail-closed merge gate for protected main: one merge at a time per clone.

usage:
  merge_gate.py run <pr> [--lane <lane>] [--head <sha>] [--red-main-fix | --macos-revert]
                     [--deadline-min 50] [--hold-cap-min 240] [--queue-max-min 180]
  merge_gate.py verify [<merge-sha>] [--deadline-min 50]
  merge_gate.py status
  merge_gate.py leave <pr>
  merge_gate.py take <pr> <lane> | renew <pr> | release <pr>
  merge_gate.py repair-macos

`run` waits in a FIFO queue, takes the merge lock, merges a gate train (below; a run
without --head and a fix brings the PR up to date with main instead), waits for the required
checks and `merge resolution`, verifies everything again, and merges with
`gh pr merge --merge --match-head-commit`.
Ownership is a kernel flock on an open file: a killed process frees it, and
nothing takes over a live holder.

Optimistic macOS (ZETA-639): no PR waits for macOS. A 30-day audit found every
PR and main macOS red to be a test timing flake or a test-environment bug, none a
macOS-only product bug. PR macOS runs only when the red-main hold below asks for it (it adds the
`macos-run` label; a push or a lane's `macos` label starts none, ZETA-643), as
advisory signal; the gate never reads it except for that hold. Main
runs the full macOS suite after each merge: `verify` settles it, names the
suspects of a red, and `repair-macos` reverts a confirmed red range.

Gate trains (ZETA-643): every turn of a `run --head` is a gate train. The run that takes the merge lock (the
driver) merges every ready `run --head` entry in queue order, itself first when it is ready, at most MAX_TRAIN, as
one PR, train/gate-<n>: a --no-ff merge of each head onto origin/main made with git merge-tree and commit-tree,
so no checkout is touched. A train of one is a train. A hold, a run without --head (a solo turn: update-branch,
then the PR's own checks), and a fix never ride. Ready: open at the queued head, required checks green on it,
not held by red main macOS. A driver that is not ready keeps its queue place and drives the train without
itself; with nothing ready it scans again after IDLE_POLLS github polls, and meanwhile a hold or solo run behind
it may take a turn (riding entries wait for its scan). A queued entry whose head moved, whose PR closed, or whose
required checks failed exits 1 and leaves the queue (its own fault); `run --head` on a head with a failed
required check exits 1 before it joins, and a pending head joins and rides once green. A member that needs a
hand merge exits 4; a second WRITER_EPOCH bumper stays queued. The driver waits for the required checks and
`merge resolution` on the train, re-reads every member, merges the train PR, comments on each source PR and
closes it. Members wait for their own admission record and exit like a merged run (0, 5, or 6); a member's
caller that died or re-ran with the same --head keeps its place in the train. While a train runs it owns its
members' admissions: a member run that stops (a signal, its queue bound, a crash) records `run_stopped` on its
admission and exits with its own code, and the train still merges it (a re-run with the same --head follows it);
one that does not merge keeps its queue place. Only a withdrawal ends a member's admission mid-train: `leave`, a
re-run with a new head, or a moved PR head (exit 1). The driver closes that train unmerged and rebuilds it without
the withdrawn members in the same lock hold, with a new CI round.
A red train is split, inside the same lock hold: its failed jobs are rerun once when every workflow run of the train head
completed (a flake; once per hold), then
the first half by queue order is rebuilt on main and tested again, recursively; the cut half keeps its queue
places and rides the next turn. A single red member exits 1 and leaves the queue. When a half merges, the members
of the last red round that did not merge hold the red: they keep a `suspect` mark, and the next turn tests only
their first half, with no rerun (a new head drops the mark). Each round gets a fresh --deadline-min hold bound,
all rounds together at most --hold-cap-min. Any other failure before the merge, and a refused merge call that the
train PR shows did not land, fails closed: the train PR is closed, a driver whose head moved exits 1, and every
other member exits 3 with its queue place kept.
Each lock hold writes one turn record, receipts/turns/<lock time>-<pr>-<pid>.json: lock wait, the entries it
found ready or not, every train round (members, build, CI queued and running, rerun, result, merge time), and the
merge sha (main verification: its receipt's merged_at to settled updated_at).

Queue places (ZETA-643): a live run's entry leaves the queue only by its own run, an explicit `leave`, or the
driver of a train that merged it; a turn drops an entry only once its run is gone (its pr lock is free) and a
train merged or dropped it, or it was not seen for --queue-grace-seconds. Each removal is recorded on the entry's
admission (`queue_removed`: pr, pid, command, reason). A dead entry keeps its place but never blocks the lock:
the first live entry takes it. A run that exits 3 while the queue still holds its own entry, or while it holds
the merge lock (a bound, a train that failed closed, github unreachable), keeps its joined_at in places.json; the
next run or hold of the same PR within 24 h takes it back once and queues in that FIFO place. A waiting run whose
entry is gone (a `leave`, also one of a gate before ZETA-643) or that a re-run superseded keeps no place. One
malformed entry is dropped alone, never the whole queue, and only an entry with an active admission that no
merge holds rides a train (an entry of a gate before ZETA-618 has none).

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
red_main, red_check, matched, and fix_head.

macOS revert (ZETA-639): `repair-macos` is one pass of the protected revert controller in
scripts/merge_gate_repair.py (a host timer runs it; see that module). For a confirmed red main macOS it opens one
same-repo PR whose tree is the exact rollback of the range's members its failing tests reach and keeps one `run <pr> --head <h> --macos-revert`
alive for it. That run is admitted (else exit 7) only on the controller's proposed intent, the intent's branch,
main macOS still red from that red after that boundary (macos_streak), and the exact tree; it then queues as a
fix, never rides a train, passes the macOS file hold (not branch protection), waits for the required checks and
`merge resolution` on the exact head, and right before the merge re-reads main macOS and the tree with no wait;
any change refuses (exit 1), never a normal merge.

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
  order). Each member has its own `pr` (integer) and `head` (full SHA string).
  A member `macos_covered_by` exists only in receipts written before pre-merge
  macOS was removed; readers ignore it. Members inherit the outer merge SHA and
  state; they have no separate SHA-keyed receipts. Non-train receipts omit these
  train fields. Additional diagnostic fields may be present.
- `admission_key`: from ZETA-618 on, a solo receipt has it at the top level and each
  train member has its own (a train's top level has none). It names the admission file below.

Admission read contract (ZETA-618): every queue entry (each `run` and each hold) and so every
train member gets a fresh `admission_key` (32 lowercase hex) when it joins; no later admission
of the gate reuses it. `receipts/admissions/<admission_key>.json` holds that one admission's
outcome, written only by the gate under its state lock; a later run of the same PR gets a new
key and never rewrites an earlier file (one exception: a re-run with the same `--head` of a member
of the gate train that is running continues that member's admission). `state` is `active` until
the first terminal result: `green` or `red` (the merge's main result) or `abandoned` (merged
nothing). The admission keeps its first terminal result: when the merge receipt changes later
(`verify <sha>` turns a red receipt green on a newer CI attempt), the admission stays as it was.
A terminal file stays for 14 days after `terminal_at`, whether or not its merge receipt is pruned.
- `schema_version` (1), `admission_key`, `pr`, `kind` (`run` or `hold`), `lane`, `admitted_at`.
- `head`: the reviewed head the run was admitted with (its `--head`, else the PR head when it
  joined); null for a hold. `merge_head`: the head that merged (a solo run's final head).
- `merge_sha`: null until the merge commit is known; then set while `state` is still `active`
  (main checks and macOS pending). `train_pr` and `train`: set for a train member.
- `required_check_conclusions` (check name to `success`, `failure`, `cancelled`, `pending`, ...)
  with `checks_sha`: for a merge, main's settled checks on `merge_sha` (with macOS and py3.12);
  else the last required checks the admission waited on, or `{}`.
- `macos_covered_by`: the commit whose completed main macOS run settled macOS for `merge_sha`,
  read from that run's own head SHA, or null. `macos_exact_sha` is true only when it equals
  `merge_sha`. `macos_coverage`: `pending` (merged, unsettled), `exact`, `later`, or `unknown`.
- `terminal_at`; for `abandoned` also `exit_code` and `reason`.

Coalesced main macOS: a merge commit with no macOS result of its own (missing or
cancelled before it ran) settles from the nearest later first-parent main commit
with a completed one (`macos_covered_by`); only a completed success is green. A
red macOS names every PR in its range (from the last commit with its own macOS
result, exclusive) in `suspects`, and until a later main commit has green macOS
`run` refuses PRs that change a test file the red job failed, unless the PR head
is green on macOS itself (one read of its `pytest (macos-latest)` check with no
wait). With no macOS result on that head the gate starts one run (it removes and
re-adds the `macos-run` label, once per head, recorded in macos-request-<head>.json)
and refuses: re-run once it is green. Every other check is the commit's own
result, unless its workflow (`CI`, or `CI py3.12` for `pytest (ubuntu-latest)`) never ran jobs
on the commit: no run 20 min after it landed, or every run ended
startup_failure, completed with no jobs, or sat queued with no jobs over 20 min.
Then the nearest later first-parent main commit with those checks all green
covers them (`checks_covered_by`); a red or missing later result never covers.
`run` has two clocks. --queue-max-min bounds its time without the merge lock (queued) and
pauses while it holds the lock; past it the run exits 3 before taking the lock, with the reason in an `abandoned`
receipt and its queue place kept for a re-run. --deadline-min (the lock-hold bound) restarts at each lock
acquisition (and at each gate train round) and covers the update, checks, train, and merge (past it: exit 3,
"lock-hold bound reached").
It pauses while the required checks wait only for a runner (ZETA-643: every unfinished one queued or not created
yet, no check run on the commit in progress, advisory macOS aside), read from the check runs each poll already
loads: a backlogged GitHub Actions does not void a train whose CI has not started, and the lock stays held because
strict branch protection would make the train stale if another merge went first. --hold-cap-min (HOLD_CAP_MIN, 240)
bounds the whole hold, every round and pause included: the wall-clock starvation backstop (past it: exit 3,
"lock-hold cap reached", naming the checks still queued).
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
3 requeue (deadline, left the queue, github unreachable:
no parseable reply or a 5xx); 4 update-branch hit a conflict that needs a
merge by hand; 5 merged, main not verified yet (deadline, github error,
another verifier, or an unexpected error, named on stderr): re-run verify; 6 merged and main red (red wins: 6 even when
a deadline, github error, or signal stops the wait for other receipts);
7 --red-main-fix or --macos-revert not admitted, before the queue: the PR's hold, if any, keeps
its place, so the caller must not release it;
128+N stopped by signal N (5 once merged). Exits 1, 3, and 128+N merge nothing unless the
message says the merge call had started: then it may have landed, and the
next run or verify settles its receipt from the PR state.
A cancelled required run is rerun at most twice before the merge, but a
whole-run cancel leaves the aggregate checks skipped, which is a failure:
exit 1 (fail-closed). On main a cancelled check is red; nothing is cancelled
there. One exception on main: a failed macOS run whose only unfinished
shards GitHub never ran (cancelled, no runner, no step, and GitHub's exact
annotation "The job was not acquired by Runner of type hosted even after
multiple attempts") gets those jobs rerun once per run, while its commit is
the main tip: a rerun that again finds no runner is no result, and a later
commit's run covers it. A rerun the gate could not poll for before its
deadline is not made, and the receipt names why (`macos_rerun_stopped`). A shard with a failed test, a timeout, or any other
cancel keeps the run red with no rerun. Each rerun is listed in the receipt
(`macos_reruns`: run, attempt, jobs, at) of the merge commit, bounded by the
verification deadline; main verification waits for the rerun's result.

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
A requested PR macOS run covers the platform subset (tests/support/platform_marks.py)
plus every test file the PR changes, not the full suite (ZETA-470); its
aggregate check passes only when every shard passed.
Standard library only, so it runs without the zeta install.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import fcntl
import importlib.util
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


def _load_ci_facts():
    name = "_merge_gate_ci_facts"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().parents[1] / "src/zeta/fleet_board/_ci_facts.py"
        spec = importlib.util.spec_from_file_location(name, path) if path.is_file() else None
        if spec is None or spec.loader is None:
            print(f"merge-gate: missing {path}; merge main into this checkout before running merge_gate.py",
                  file=sys.stderr, flush=True)
            raise SystemExit(USAGE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


_CI_FACTS = _load_ci_facts()
RECEIPT_SCHEMA_VERSION = 1
RECEIPT_STATES = ("merging", "verifying", "green", "red", "abandoned")
ADMISSION_SCHEMA_VERSION = 1
ADMISSION_STATES = ("active", "green", "red", "abandoned")
ADMISSION_KEY = re.compile(r"[0-9a-f]{32}")
# the one label that starts PR macOS (ci-macos-label.yml); only request_macos adds it, so a lane's `macos` label
# starts nothing and the few macOS slots stay free for main macOS and the required Linux jobs (ZETA-643)
MACOS_RUN_LABEL = "macos-run"
MACOS_CHECK = _CI_FACTS.MACOS_CHECK
MACOS_SHARD_PREFIX = _CI_FACTS.MACOS_SHARD_PREFIX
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
REPO = "repos/{owner}/{repo}"
MAX_DEADLINE_SECONDS = 3600
MAX_CANCELLED_RERUNS = 2
HEAD_MOVE_POLLS = 5
# check-run statuses of a job no runner has taken yet (ZETA-643: the lock-hold bound pauses on them)
RUNNER_WAIT = ("queued", "waiting", "pending", "requested")
MERGE_RESERVE_SECONDS = 90  # time left needed to start the final checks and the merge call
LOCK_RETRY_SECONDS = 0.05
STOP_SECONDS = 30.0  # bound for a hold to start or to stop after SIGTERM
HOLD_INTERVALS = ("poll_seconds", "queue_grace_seconds", "hold_seconds")  # take passes them to its hold
MAX_TRAIN = 8  # PRs one gate train merges at most
HOLD_CAP_MIN = 240  # one lock hold with all its train rounds; each round gets a fresh --deadline-min
IDLE_POLLS = 5  # a driver that found nothing ready scans again after this many github polls
TURN_SCHEMA_VERSION = 1
MERGE_RESOLUTION_CHECK = "merge resolution"  # not required on main; a gate train waits for it too
EPOCH_FILE = "src/zeta/storage_format.py"  # two PRs that each bump WRITER_EPOCH never share a train
EPOCH_LINE = re.compile(r"^WRITER_EPOCH: Final = (\d+)$", re.MULTILINE)
RECEIPT_KEEP_SECONDS = 14 * 86400
PLACE_KEEP_SECONDS = 86400  # a re-run this soon after a non-fault exit 3 takes back its original queue place
RECOVERY_COOLDOWN_SECONDS = 300
TERMINAL = ("green", "red", "abandoned")
# repair-macos (ZETA-639): intent phases; the last eight are terminal for their red commit
REPAIR_PHASES = ("observed", "confirming", "confirmed", "proposed", "unreproduced", "inconclusive", "unattributed",
                 "conflict", "blocked", "closed", "merged", "superseded")
REPAIR_OPEN = ("observed", "confirming", "confirmed", "proposed")
CONFIRM_BRANCH = "repair/macos-confirm-{red}"


class GateExit(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Deadline(GateExit):
    """A gate sleep would cross its deadline."""


class Left(GateExit):
    """An explicit `leave` ended this admission: exit 3 with no kept queue place."""


def say(message: str) -> None:
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} merge-gate: {message}", flush=True)


def bindings(receipt: dict) -> list[dict]:
    """The admissions a merge receipt merges: a train's members, else the receipt itself."""
    members = receipt.get("members")
    return [m for m in members if isinstance(m, dict)] if isinstance(members, list) else [receipt]


def leaves_queue(record: dict | None) -> bool:
    """A gate train merged this admission, or dropped it for good (a hand merge, a moved head): its queue entry
    goes, by its own run (wait_turn) or, once that run is gone, by the next turn (turn_once)."""
    return bool(record) and bool(record.get("merge_sha") or record.get("leaves_queue"))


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
        (root / "receipts").mkdir(parents=True, exist_ok=True)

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
        """The queue entries. An entry with no int pr is dropped alone, never the whole queue: a run that read []
        exits "left the queue", and its next write erases every other entry. An entry with no usable seen_at (a
        foreign gate version) counts as seen at 0, so only its live pr lock keeps it. A file with no usable entry is
        set aside as malformed."""
        def usable(entry: object) -> bool:
            return isinstance(entry, dict) and isinstance(entry.get("pr"), int)

        entries = []
        for entry in self._read("queue.json", lambda data: isinstance(data, list)
                                and (not data or any(map(usable, data)))) or []:
            if not usable(entry):
                say(f"warning: queue entry with no pr dropped: {json.dumps(entry)[:120]}")
                continue
            if not isinstance(entry.get("seen_at"), (int, float)):
                entry["seen_at"] = 0
            entries.append(entry)
        return entries

    def write_queue(self, queue: list[dict]) -> None:
        self._write("queue.json", queue)

    def removed(self, entry: dict, by: dict, reason: str) -> None:
        """Record who took entry out of the queue and why on its admission record; an entry of a gate before
        ZETA-618 has none, so the remover's log line is its record. Call under state.lock."""
        say(f"#{entry['pr']} removed from the queue by #{by['pr']} ({by['command']}, pid {by['pid']}): {reason}")
        record = self.admission(entry.get("admission_key"))
        if record:
            self._write(f"receipts/admissions/{record['admission_key']}.json", {
                **record, "queue_removed": {**by, "reason": reason, "at": time.time()},
            })

    # Kept places (ZETA-643): a run that joined and then exits 3 for a reason that is not its PR's (a bound, a train
    # that failed closed, github unreachable) keeps its joined_at here. The next join of the same PR within
    # PLACE_KEEP_SECONDS takes it back (one use), so it queues in its original FIFO place; `leave` drops it.

    def places(self) -> dict[str, dict]:
        data = self._read("places.json", lambda data: isinstance(data, dict)) or {}
        return {pr: place for pr, place in data.items() if isinstance(place, dict)
                and isinstance(place.get("joined_at"), (int, float)) and isinstance(place.get("kept_at"), (int, float))
                and time.time() - place["kept_at"] <= PLACE_KEEP_SECONDS}

    def keep_place(self, entry: dict, reason: str) -> None:
        """Keep entry's FIFO place."""
        places = self.places()
        places[str(entry["pr"])] = {"joined_at": entry.get("joined_at", time.time()), "kept_at": time.time(),
                                    "pid": os.getpid(), "reason": reason}
        self._write("places.json", places)

    def take_place(self, pr: int) -> dict | None:
        """Pop pr's kept place, if it has one within PLACE_KEEP_SECONDS (an expired one is dropped)."""
        places = self.places()
        place = places.pop(str(pr), None)
        if place is not None or self.path("places.json").exists():
            self._write("places.json", places)
        return place

    def owner(self) -> dict | None:
        return self._read("owner.json", lambda data: isinstance(data, dict))

    def write_turn(self, name: str, record: dict) -> None:
        """One lock hold's turn record, receipts/turns/<name>.json (diagnostic: nothing reads it back)."""
        self.path("receipts/turns").mkdir(exist_ok=True)
        self._write(f"receipts/turns/{name}.json", {**record, "schema_version": TURN_SCHEMA_VERSION})

    def write_owner(self, owner: dict) -> None:
        self._write("owner.json", owner)

    def receipt(self, key: str) -> dict | None:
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

    def repair(self, red: str) -> dict | None:
        """The repair-macos intent for red main macOS at red: written only by the controller (repair_macos)."""
        return self._read(f"repair/{red}.json", lambda data: isinstance(data, dict) and data.get("red") == red
                          and data.get("phase") in REPAIR_PHASES)

    def repairs(self) -> dict[str, dict]:
        found = {path.stem: self.repair(path.stem) for path in sorted(self.path("repair").glob("*.json"))}
        return {red: intent for red, intent in found.items() if intent}

    def write_repair(self, intent: dict) -> None:
        self.path("repair").mkdir(exist_ok=True)
        self._write(f"repair/{intent['red']}.json", {**intent, "updated_at": time.time()})

    def verifier_lock(self, sha: str) -> Path:
        return self.path(f"receipts/{sha}.lock")

    # Admissions (ZETA-618): every queue entry and train member carries a fresh admission_key; the outcome of that
    # one admission lives in receipts/admissions/<key>.json. Write these only under state.lock.

    def admission(self, key: object) -> dict | None:
        if not isinstance(key, str) or not ADMISSION_KEY.fullmatch(key):
            return None
        return self._read(f"receipts/admissions/{key}.json", lambda data: isinstance(data, dict)
                          and data.get("admission_key") == key and isinstance(data.get("pr"), int)
                          and data.get("state") in ADMISSION_STATES)

    def admissions(self) -> list[dict]:
        found = (self.admission(path.stem) for path in sorted(self.path("receipts/admissions").glob("*.json")))
        return [record for record in found if record]

    def admit(self, pr: int, kind: str, head: str | None, lane: str | None) -> str:
        """A new active admission with a key no earlier admission of this gate used."""
        self.path("receipts/admissions").mkdir(exist_ok=True)
        key = secrets.token_hex(16)
        while self.path(f"receipts/admissions/{key}.json").exists():
            key = secrets.token_hex(16)
        self._write(f"receipts/admissions/{key}.json", {
            "schema_version": ADMISSION_SCHEMA_VERSION, "admission_key": key, "pr": pr, "kind": kind,
            "head": head, "lane": lane, "state": "active", "admitted_at": time.time(), "merge_sha": None,
            "required_check_conclusions": {}, "macos_covered_by": None, "macos_exact_sha": False,
            "macos_coverage": "unknown",
        })
        return key

    def committed_keys(self) -> set[str]:
        """Admission keys of a merge call that started: a merging or verifying receipt names them."""
        return {binding.get("admission_key") for receipt in self.receipts().values()
                if receipt["state"] in ("merging", "verifying") for binding in bindings(receipt)} - {None}

    def _update(self, key: object, facts: dict) -> None:
        record = self.admission(key)
        if record and record["state"] == "active" and any(record.get(k) != v for k, v in facts.items()):
            self._write(f"receipts/admissions/{key}.json", {**record, **facts})

    def observe(self, key: object, sha: str, states: dict[str, str]) -> None:
        """The last required-check conclusions this admission waited on, before any merge."""
        self._update(key, {"checks_sha": sha, "required_check_conclusions": states})

    def landed(self, key: object, sha: str, binding: dict, receipt: dict) -> None:
        """The merge of this admission is on main: macOS and main checks are still pending."""
        self._update(key, {"merge_sha": sha, "merge_head": binding.get("head"), "macos_coverage": "pending",
                           **({"train_pr": receipt["pr"], "train": receipt.get("train")} if "members" in receipt
                              else {})})

    def abandon(self, key: object, code: int, reason: str, *, committed: set[str] | None = None, **facts) -> None:
        """End an active admission that merged nothing. A started merge call is settled by its receipt instead.
        facts: leaves_queue=True when its queue entry goes with it, keeps_place=False after an explicit leave."""
        record = self.admission(key)
        if record is None or record["state"] != "active" or record.get("merge_sha"):
            return
        if key in (self.committed_keys() if committed is None else committed):
            return
        self._write(f"receipts/admissions/{key}.json", {
            **record, "state": "abandoned", "exit_code": code, "reason": reason, "terminal_at": time.time(), **facts,
        })

    def run_stopped(self, key: object, reason: str) -> None:
        """The run of an admission a gate train owns stopped: the train still ends the admission (ZETA-643)."""
        self._update(key, {"run_stopped": {"pid": os.getpid(), "reason": reason, "at": time.time()}})

    def project(self, sha: str, receipt: dict) -> None:
        """Publish a settled merge receipt's result to each admission it merged; the first terminal result wins."""
        if receipt.get("state") not in ("green", "red") or receipt.get("merge_sha") != sha:
            return
        cover = receipt.get("macos_run_sha")
        cover = cover if isinstance(cover, str) and re.fullmatch(r"[0-9a-f]{40}", cover) else None
        for binding in bindings(receipt):
            key = binding.get("admission_key")
            record = self.admission(key)
            if record is None or record["state"] != "active" or record["pr"] != binding.get("pr"):
                continue
            self._write(f"receipts/admissions/{key}.json", {
                **record, "state": receipt["state"], "merge_sha": sha, "merge_head": binding.get("head"),
                **({"train_pr": receipt["pr"], "train": receipt.get("train")} if "members" in receipt else {}),
                "checks_sha": sha, "required_check_conclusions": receipt.get("check_conclusions") or {},
                "macos_covered_by": cover, "macos_exact_sha": cover == sha,
                "macos_coverage": "unknown" if cover is None else "exact" if cover == sha else "later",
                "terminal_at": time.time(),
            })

    def train_keys(self) -> set[str]:
        """Admission keys of the gate train the live merge lock holder is running."""
        keys = (self.lock_owner() or {}).get("train_keys")
        return {key for key in keys if isinstance(key, str)} if isinstance(keys, list) else set()

    def sweep(self) -> None:
        """Abandon every active admission whose gate process is gone, whose merge call never started, and that no
        queue entry (a dead one leaves the queue by its grace) and no running gate train still names."""
        named = {entry.get("admission_key") for entry in self.queue()} | self.train_keys()
        gone = [record for record in self.admissions()
                if record["state"] == "active" and not record.get("merge_sha") and not self.live(record["pr"])
                and record["admission_key"] not in named]
        committed = self.committed_keys() if gone else set()
        for record in gone:
            self.abandon(record["admission_key"], REQUEUE, "no live gate process", committed=committed)

    def macos_request(self, head: str) -> dict | None:
        """The gate's one labeled macOS run request for head (request_macos), if it made one."""
        return self._read(f"macos-request-{head}.json", lambda data: isinstance(data, dict) and data.get("head") == head)

    def write_macos_request(self, pr: int, head: str) -> None:
        self._write(f"macos-request-{head}.json", {"pr": pr, "head": head, "at": time.time()})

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
        """Drop old green and red receipts with their verifier lock (a live verifier keeps its receipt), old
        settled admissions (by terminal_at, after their receipt's result is published to them), old settled
        repair-macos intents, old macOS requests and turn records, and the outcome files gates before ZETA-618
        wrote. Call under state.lock."""
        for path in [*self.root.glob("outcome-*.json"), *self.root.glob("macos-request-*.json"),
                     *self.path("receipts").glob("turns/*.json")]:
            if time.time() - path.stat().st_mtime > RECEIPT_KEEP_SECONDS:
                path.unlink(missing_ok=True)
        for red, intent in self.repairs().items():
            if intent["phase"] not in REPAIR_OPEN and time.time() - intent.get("updated_at", 0) > RECEIPT_KEEP_SECONDS:
                self.path(f"repair/{red}.json").unlink(missing_ok=True)
                self.path(f"repair/{red}.run.log").unlink(missing_ok=True)
        for key, receipt in self.receipts().items():
            self.project(key, receipt)  # a settled result a stopped verifier never published reaches its admissions
            if receipt["state"] in TERMINAL and time.time() - receipt.get("updated_at", 0) > RECEIPT_KEEP_SECONDS:
                fd = try_flock(self.verifier_lock(key))
                if fd is not None:
                    self.drop_receipt(key)
                    self.verifier_lock(key).unlink(missing_ok=True)
                    self.path(f"receipts/{key}.log").unlink(missing_ok=True)
                    os.close(fd)
        for record in self.admissions():
            if record["state"] in TERMINAL and time.time() - record.get("terminal_at", time.time()) > RECEIPT_KEEP_SECONDS:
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
        # two clocks for `run`: deadline bounds the time without the merge lock (--queue-max-min: queued),
        # paused while it holds the lock; hold_deadline (--deadline-min) restarts at each lock
        # acquisition and covers the hold, then the main verification after a merge. Other commands: deadline only.
        # The hold clock pauses while the required checks wait only for a runner (paused_since, runner_wait);
        # hold_cap (--hold-cap-min) bounds the whole hold, pauses included.
        bound = getattr(args, "queue_max_min", None) or getattr(args, "deadline_min", 50)
        self.deadline = time.monotonic() + bound * 60
        self.hold_deadline: float | None = None
        self.held_since = 0.0
        self.hold_cap = math.inf
        self.paused_since: float | None = None
        self.runner_wait: list[str] = []
        self.state = State(args.state_dir, self.sleep)
        self.nonce = secrets.token_hex(16)
        self.merge_fd: int | None = None
        self.merge_started = False
        self.merged = False
        self.times: dict[str, object] = {}  # queued_at, lock_at, and a solo reason of this turn, for the merge receipt
        self.turn: dict | None = None  # the turn record of this lock hold (write_turn)
        self.waiting_since = time.monotonic()  # since this run joined or last let the lock go: its lock wait
        self.hold_label = ""  # what the running hold bound counts from
        self.entry: dict = {}  # this run's queue entry when it took the merge lock
        self.admission_key: str | None = None  # this process's admission, from join_queue on
        self.run_events: dict[str, str | None] = {}  # actions run id -> event (dispatched)

    # time

    def remaining(self) -> float:
        now = time.monotonic()
        if self.hold_deadline is None:
            return self.deadline - now
        # a pause moves the bound with the clock; never more than one bound left (the verifier budget)
        hold = self.hold_deadline + (now - self.paused_since if self.paused_since is not None else 0.0)
        left = min(hold - now, self.args.deadline_min * 60)
        return left if self.merged else min(left, self.hold_cap - now)

    def actor(self) -> dict:
        """Who this process is, for the record of a queue entry it removes."""
        return {"pr": self.pr, "pid": os.getpid(), "command": self.args.command}

    def start_hold(self) -> None:
        """`run` took the merge lock: the lock-hold bound and its cap start, and the clock without the lock pauses."""
        self.held_since = time.monotonic()
        self.hold_deadline = self.held_since + self.args.deadline_min * 60
        self.hold_cap = self.held_since + self.args.hold_cap_min * 60
        self.paused_since, self.runner_wait = None, []
        self.hold_label = f"#{self.pr} took the merge lock"

    def start_round(self, number: int) -> None:
        """A gate train round starts under the held lock: a fresh --deadline-min; the hold cap still counts."""
        self.resume_hold(note=False)
        self.hold_deadline = time.monotonic() + self.args.deadline_min * 60
        if number > 1:
            self.hold_label = f"gate train round {number} started; cap {self.args.hold_cap_min:g} min per lock hold"

    def pause_hold(self, queued: list[str]) -> None:
        """The required checks wait only for a runner (queued, none started): the lock-hold bound stops counting."""
        if self.paused_since is None and self.hold_deadline is not None:
            self.paused_since = time.monotonic()
            say(f"required checks wait for a runner ({', '.join(queued[:3])}{', ...' if len(queued) > 3 else ''}); "
                f"lock-hold bound paused, cap {self.args.hold_cap_min:g} min")
        self.runner_wait = queued

    def resume_hold(self, note: bool = True) -> None:
        if self.paused_since is not None and self.hold_deadline is not None:
            self.hold_deadline += time.monotonic() - self.paused_since
            if note:
                say("a required check started; lock-hold bound runs")
        self.paused_since, self.runner_wait = None, []

    def sleep(self, seconds: float) -> None:
        if self.remaining() <= seconds:
            queued = self.args.command == "run" and not self.merged
            capped = self.hold_deadline is not None and not self.merged and self.hold_cap - time.monotonic() <= seconds
            if capped and self.merge_fd is not None:
                waiting = f"; still waiting for a runner: {', '.join(self.runner_wait)}" if self.runner_wait else ""
                reached = (f"lock-hold cap reached ({self.args.hold_cap_min:g} min since #{self.pr} took the merge "
                           f"lock{waiting})")
            elif self.hold_deadline is not None and self.merge_fd is not None:
                reached = f"lock-hold bound reached ({self.args.deadline_min:g} min since {self.hold_label})"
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
        code, _ = self.git("fetch", "-q", "--no-write-fetch-head", "origin", "+refs/heads/main:refs/remotes/origin/main", *pull)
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

    def dispatched(self, check: dict) -> bool:
        """check belongs to a manual dispatch (a self-hosted proof run of ci-macos-main.yml on a main sha). Its
        macOS result is not main's: main macOS is the push run only. The event of a run never changes; cached per
        run. An unreadable run counts as not dispatched, as before."""
        number = run_id(check)
        if number is None:
            return False
        if number not in self.run_events:
            status, body = self.api(f"actions/runs/{number}")
            if status != 200 or not isinstance(body, dict):
                return False
            self.run_events[number] = body.get("event")
        return self.run_events[number] == "workflow_dispatch"

    def check_runs(self, sha: str) -> dict[str, dict]:
        def keep(run: dict) -> bool:
            name = run.get("name")
            # duplicate label events add skipped macOS runs; skip before dispatched() so it makes no API read
            if name == MACOS_CHECK and run.get("conclusion") == "skipped":
                return False
            return not ((name == MACOS_CHECK or str(name).startswith(MACOS_SHARD_PREFIX)) and self.dispatched(run))

        return _CI_FACTS.latest_check_runs([run for run in self.check_run_list(sha) if keep(run)])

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
            self.waiting_since = time.monotonic()
            say(f"#{self.pr} released the merge lock")
        if self.hold_deadline is not None and not self.merged:  # the clock without the lock resumes
            self.deadline += time.monotonic() - self.held_since
            self.hold_deadline = None


outcome = _CI_FACTS.check_outcome


# run steps


def macos_decision(run: dict | None, shards: list[dict] | None, at_tip: bool, reran: int | None) -> str:
    """Decide a red or cancelled macOS check from facts already loaded: its run (status, run_attempt, conclusion),
    the shard jobs of the run's latest attempt (conclusion, not_acquired, fallback), whether its commit is the
    first-parent main tip (a commit off main counts as the tip), and the attempt its receipt lists a rerun of (None
    when it lists none: the gate reruns a run at most once).
    Rule order is fixed:
    0. run unreadable: "red" (never hide a test failure)
    1. run not completed: "wait" (the aggregate check finishes about 1 s before the run, or a rerun runs)
    2. a shard failed or timed out (a hang), or the jobs are unreadable: "red", always; never rerun, never
       "no result"
    3. every shard succeeded: "green" (a rerun's run is green before GitHub lists its new check)
    4. no shard failed, attempt 1, a shard is one ci-macos-fallback cancelled (it waited for the self-hosted
       runner): "wait" at the tip (the fallback reruns it, never the gate), "no result" below the tip
    5. no shard failed, one did not finish:
       a. every unfinished shard is one no runner took (any attempt), at the tip: "rerun" when the receipt lists
          no rerun of this run; "wait" when it lists a rerun of this attempt (the rerun has not started yet);
          "no result" when it lists a rerun of an earlier attempt (that rerun again found no runner: a later
          commit's run covers it, as in b, so a backlogged hosted queue gets no second rerun)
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
        if not at_tip:
            return "no result"
        return "rerun" if reran is None else "wait" if reran == run.get("run_attempt") else "no result"
    if run.get("run_attempt") != 1 and run.get("conclusion") == "cancelled":
        return "no result"
    return "red no tests"


def run_id(check: dict | None) -> str | None:
    match = re.search(r"/actions/runs/(\d+)", str((check or {}).get("details_url", "")))
    return match.group(1) if match else None


def macos_verdict(gate: Gate, sha: str, check: dict | None, receipt: dict | None = None) -> tuple[str, int | None]:
    """macos_decision for the macOS check of sha, and the run attempt it read (None when it read none): green,
    wait while pending or missing, else loads the facts of its run; receipt's `macos_reruns` tell which attempt of
    this run was rerun (the newest, by run id). A cancelled check keeps only a "wait", "no result" or "green" decision (a fallback or a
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
    reran = max((done.get("attempt") for done in (receipt or {}).get("macos_reruns", [])
                 if run_number and done.get("run") == int(run_number) and isinstance(done.get("attempt"), int)),
                default=None)
    verdict = macos_decision(run, shards, not later_main(gate, sha), reran)
    if state == "cancelled" and verdict not in ("wait", "no result", "green"):
        return "red no tests", attempt
    return verdict, attempt


def rerun_not_acquired(gate: Gate, key: str, receipt: dict, check: dict, attempt: int) -> str:
    """Rerun the failed jobs of check's run at attempt (macos_verdict said "rerun" and read attempt: only shards no
    runner took are unfinished, and receipt lists no rerun of this run) and list the rerun in receipt, written under
    key; that entry stops any later rerun of the run (macos_decision 5a). "rerun" when gh accepted it,
    "failed" when gh refused it, "stopped" when the gate cannot poll before its deadline: the deadline bounds the
    rerun, and receipt names why until a later rerun or result replaces it."""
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
    # no count limit: a train a gate before ZETA-643 updated has a main merge on top of its member merges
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
    return failed_log_matches(gate, check, r"FAILED (tests/[^\s:]+\.py)", name)


def failing_nodes(gate: Gate, check: dict) -> set[str]:
    """Test node ids (`tests/x.py::test[param]`) of `FAILED` lines in the failed macOS shard logs; empty when
    unreadable. The macOS repair compares nodes, never files: two runs failing different tests of one file are not
    the same failure."""
    return failed_log_matches(gate, check, r"FAILED (tests/[^\s:]+\.py::\S+)")


def failed_log_matches(gate: Gate, check: dict, pattern: str, name: str = MACOS_CHECK) -> set[str]:
    found: set[str] = set()
    for job in [job for job in shard_jobs(gate, check, name) or [] if job.get("conclusion") in SHARD_RED]:
        # gh refuses to print a log with terminal escape sequences without this flag (gh 2.106)
        proc = gate.command(["gh", "api", "--allow-escape-sequences", f"{REPO}/actions/jobs/{job.get('id')}/logs"])
        if proc.returncode:
            return set()
        found |= set(re.findall(pattern, proc.stdout))
    return found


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


def request_macos(gate: Gate, pr: int) -> str:
    """Start one macOS run on PR pr's current head by removing and re-adding the `macos-run` label (only a
    `labeled` event for that label runs ci-macos-label.yml), at most once per head: the state record keeps a re-run
    from asking again. The current head, not the held one: merge_solo holds the reviewed head after its own main
    merge moved the PR. Never waits. Returns what the refusal tells the caller."""
    head = gate.read_pr(pr)["head"]["sha"]
    again = f"re-run after `{MACOS_CHECK}` is green on head {head[:12]}"
    if gate.state.macos_request(head):
        return f"macOS was already requested on head {head[:12]}; {again}"
    status, _ = gate.api(f"issues/{pr}/labels/{MACOS_RUN_LABEL}", "DELETE")
    if status not in (200, 404):
        raise GateExit(REFUSED, f"could not remove the `{MACOS_RUN_LABEL}` label of #{pr}: HTTP {status}")
    status, _ = gate.api(f"issues/{pr}/labels", "POST", (f"labels[]={MACOS_RUN_LABEL}",))
    if status != 200:
        raise GateExit(REFUSED, f"could not add the `{MACOS_RUN_LABEL}` label to #{pr}: HTTP {status}")
    gate.state.write_macos_request(pr, head)
    return f"started macOS on head {head[:12]} (re-added the `{MACOS_RUN_LABEL}` label of #{pr}); {again}"


def macos_hold(gate: Gate, pr: int, head: str, red: tuple[str, set[str]] | None | bool = True) -> None:
    """Refuse PR pr's head when it changes a test file red main macOS fails, until a later main commit is green on
    macOS. The fix path passes: head's own macOS check green right now, one read with no wait. With no macOS result
    on head the gate starts one (request_macos) and refuses; pending or red stays held. red: macos_red_tests when
    the caller read it once for several PRs; True reads it here."""
    red = macos_red_tests(gate) if red is True else red
    if red is None:
        return
    named, tests = red
    _, base = gate.git("merge-base", head, "origin/main")
    code, files = gate.git("diff", "--name-only", base, head)
    held = sorted(tests & set(files.split())) if not code else sorted(tests)
    if not held:
        return
    runs = gate.check_runs(head)
    mac = outcome(runs.get(MACOS_CHECK))
    # the aggregate check appears only after the shards finish: running shards are a pending run, not a missing one
    if mac == "missing" and any(name.startswith(MACOS_SHARD_PREFIX) and outcome(run) == "pending"
                                for name, run in runs.items()):
        mac = "pending"
    if mac != "success":
        why = (request_macos(gate, pr) if mac == "missing"
               else f"macOS is pending on head {head[:12]}; re-run once it is green" if mac == "pending"
               else f"macOS is {mac} on head {head[:12]}; remove and re-add the `{MACOS_RUN_LABEL}` label for a fresh "
                    "run, then re-run once it is green")
        raise GateExit(REFUSED, f"{named} fails {', '.join(held)}, which this PR changes; merge after main macOS is "
                                f"green, or {why}")
    say(f"{named} fails {', '.join(held)}; admitted: macOS green on {head[:12]}")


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
        entry["red_main_fix"], entry["solo"] = fix, fix["priority"]  # a macos-revert stays solo after a drop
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


def lost_priority(gate: Gate) -> bool:
    """Re-admit a fix on its original head. Return True after giving up a stale priority turn and going back to
    FIFO."""
    fix = gate.entry.get("red_main_fix")
    if not fix:
        return False
    try:
        head = gate.read_pr()["head"]["sha"]
        expected = fix["fix_head"]
        if head != expected:
            raise GateExit(REFUSED, f"head moved to {head[:12]} since its admission on {expected[:12]}")
        current = (macos_revert if fix.get("priority") == "macos-revert" else red_main_fix)(gate, head)
        gate.entry["red_main_fix"] = current
        gate.times.update(current)  # the facts this turn merges on
        return False
    except GateExit as error:
        if error.code != REFUSED:
            raise
        if fix.get("priority") == "macos-revert":  # a revert that is no longer the exact repair never merges
            raise GateExit(REFUSED, f"--macos-revert no longer admitted: {error}") from error
        reason = str(error)
    gate.release()
    with gate.state.locked():
        queue = gate.state.queue()
        gate.entry["seen_at"] = time.time()
        prioritize(queue, gate.entry, None, reason)
        gate.state.write_queue(queue)
    say(f"#{gate.pr} lost its red-main-fix priority ({reason}); back to its queue place")
    return True


def readmit(gate: Gate) -> str | None:
    """End every earlier active admission of the PR, and return the one this run keeps: the admission of a member
    of the running gate train when this run re-runs it with the same --head, else None."""
    committed, train = gate.state.committed_keys(), gate.state.train_keys()
    kept = None
    for record in gate.state.admissions():
        if record["pr"] != gate.pr or record["state"] != "active":
            continue
        if record["admission_key"] in committed or record.get("merge_sha"):
            raise GateExit(PENDING, f"admission {record['admission_key']} of #{gate.pr} has a merge in flight; "
                                    "run verify")
        if record["admission_key"] in train and gate.args.command == "run" and gate.args.head == record.get("head"):
            kept = record["admission_key"]
            gate.state._update(kept, {"run_stopped": None})  # a live run follows it again
        else:
            gate.state.abandon(record["admission_key"], REQUEUE, "superseded by a new admission of the PR",
                               committed=committed)
    return kept


def fifo_index(queue: list[dict], joined_at: float, first: bool = False) -> int:
    """Where an entry that joined at joined_at goes: FIFO by joined_at behind the red-main fixes and a hold's lock
    handover (take_over_hold); first: ahead of the entries that joined at the same time (a driver going back)."""
    return next((i for i, e in enumerate(queue) if "red_main_fix" not in e and "lock_handover" not in e
                 and (e.get("joined_at", 0) >= joined_at if first else e.get("joined_at", 0) > joined_at)),
                len(queue))


def rides(entry: dict) -> bool:
    """The entry may ride a gate train: a `run --head` (the head is the post-review readiness record), not a hold
    and not a fix (a fix takes a solo turn)."""
    return bool(entry.get("head")) and "hold_pid" not in entry and "solo" not in entry


def lock_turn(gate: Gate, queue: list[dict], mine: dict) -> dict | None:
    """Under state.lock: the entry whose turn the merge lock is. A dead entry (its run is gone, inside its grace)
    keeps its place but never blocks: the first live entry takes the lock (a hold's lock handover counts as live).
    A driver that found nothing ready (idle_until) keeps the turn of the entries that ride, which its next scan
    covers; a hold or a solo run behind it takes the lock meanwhile, past every rider behind that driver too (its
    last scan found them not ready)."""
    idle = False
    for entry in queue:
        if entry is mine:
            return entry
        if "lock_handover" not in entry and not gate.state.live(entry["pr"]):
            continue
        if rides(entry) and not rides(mine):
            idle = idle or time.time() < entry.get("idle_until", 0)
            if idle:
                continue
        return entry
    return None


def join_queue(gate: Gate, fix: dict | None = None, head: str | None = None) -> None:
    """Admit this process under a new admission_key (any earlier admission of the PR ends; a re-run of a running
    train's member keeps its admission, see readmit) and take or keep the PR's queue place. head is the reviewed
    head the admission records."""
    gate.admission_key = readmit(gate) or gate.state.admit(gate.pr, gate.args.command, head, gate.args.lane)
    queue = gate.state.queue()
    now = time.time()
    entry = next((e for e in queue if e["pr"] == gate.pr), None)
    place = gate.state.take_place(gate.pr)  # one use: a re-run that finds its entry still queued uses that
    if entry is None:
        entry = {"pr": gate.pr, "lane": gate.args.lane, "joined_at": place["joined_at"] if place else now}
        # a kept place goes back where it was, a new one to the back
        queue.insert(fifo_index(queue, entry["joined_at"]), entry)
        if place:
            say(f"#{gate.pr} takes back the queue place it kept at its exit 3 ({place.get('reason')})")
    entry["seen_at"] = now
    entry["admission_key"] = gate.admission_key
    gate.waiting_since = time.monotonic()
    if gate.args.command == "run":
        if entry.get("head") != gate.args.head:
            entry.pop("suspect", None)  # a new reviewed head is no longer a suspect of a red train
        entry.pop("solo", None)  # only a fix takes a solo turn: prioritize marks it again (a gate before ZETA-643
        entry["head"] = gate.args.head  # also marked the members of a red train)
        prioritize(queue, entry, fix, "re-run without --red-main-fix")
    if gate.args.command == "hold":  # a hold never rides a train: drop the head an earlier run left on the entry
        prioritize(queue, entry, None, "a hold took the queue place")
        entry["hold_pid"] = os.getpid()
        entry.pop("head", None)
    gate.state.write_queue(queue)


def turn_once(gate: Gate) -> str | None:
    """One locked queue step. Return None after taking the lock, else a waiting message."""
    gate.state.sweep()
    queue = gate.state.queue()
    now = time.time()
    mine = next((e for e in queue if e["pr"] == gate.pr), None)
    if mine is None:  # a leave (of any gate version) took it out: no kept place
        raise Left(REQUEUE, f"#{gate.pr} left the queue")
    if gate.args.command == "hold" and mine.get("hold_pid") != os.getpid():
        raise GateExit(REQUEUE, f"a run for #{gate.pr} took over the queue place")
    mine["seen_at"] = now
    grace, kept = gate.args.queue_grace_seconds, []
    for e in queue:  # only an entry whose run is gone leaves here: a live run's entry is its own (ZETA-643)
        if e is mine or gate.state.live(e["pr"]):
            kept.append(e)
        elif leaves_queue(gate.state.admission(e.get("admission_key"))):
            gate.state.removed(e, gate.actor(), "its run is gone and a gate train merged or dropped it")
        elif now - e["seen_at"] <= grace:
            kept.append(e)
        else:
            gate.state.removed(e, gate.actor(), f"its run is gone and it was not seen for {grace:g} s")
    queue = kept
    if lock_turn(gate, queue, mine) is mine and gate.try_take():
        mine.pop("lock_handover", None)
        mine.pop("idle_until", None)
        gate.entry = mine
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
    """Wait for this run's turn: None once it took the merge lock, or the exit of this admission once a gate train's
    captain settled it (its admission record) while it waited. The wait counts against the queue bound
    (--queue-max-min), never the hold bound; past it the run exits 3 before it takes the lock, keeps its queue place
    for a re-run, and the receipt of head records the reason. While a gate train with this admission runs (the
    lock owner's train_keys), the queue bound pauses as for a run that holds the lock: a long bisect never makes a
    member abandon an admission its train still tests."""
    last = None
    while True:
        with gate.state.locked():
            record = gate.state.admission(gate.admission_key) or {}
            in_flight = record.get("merge_sha") or gate.admission_key in gate.state.committed_keys()
            riding = gate.admission_key in gate.state.train_keys()
            waiting = None if record.get("state") != "active" or in_flight else turn_once(gate)
            if leaves_queue(record):  # a train merged or dropped this admission: its run takes it out. A merge in
                # flight keeps it (waits() keeps it off trains): one that fails ends the admission with a kept place
                queue = gate.state.queue()
                mine = [e for e in queue if e.get("admission_key") == gate.admission_key]
                for entry in mine:
                    gate.state.removed(entry, gate.actor(), "a gate train merged or dropped its admission")
                if mine:
                    gate.state.write_queue([e for e in queue if e not in mine])
        if record.get("state") != "active" or record.get("merge_sha"):
            return admission_result(gate, record)
        if waiting is None and not in_flight:
            gate.start_hold()
            say(f"#{gate.pr} took the merge lock")
            return None
        if waiting is not None and waiting != last:
            say(waiting)
            last = waiting
        if riding:
            gate.deadline += gate.args.poll_seconds
        try:
            gate.sleep(gate.args.poll_seconds)
        except Deadline as error:
            if in_flight:
                raise GateExit(PENDING, f"{error}; a gate train's merge of #{gate.pr} is in flight: run verify") from error
            stopping(gate)
            with gate.state.locked():
                owned = train_owns(gate)
            if not owned:  # else the train ends this admission and run() records that this run stopped
                abandon(gate, head, f"{error}; queue place kept for a re-run within --queue-grace-seconds")
            raise


def stopping(gate: Gate) -> None:
    """A run that is past a bound or stopped by a signal still takes state.lock for its exit records (bounded)."""
    gate.hold_deadline, gate.deadline = None, time.monotonic() + STOP_SECONDS


def train_owns(gate: Gate) -> bool:
    """Under state.lock: another process's running gate train tests this run's admission (ZETA-643). Only the train
    ends it then: a member run that stops (a signal, its queue bound, a crash) withdraws nothing."""
    return gate.merge_fd is None and gate.admission_key in gate.state.train_keys()


def abandon(gate: Gate, head: str, reason: str) -> None:
    """Write head's `<pr>-<head>` receipt abandoned for reason."""
    gate.state.write_receipt(f"{gate.pr}-{head}", {"state": "abandoned", "pr": gate.pr, "head": head,
                                                   "lane": gate.args.lane, "reason": reason})


def bring_up_to_date(gate: Gate, head: str) -> str:
    """A solo turn (a fix, a run without --head): merge main into the PR with update-branch if it is behind."""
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


def required_checks(gate: Gate) -> list[str]:
    try:
        return _CI_FACTS.required_contexts(gate.get(_CI_FACTS.REQUIRED_CHECKS_PATH))
    except ValueError as error:
        raise GateExit(REFUSED, str(error)) from None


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


class Red(GateExit):
    """A required check failed (after its one rerun, when the caller allowed one): the head itself is red."""

    def __init__(self, failed: list[str], reran: bool) -> None:
        super().__init__(REFUSED, f"required check failed: {', '.join(failed)}" + (" (again after a rerun)" if reran
                                                                                   else ""))
        self.reran = reran


def advisory(name: object) -> bool:
    """A PR macOS check: advisory, on another runner pool; the gate never waits for it on a PR or train head."""
    return name == MACOS_CHECK or str(name).startswith(MACOS_SHARD_PREFIX)


def rerun_failed(gate: Gate, runs: list[dict]) -> bool:
    """Rerun the failed jobs of each workflow run behind runs once (`gh run rerun --failed`); False if any refused,
    after cancelling the reruns that started (no orphan rerun runs on after the head counts red)."""
    ids = {run_id(run) for run in runs}
    if None in ids:
        return False
    started: list[str] = []
    for number in sorted(ids):
        if gate.command(["gh", "run", "rerun", number, "--failed"]).returncode:
            for done in started:
                gate.command(["gh", "run", "cancel", done])
            return False
        started.append(number)
    return True


def fail_or_rerun(gate: Gate, runs: dict[str, dict], states: dict[str, str], rerun: bool,
                  retried: set[object]) -> set[object]:
    """A required check failed: raise Red, or return the check-run ids whose jobs were rerun (the one flake rerun).
    The rerun waits until every workflow run of the head completed: GitHub refuses `rerun --failed` on a run in
    progress, and a later failure of the same head then reruns with it, not as a second red."""
    failed = [name for name, state in states.items() if state == "failure"]
    if any(runs[name].get("id") in retried for name in failed):
        return retried  # the rerun's new attempt is not listed yet
    if not rerun or retried:
        raise Red(failed, bool(retried))
    if any(run.get("status") != "completed" and run_id(run) for name, run in runs.items() if not advisory(name)):
        return retried
    if not rerun_failed(gate, [runs[name] for name in failed]):
        raise Red(failed, False)
    say(f"reran the failed jobs of {', '.join(failed)} once")
    return {runs[name].get("id") for name in failed}


def ci_timing(timing: dict, runs: dict[str, dict], required: list[str], verdict: str, start: float) -> None:
    """When the required checks first ran (ci_queued_s) and when they finished (ci_running_s), for the turn record."""
    now = time.monotonic() - start
    if "ci_queued_s" not in timing and any(
            (runs.get(name) or {}).get("status") in ("in_progress", "completed") for name in required):
        timing["ci_queued_s"] = now
    if verdict in ("done", "fail"):
        timing["ci_running_s"] = now - timing.get("ci_queued_s", 0)


def runner_wait(runs: dict[str, dict], states: dict[str, str]) -> list[str]:
    """The queued check runs when the unfinished required checks wait only for a runner (ZETA-643), else [].
    True when every unfinished required check is queued or not created yet (an aggregate job waits on its shards),
    no check run on the commit is in progress, and at least one is queued. Advisory macOS runs on another runner
    pool and never counts."""
    ours = {name: run for name, run in runs.items() if not advisory(name)}
    if any(run.get("status") == "in_progress" for run in ours.values()):
        return []
    if any(state == "pending" and ours.get(name, {}).get("status") not in RUNNER_WAIT
           for name, state in states.items()):
        return []
    return sorted(name for name, run in ours.items() if run.get("status") in RUNNER_WAIT)


def wait_required(gate: Gate, head: str, required: list[str], number: int | None = None,
                  members: list[dict] | None = None, rerun: bool = False, timing: dict | None = None) -> None:
    """Wait until every required check passed on head; the lock-hold bound pauses while they wait only for a
    runner. rerun: a failure gets its failed jobs rerun once before it counts (a flake). timing collects when CI
    first ran (ci_queued_s) and finished (ci_running_s), and the rerun."""
    reruns = 0
    retried: set[object] = set()  # ids of the failed check runs that were rerun: still red there is no new result
    keys = [m.get("admission_key") for m in members] if members else [gate.admission_key]
    start = time.monotonic()
    try:
        while True:
            gate.self_check()
            runs = gate.check_runs(head)
            states = {name: outcome(runs.get(name)) for name in required}
            with gate.state.locked():
                if members:
                    withdrawn(gate, members)
                for key in keys:
                    gate.state.observe(key, head, states)
            say(" ".join(f"{name}={state}" for name, state in states.items()))
            verdict = classify(states)
            if timing is not None:
                ci_timing(timing, runs, required, verdict, start)
            if verdict == "done":
                return
            if verdict == "fail":
                was = retried
                retried = fail_or_rerun(gate, runs, states, rerun, retried)
                if retried and not was and timing is not None:
                    timing["rerun"] = [name for name, state in states.items() if state == "failure"]
            if verdict == "rerun":
                reruns += 1
                rerun_cancelled(gate, head, [runs[n] for n, s in states.items() if s == "cancelled"], reruns, number)
            queued = runner_wait(runs, states) if verdict == "wait" else []
            if queued:
                gate.pause_hold(queued)
            else:
                gate.resume_hold()
            gate.sleep(gate.args.github_poll_seconds)
    finally:
        gate.resume_hold(note=False)


def verify_and_merge(gate: Gate, head: str, number: int | None = None, extra: dict | None = None) -> None:
    """Every check right before the merge call, with no wait between them."""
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
    if "members" not in receipt:
        receipt["admission_key"] = gate.admission_key
    with gate.state.locked():  # the merge intent names only admissions still open: no ended one merges
        committed = gate.state.committed_keys()
        ended = {binding["pr"] for binding in bindings(receipt)
                 if (record := gate.state.admission(binding.get("admission_key")) or {}).get("state") != "active"
                 or record.get("pr") != binding["pr"] or record.get("merge_sha") or record["admission_key"] in committed}
        if ended and "members" in receipt and gate.pr not in ended:
            raise Withdrawn(ended)
        if ended:
            raise GateExit(REQUEUE, f"admission of #{min(ended)} ended before the merge; re-run")
        gate.state.write_receipt(key, receipt)
    say(f"merging #{number} at head {head[:12]}")
    gate.merge_started = True
    proc = gate.command(["gh", "pr", "merge", str(number), "--merge", "--match-head-commit", head])
    if proc.returncode:
        raise GateExit(REFUSED, f"gh pr merge refused: {proc.stderr.strip()}")
    gate.merged = True
    gate.state.write_receipt(key, {**receipt, "merged_at": time.time()})
    say(f"merged #{number} at head {head[:12]}")


def merge_solo(gate: Gate, expected: str | None) -> None:
    """A solo turn (a fix, a run without --head): merge the PR alone on the required checks and merge resolution;
    labels and PR macOS never make it wait.
    A PR merged by hand while it was queued returns at once: the caller settles that merge for this admission."""
    pr = gate.read_pr()
    if merged_sha(pr):
        say(f"#{gate.pr} was merged by hand as {merged_sha(pr)}")
        gate.merged = True
        return
    reviewed = pr["head"]["sha"]
    if expected and reviewed != expected:
        raise GateExit(REFUSED, f"head moved to {reviewed[:12]}, expected {expected[:12]}")
    head = bring_up_to_date(gate, reviewed)
    wait_required(gate, head, [*required_checks(gate), MERGE_RESOLUTION_CHECK])
    if gate.entry.get("red_main_fix", {}).get("priority") == "macos-revert":
        gate.times.update(macos_revert(gate, head))  # no wait: latest main macOS and the exact tree, then merge
    else:
        macos_hold(gate, gate.pr, reviewed)  # the gate's own main merge adds no PR change: macOS of the reviewed head
    verify_and_merge(gate, head)


# gate trains


class Dropped(GateExit):
    """A gate train member that cannot merge in its train: it exits with code, and the train fails closed."""

    def __init__(self, pr: int, code: int, message: str) -> None:
        super().__init__(code, message)
        self.pr = pr


class Withdrawn(GateExit):
    """Members other than the driver withdrew from the running gate train (ZETA-643): an explicit `leave`, a re-run
    with a new head (either ends the admission), or a moved PR head. The train is closed unmerged and the rest ride a
    rebuilt train in the same lock hold."""

    def __init__(self, prs: set[int]) -> None:
        super().__init__(REQUEUE, f"{', '.join(f'#{pr}' for pr in sorted(prs))} withdrew from the gate train")
        self.prs = prs


def withdrawn(gate: Gate, members: list[dict]) -> None:
    """Under state.lock: raise Withdrawn for the members (not the driver) whose admission ended while their train
    ran. Only a withdrawal ends it: a member run that stops leaves it to the train (train_owns)."""
    ended = {m["pr"] for m in members if m is not gate.entry
             and (gate.state.admission(m.get("admission_key")) or {}).get("state") != "active"}
    if ended:
        raise Withdrawn(ended)


def keep_stopped_places(gate: Gate, members: list[dict], queue: list[dict], reason: str) -> None:
    """Under state.lock, when a lock hold is done with members that did not merge: a member whose run stopped while
    its train owned the admission (run_stopped, or its pr lock is free) has no run to take its exit 3. The driver ends
    the admission for it (reason) and keeps its FIFO place for a re-run, as that run's own exit 3 would."""
    for member in members:
        record = gate.state.admission(member.get("admission_key"))
        entry = next((e for e in queue if e["pr"] == member["pr"]), None)
        if member is gate.entry or not record or leaves_queue(record) or gate.state.live(member["pr"]) \
                and not record.get("run_stopped"):
            continue
        if entry is not None and entry.get("admission_key") != record["admission_key"]:
            continue  # a re-run with a new head owns the PR's place now
        gate.state.abandon(record["admission_key"], REQUEUE, reason)
        record = gate.state.admission(record["admission_key"]) or {}
        if record.get("state") != "abandoned" or record.get("exit_code") != REQUEUE \
                or not record.get("keeps_place", True):
            continue
        gate.state.keep_place(entry or member, reason)
        if entry is not None:
            gate.state.removed(entry, gate.actor(), f"its run stopped; place kept: {reason}")
            queue.remove(entry)


def not_ready(gate: Gate, entry: dict, required: list[str],
              red: tuple[str, set[str]] | None) -> tuple[str, bool] | None:
    """Why a queue entry cannot ride a gate train now, and whether that is its own fault, or None when it is ready:
    its PR must be open at the reviewed head (else its fault, unless it was merged by hand), with the required
    checks passed on that head (one read, no wait; failed is its fault, pending waits), and red main macOS must
    not hold it."""
    try:
        pr = gate.read_pr(entry["pr"])
        if merged_sha(pr):
            return "merged by hand; its own run settles that merge", False
        if pr["head"]["sha"] != entry["head"]:
            return f"head moved to {pr['head']['sha'][:12]}, expected {entry['head'][:12]}", True
        if pr.get("state") != "open" or pr.get("draft"):
            return f"not open at its reviewed head {entry['head'][:12]}", True
        runs = gate.check_runs(entry["head"])
        states = {name: outcome(runs.get(name)) for name in required}
        with gate.state.locked():
            gate.state.observe(entry.get("admission_key"), entry["head"], states)
        verdict = classify(states)
        if verdict == "fail":
            failed = ", ".join(name for name, state in states.items() if state == "failure")
            return f"required check failed on its head {entry['head'][:12]}: {failed}", True
        if verdict != "done":
            return "required checks not green on its head", False
        macos_hold(gate, entry["pr"], entry["head"], red)
    except GateExit as error:
        if error.code != REFUSED:
            raise
        return str(error), False
    return None


def ready_batch(gate: Gate) -> list[dict]:
    """The members of this turn's gate train: the ready `run --head` entries in queue order, this run (the driver)
    first when it is ready, at most MAX_TRAIN. A driver that is not ready stays out (it keeps its queue place); one
    at fault exits 1 at once. Another entry at fault leaves the queue with exit 1 (its run takes its entry out). An
    entry with no admission_key (a run of a gate before ZETA-618) never rides: only its admission record could tell
    its run what the train did."""
    with gate.state.locked():
        committed = gate.state.committed_keys()
        others = [e for e in gate.state.queue() if rides(e)
                  and waits(gate.state.admission(e.get("admission_key")), committed) and gate.state.live(e["pr"])]
    required, red = required_checks(gate), macos_red_tests(gate)
    ready, seen = [], (gate.turn or {}).setdefault("entries", [])
    for entry in [gate.entry, *others]:
        if len(ready) == MAX_TRAIN:
            break
        found = not_ready(gate, entry, required, red)
        seen.append({"pr": entry["pr"], "ready": found is None, **({"why": found[0]} if found else {})})
        if found is None:
            ready.append(entry)
            continue
        reason, fault = found
        if fault and entry is gate.entry:
            raise GateExit(REFUSED, reason)
        if fault:
            say(f"#{entry['pr']} leaves the queue: {reason}")
            with gate.state.locked():
                gate.state.abandon(entry.get("admission_key"), REFUSED, f"{reason}; fix it, then re-run",
                                   leaves_queue=True)
        else:
            say(f"#{entry['pr']} stays queued: {reason}")
    return ready


def waits(record: dict | None, committed: set[str]) -> bool:
    """The admission still waits for a merge: active, and no train merged, dropped, or is merging it. A merged member's
    entry lingers until its run or captain takes it out, and an entry a gate before ZETA-618 re-joined keeps an
    abandoned key: neither may ride again."""
    return bool(record) and record["state"] == "active" and not leaves_queue(record) \
        and record["admission_key"] not in committed


def writer_epoch(gate: Gate, rev: str) -> str | None:
    code, text = gate.git("show", f"{rev}:{EPOCH_FILE}")
    match = None if code else EPOCH_LINE.search(text)
    return match.group(1) if match else None


def bumps_epoch(gate: Gate, head: str) -> bool:
    code, base = gate.git("merge-base", head, "origin/main")
    return not code and writer_epoch(gate, head) != writer_epoch(gate, base)


def drop_conflict(gate: Gate, member: dict, joined: list[dict]) -> None:
    """A member whose merge needs a hand edit goes back to its lane (exit 4): its own run, which waits on this
    admission, takes its entry out of the queue (wait_turn)."""
    pr, head = member["pr"], member["head"]
    code, _ = gate.git("merge-tree", "--write-tree", "origin/main", head)
    against = "main" if code == 1 else ", ".join(f"#{m['pr']}" for m in joined)
    message = f"#{pr} conflicts with {against}; merge by hand, then re-run"
    if member is gate.entry:
        raise GateExit(NEEDS_MERGE, message)
    say(f"#{pr} dropped from the gate train: {message}")
    with gate.state.locked():
        gate.state.abandon(member.get("admission_key"), NEEDS_MERGE, message, leaves_queue=True)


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


def form_train(gate: Gate, members: list[dict]) -> tuple[str, str, list[dict]] | None:
    """The gate train of members on current origin/main, as (branch, head, members in it), or None when every member
    dropped out."""
    gate.fetch()
    if gate.git("fetch", "-q", "--no-write-fetch-head", "origin", *[f"refs/pull/{m['pr']}/head" for m in members])[0]:
        raise GateExit(REFUSED, "git fetch of the train members failed")
    with gate.state.locked():
        branch = f"train/gate-{gate.state.next_train()}"
    head, members = build_train(gate, members, branch)
    if not members:
        return None
    with gate.state.locked():  # the lock owner names its train's admissions: no sweep ends them while it runs
        gate.self_check()
        gate.state.write_owner({**gate.state.owner(), "train_keys": [m.get("admission_key") for m in members]})
    return branch, head, members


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
    """Fail closed and raise (a red train is split instead, see drive_turn): a Dropped member exits with its code;
    every other member exits requeue (3) with its queue place kept, the driver first."""
    culprit = error.pr if isinstance(error, Dropped) else None
    now = time.time()
    with gate.state.locked():
        queue = gate.state.queue()
        for member in members:
            pr = member["pr"]
            code = error.code if pr == culprit else REQUEUE
            message = str(error) if pr == culprit else f"gate train failed closed ({error}); re-run to keep the place"
            gate.state.abandon(member.get("admission_key"), code, message, leaves_queue=code != REQUEUE)
            if member is gate.entry:
                if code == REQUEUE:
                    queue.insert(0, {**member, "seen_at": now})
                continue
            entry = next((e for e in queue if e["pr"] == pr), None)
            if code == REQUEUE and entry:  # a dropped member's own run takes its entry out (wait_turn)
                entry["seen_at"] = now
        keep_stopped_places(gate, members, queue, f"gate train failed closed ({error}); re-run to keep the place")
        gate.state.write_queue(queue)
    if culprit == gate.pr:
        raise error
    raise GateExit(error.code if error.code > 128 else REQUEUE,
                   f"gate train failed closed ({error}); queue place kept: re-run")


def merge_train(gate: Gate, branch: str, head: str, members: list[dict], rerun: bool, timing: dict) -> dict:
    """Push the train, open its PR, wait for its checks and merge resolution (rerun: its failed jobs once), and merge
    it under the merge lock. A red train is closed and raises Red with its members untouched (the caller splits
    it); any other failure before the merge closes the train and releases its members (release_train). Return what
    the steps after the lock need."""
    number = pr_fd = adopted = None
    base = gate.git("rev-parse", "origin/main")[1]
    try:
        if gate.git("push", "-q", "origin", f"{head}:refs/heads/{branch}")[0]:
            raise GateExit(REFUSED, f"git push of {branch} failed")
        prs = ", ".join(f"#{m['pr']}" for m in members)
        status, body = gate.api("pulls", "POST", (f"title=chore(train): gate train {branch.rsplit('-', 1)[1]} ({prs})",
                                                  f"head={branch}", "base=main", f"body={train_body(branch, base, members)}"))
        if status != 201 or not isinstance(body, dict) or not isinstance(body.get("number"), int):
            raise GateExit(REFUSED, f"github POST pulls for {branch}: HTTP {status}")
        number = timing["train_pr"] = body["number"]
        pr_fd = try_flock(gate.state.pr_lock(number))  # held through the merge: verify leaves its receipt alone
        say(f"gate train #{number} ({branch}): {prs}")
        final = head  # built on the origin/main just fetched
        wait_required(gate, final, [*required_checks(gate), MERGE_RESOLUTION_CHECK], number, members, rerun, timing)
        red, moved = macos_red_tests(gate), set()
        for member in members:
            try:
                macos_hold(gate, member["pr"], member["head"], red)
            except GateExit as error:
                raise Dropped(member["pr"], error.code, str(error)) if error.code == REFUSED else error
            pr = gate.read_pr(member["pr"])
            if pr["head"]["sha"] != member["head"] or pr.get("state") != "open" or pr.get("draft"):
                reason = (f"#{member['pr']} changed before the train merged (head {pr['head']['sha'][:12]}, "
                          f"{pr.get('state')})")
                if member is gate.entry:
                    raise Dropped(member["pr"], REFUSED, reason)
                say(f"#{member['pr']} withdraws from the gate train: {reason}")
                moved.add(member["pr"])
                with gate.state.locked():  # its own run exits 1 and takes its entry out (wait_turn)
                    gate.state.abandon(member.get("admission_key"), REFUSED, f"{reason}; re-run with the new head",
                                       leaves_queue=True)
        if moved:
            raise Withdrawn(moved)
        records = [{"pr": m["pr"], "head": m["head"], "admission_key": m.get("admission_key"), "lane": m.get("lane"),
                    "queued_at": m.get("joined_at")} for m in members]
        merge_at = time.monotonic()
        verify_and_merge(gate, final, number, {"lane": "gate", "train": branch, "members": records})
        timing["merge_s"] = time.monotonic() - merge_at
    except GateExit as error:
        if gate.merge_started and not gate.merged and error.code < 128:  # a signal leaves it to the next run
            adopted = settle_failed_merge(gate, number)
        if adopted is None:
            if pr_fd is not None:
                os.close(pr_fd)
            if not gate.merge_started:
                close_train(gate, branch, number, str(error))
            if isinstance(error, (Red, Withdrawn)) and not (isinstance(error, Withdrawn) and gate.pr in error.prs):
                raise
            release_train(gate, members, error)
    with gate.state.locked():  # merged: the members' entries go before the lock does, so no next turn rides them
        keys, queue = {m["admission_key"] for m in members}, gate.state.queue()
        for entry in queue:
            if entry.get("admission_key") in keys:
                gate.state.removed(entry, gate.actor(), f"merged in gate train #{number}")
        gate.state.write_queue([e for e in queue if e.get("admission_key") not in keys])
    return {"number": number, "branch": branch, "members": members, "pr_fd": pr_fd, "adopted": adopted}


def settle_failed_merge(gate: Gate, number: int) -> tuple[str, int] | None:
    """After a merge call of train #number that failed, under its PR lock: if it did not land, drop its receipt and
    end its admissions (reconcile), so the train fails closed like one refused before the merge; if it landed, adopt
    it (sha and verifier lock fd). A failed PR read leaves the receipt for the next run or verify."""
    try:
        adopted = reconcile(gate, number, gate.read_pr(number))
    except GateExit as error:
        say(f"cannot settle the merge call of #{number}: {error}")
        return None
    if adopted is None:
        gate.merge_started = False  # proven not merged
    else:
        gate.merged = True
    return adopted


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


def finish_train(gate: Gate, train: dict, verify: bool = True) -> int | None:
    """After the lock: settle the train's merge receipt, close its source PRs, and verify main (verify: this run
    merged in the train; else a member's run, or status recovery, verifies it)."""
    try:
        if train["adopted"]:  # a failed merge call that landed, already settled
            sha, fd = train["adopted"]
        else:
            gate.sleep(gate.args.github_poll_seconds)  # shared api budget: one PR read a poll after the merge
            pr = gate.read_pr(train["number"])
            if merged_sha(pr) is None:
                raise GateExit(PENDING, "merge commit not visible yet")
            sha, fd = reconcile(gate, train["number"], pr)
    finally:
        os.close(train["pr_fd"])
    if train.get("turn_name"):
        gate.state.write_turn(train["turn_name"], {**train["turn"], "merge_sha": sha})
    prs = ", ".join(f"#{m['pr']}" for m in train["members"])
    say(f"#{gate.pr} merged in gate train #{train['number']} as {sha}" if verify
        else f"gate train #{train['number']} merged {prs} as {sha}")
    unclosed = close_sources(gate, train, sha)
    if unclosed:
        gate.state.write_receipt(sha, {**(gate.state.receipt(sha) or {}), "unclosed": unclosed})
    if not verify:
        os.close(fd)
        return None
    return handoff_verification(gate, sha, fd)


def drop_red(gate: Gate, member: dict, branch: str, error: Red) -> None:
    """A train of one member is red: that member is at fault. It exits 1 and leaves the queue; its removal is on
    its admission (queue_removed: the driver now for itself, its own run for another member)."""
    message = f"#{member['pr']} alone is red in gate train {branch}: {error}; fix it, then re-run"
    say(message)
    with gate.state.locked():
        if member is gate.entry:  # out of the queue since it took the lock: the run's exit ends its admission
            gate.state.removed(member, gate.actor(), message)
        else:
            gate.state.abandon(member.get("admission_key"), REFUSED, message, leaves_queue=True)
    if member is gate.entry:
        raise GateExit(REFUSED, message)


def requeue(gate: Gate) -> None:
    """Under the merge lock: the driver that did not merge goes back to its FIFO place before it lets the lock go."""
    with gate.state.locked():
        queue = gate.state.queue()
        if not any(e["pr"] == gate.pr for e in queue):
            gate.entry["seen_at"] = time.time()
            queue.insert(fifo_index(queue, gate.entry.get("joined_at", time.time()), first=True), gate.entry)
            gate.state.write_queue(queue)


def red_round_branch(rounds: list[dict]) -> str | None:
    """The train of the first red round of this hold: the red its suspects are marked with."""
    return next((r["train"] for r in rounds if r.get("result") == "red"), None)


def mark_suspects(gate: Gate, tried: set[int], suspects: list[dict], red: str | None) -> None:
    """At the end of a hold that split a red train: the members of its last red round that did not merge hold the
    culprit, so they keep the suspect mark (red) and the next turn bisects only them, with no new rerun. Every other
    entry this hold tried loses an old mark. The marks change no queue place."""
    marked = {m["pr"] for m in suspects}
    with gate.state.locked():
        queue = gate.state.queue()
        for entry in [*queue, gate.entry]:
            if entry["pr"] in marked and red:
                entry["suspect"] = red
            elif entry["pr"] in tried:
                entry.pop("suspect", None)
        gate.state.write_queue(queue)
    if marked:
        say(f"{', '.join(f'#{pr}' for pr in sorted(marked))} hold the red of {red}: the next turn tests only them")


def drive_turn(gate: Gate) -> tuple[str, dict | None]:
    """One lock hold of a `run --head` (the driver): merge the ready entries as gate trains, splitting a red train
    in this hold until a half merges or a single member is refused (exit 1). Return what happened to the driver:
    ("merged", train) it merged in train, ("hand", None) its PR was merged by hand, ("others", train) train merged
    without it, ("again", None) nothing merged, or ("idle", None) nothing was ready. Every outcome but merged and
    hand puts the driver back in its queue place."""
    hand = merged_sha(gate.read_pr())
    if hand:
        say(f"#{gate.pr} was merged by hand as {hand}")
        gate.merged = True
        return "hand", None
    members, reran, rounds = ready_batch(gate), False, gate.turn.setdefault("rounds", [])
    found, tried, red_round, batch = bool(members), {m["pr"] for m in members}, [], members
    suspect = members[0].get("suspect") if members else None
    if suspect:  # an earlier hold proved its red is in these: continue that bisect at their first half
        red_round = [m for m in members if m.get("suspect") == suspect]
        members, reran = red_round[:(len(red_round) + 1) // 2] if len(red_round) > 1 else red_round, True
        gate.turn["suspects_of"] = suspect
    while members:
        gate.start_round(len(rounds) + 1)
        started = time.monotonic()
        formed = form_train(gate, members)
        if formed is None:
            break
        branch, head, members = formed
        timing = {"train": branch, "members": [m["pr"] for m in members], "build_s": time.monotonic() - started}
        rounds.append(timing)
        try:
            train = merge_train(gate, branch, head, members, not reran, timing)
        except Withdrawn as gone:
            timing.update(result="withdrawn", withdrawn=sorted(gone.prs))
            members = [m for m in members if m["pr"] not in gone.prs]
            say(f"{gone}; next round without them")
            continue
        except Red as red:
            timing.update(result="red", error=str(red))
            reran, red_round = reran or red.reran, members
            if len(members) == 1:
                mark_suspects(gate, tried, [], branch)
                drop_red(gate, members[0], branch, red)
                break
            members, cut = members[:(len(members) + 1) // 2], members[(len(members) + 1) // 2:]
            timing["cut"] = [m["pr"] for m in cut]
            kept, waiting = (", ".join(f"#{m['pr']}" for m in half) for half in (members, cut))
            say(f"gate train {branch} is red ({red}); next round: {kept}; {waiting} keep their queue places for "
                "the next turn")
            continue
        timing["result"] = "merged"
        mark_suspects(gate, tried, [m for m in red_round if m not in members], suspect or red_round_branch(rounds))
        stopped_out(gate, batch)
        if any(m is gate.entry for m in members):
            return "merged", train
        gate.merged = gate.merge_started = False  # the driver's own admission merged nothing
        requeue(gate)
        return "others", train
    if not found:  # nothing ready: entries that ride wait for this driver's next scan
        gate.entry["idle_until"] = time.time() + IDLE_POLLS * gate.args.github_poll_seconds
    stopped_out(gate, batch)
    requeue(gate)
    return ("again", None) if found else ("idle", None)


def stopped_out(gate: Gate, batch: list[dict]) -> None:
    """The hold is done with its batch: a member whose run stopped and that did not merge keeps its place."""
    with gate.state.locked():
        queue = gate.state.queue()
        keep_stopped_places(gate, batch, queue, "its run stopped and its gate train did not merge it; re-run to "
                                                "keep the place")
        gate.state.write_queue(queue)


def admission_result(gate: Gate, record: dict) -> int:
    """The exit of an admission that someone else settled or merged (a gate train's captain, or an earlier run):
    abandoned exits with its code; a merge verifies main on its merge commit once no other process does (usually the
    captain, which settles it first), or reports the settled result."""
    if record.get("state") == "abandoned":
        code = record.get("exit_code")
        kind = GateExit if record.get("keeps_place", True) else Left
        raise kind(code if isinstance(code, int) and code else REQUEUE, record.get("reason") or "admission ended")
    sha = record.get("merge_sha")
    if not sha:
        raise GateExit(REQUEUE, f"#{gate.pr} lost its admission record; re-run")
    where = f" in gate train #{record['train_pr']}" if record.get("train_pr") else ""
    say(f"#{gate.pr} merged{where} as {sha} (admission {record['admission_key']})")
    gate.merged = True
    gate.deadline = time.monotonic() + gate.args.deadline_min * 60  # a fresh bound for main verification, not queue time
    while record.get("state") == "active":
        fd = adopt(gate, sha)
        if fd is not None:
            return handoff_verification(gate, sha, fd)
        gate.sleep(gate.args.poll_seconds)
        with gate.state.locked():
            record = gate.state.admission(record["admission_key"]) or {}
    say(f"main {sha[:12]} {record.get('state')}")
    return MAIN_RED if record.get("state") == "red" else 0


def merged_admission(gate: Gate, head: str) -> dict | None:
    """The newest admission of this PR at head that merged (pending or settled), for a re-run to report."""
    with gate.state.locked():
        found = [r for r in gate.state.admissions()
                 if r["pr"] == gate.pr and r.get("head") == head and r.get("merge_sha") and r["state"] != "abandoned"]
    return max(found, key=lambda r: r.get("admitted_at", 0), default=None)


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
        queue.insert(0, {"pr": gate.pr, "lane": gate.args.lane or lane, "joined_at": now, "seen_at": now,
                         "lock_handover": True})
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
    keys = [k for k, r in gate.state.receipts().items() if r["state"] == "merging" and r["pr"] == number]
    sha = merged_sha(pr)
    if sha is None:
        # shortcut: an open PR means the merge did not land; GitHub has settled by the time the call returned or died
        for key in keys:
            source = gate.state.receipt(key) or {}
            gate.state.drop_receipt(key)
            with gate.state.locked():  # once the intent is gone, its admissions end: nothing merged
                for binding in bindings(source):
                    gate.state.abandon(binding.get("admission_key"), REQUEUE, f"#{number} did not merge")
            say(f"#{number} did not merge; dropped receipt {key}")
        return None
    fd = adopt(gate, sha)
    if fd is None:
        raise Owned(gate, sha)
    if gate.state.receipt(sha) is None:
        source = gate.state.receipt(keys[0]) if keys else None
        source = source or {"pr": number, "head": pr["head"]["sha"], "lane": getattr(gate.args, "lane", None),
                            **({"admission_key": gate.admission_key} if number == gate.pr and gate.admission_key
                               else {})}
        gate.state.write_receipt(sha, {**source, "state": "verifying", "merge_sha": sha})
    landed = gate.state.receipt(sha) or {}
    with gate.state.locked():
        for binding in bindings(landed) if landed.get("state") == "verifying" else []:
            gate.state.landed(binding.get("admission_key"), sha, binding, landed)
    for key in keys:
        gate.state.drop_receipt(key)
    say(f"#{number} merged as {sha}")
    return sha, fd


def macos_wait(gate: Gate, sha: str, receipt: dict, mac_sha: str, mac: dict | None, verdict: str,
               attempt: int | None, alone: bool) -> str:
    """The poll state of mac_sha's macOS check from its verdict. When macOS is the only red check, the verifier of
    mac_sha reruns the shards no runner took, once per run before its deadline, and a commit it covers waits."""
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
    # the commit whose completed macOS run settled macOS for sha, by that run's own head_sha; None when macOS had no
    # result (another check made sha red first) or the run does not name its commit
    mac = runs[MACOS_CHECK] or {}
    covering = (mac_sha if states[MACOS_CHECK] in ("success", "failure") and mac.get("status") == "completed"
                and mac.get("head_sha") == mac_sha else None)
    settled = {**receipt, **macos, "state": state, "failing": failing, "failed_runs": failed_runs,
               "finished_at": time.time(), "check_conclusions": states, "macos_run_sha": covering}
    gate.state.write_receipt(sha, settled)
    with gate.state.locked():
        gate.state.project(sha, {**settled, "merge_sha": sha})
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
    with gate.state.locked():  # a settled receipt whose result never reached its admissions (a stop in between)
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
        gate.state.sweep()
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


def run(gate: Gate) -> int:
    pr = gate.read_pr()
    settled = merged_admission(gate, gate.args.head) if gate.args.head else None
    if settled:
        return admission_result(gate, settled)  # a re-run after a gate train merged this head reports that merge
    # before claim: a refused run must not take over a hold and then leave its place, nor hold the merge lock
    fix = None
    if not merged_sha(pr):
        if not gate.args.macos_revert:  # only the admitted exact generated revert passes the macOS file hold
            macos_hold(gate, gate.pr, pr["head"]["sha"])
        flag, admit = (("--macos-revert", macos_revert) if gate.args.macos_revert
                       else ("--red-main-fix", red_main_fix) if gate.args.red_main_fix else (None, None))
        try:
            fix = admit(gate, pr["head"]["sha"]) if admit else None
        except GateExit as error:  # before claim: a hold of this PR keeps its place, and the caller must keep it
            if error.code != REFUSED:
                raise
            raise GateExit(NOT_ADMITTED, f"{flag} refused: {error}; re-run without it to queue in normal "
                                         "order") from error
        if gate.args.head and not fix:
            refuse_red_head(gate, gate.args.head)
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
            join_queue(gate, fix, gate.args.head or pr["head"]["sha"])
        while True:
            settled = wait_turn(gate, gate.args.head or pr["head"]["sha"])
            if settled is not None:
                return settled
            done, train = "error", None
            open_turn(gate)
            try:
                if lost_priority(gate):
                    done = "lost priority"
                    continue
                if rides(gate.entry):
                    done, train = drive_turn(gate)
                else:
                    merge_solo(gate, gate.args.head or gate.entry.get("red_main_fix", {}).get("fix_head"))
                    done = "solo"
            except GateExit as error:
                done = f"exit {error.code}: {error}"
                raise
            finally:
                gate.release()
                close_turn(gate, done, train)
            if done == "merged":
                return finish_train(gate, train)
            if done == "others":
                with contextlib.suppress(GateExit):  # a member's run or status recovery settles what is left
                    finish_train(gate, train, verify=False)
            if done == "idle":
                gate.sleep(IDLE_POLLS * gate.args.github_poll_seconds)
            if done in ("solo", "hand"):
                break
        gate.sleep(gate.args.github_poll_seconds)  # shared api budget: one PR read a poll after the merge
        pr = gate.read_pr()
        if merged_sha(pr) is None:
            raise GateExit(PENDING, "merge commit not visible yet")
        return handoff_verification(gate, *reconcile(gate, gate.pr, pr), pr_fd=pr_fd)
    except GateExit as error:
        if gate.admission_key:  # an admission that merged nothing ends with this exit, unless its train owns it
            stopping(gate)
            with gate.state.locked():
                if train_owns(gate):
                    gate.state.run_stopped(gate.admission_key, str(error))
                    say(f"#{gate.pr}'s gate train keeps its admission and ends it; re-run with the same --head "
                        "to follow it")
                    raise
                gate.state.abandon(gate.admission_key, error.code, str(error))
                if error.code == REQUEUE and not isinstance(error, Left):
                    place = kept_entry(gate)
                    if place:
                        gate.state.keep_place(place, str(error))
        raise
    finally:
        os.close(pr_fd)


def open_turn(gate: Gate) -> None:
    """This run took the merge lock: start the turn record of this lock hold."""
    lock_at = gate.times.get("lock_at", time.time())
    gate.turn = {"pr": gate.pr, "lane": gate.args.lane, "pid": os.getpid(), "lock_at": lock_at,
                 "lock_wait_s": time.monotonic() - gate.waiting_since, "joined_at": gate.entry.get("joined_at"),
                 "driver_ready": None, "rounds": []}
    gate.turn["name"] = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(lock_at))}-{gate.pr}-{os.getpid()}"


def close_turn(gate: Gate, done: str, train: dict | None) -> None:
    """The lock is free again: write this hold's turn record (finish_train adds the merge sha of its train)."""
    turn, gate.turn = gate.turn, None
    if turn is None:
        return
    entries = turn.get("entries") or []
    turn.update(result=done, hold_s=time.monotonic() - gate.held_since, released_at=time.time(),
                driver_ready=next((e["ready"] for e in entries if e["pr"] == gate.pr), None),
                merged=[m["pr"] for m in train["members"]] if train else [gate.pr] if done in ("solo", "hand") else [],
                train_pr=train["number"] if train else None)
    name = turn.pop("name")
    with contextlib.suppress(OSError):
        gate.state.write_turn(name, turn)
    if train:
        train.update(turn_name=name, turn=turn)


def refuse_red_head(gate: Gate, head: str) -> None:
    """Before the queue: a `run --head` whose head already failed a required check exits 1, so it never costs a
    train round. A pending head joins and rides once green."""
    runs = gate.check_runs(head)
    if not any(outcome(run) == "failure" for run in runs.values()):
        return
    failed = [name for name in required_checks(gate) if outcome(runs.get(name)) == "failure"]
    if failed:
        raise GateExit(REFUSED, f"required check failed on head {head[:12]}: {', '.join(failed)}; fix it and re-run "
                                "once the checks are green")


def kept_entry(gate: Gate) -> dict | None:
    """Under state.lock, at a run's exit 3: the entry whose place it keeps. That is its own queue entry, or the entry
    it took the merge lock with when it is out of the queue; None once a re-run's admission owns the PR's entry, or
    its entry left the queue while it waited, or its admission merged (a merged PR needs no place)."""
    if (gate.state.admission(gate.admission_key) or {}).get("state") != "abandoned":
        return None
    entry = next((e for e in gate.state.queue() if e["pr"] == gate.pr), None)
    if entry is not None:
        return entry if entry.get("admission_key") == gate.admission_key else None
    return gate.entry or None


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
        gate.state.sweep()
        owner = gate.state.lock_owner()
        if owner is None:
            print("held: free")
        else:
            print(f"held: {owner.get('pr', '?')} {owner.get('lane', '?')} {int(owner.get('taken_at', 0))}")
        print("queue:")
        now = time.time()
        for index, entry in enumerate(gate.state.queue(), 1):
            liveness = "live" if gate.state.live(entry["pr"]) else "dead"
            print(f"{index}. #{entry['pr']} ({entry.get('lane', '?')}) {liveness}, "
                  f"seen {now - entry['seen_at']:.0f}s ago")
        if owner is not None:
            print(f"owner: {owner.get('kind', 'run')} pid {owner.get('pid', '?')}")
    recover_verification(gate)
    print("receipts:")
    for key, receipt in gate.state.receipts().items():
        if receipt["state"] not in TERMINAL:
            print(f"{key} {receipt['state']} #{receipt['pr']} ({receipt.get('lane') or '?'}) "
                  f"{receipt_owner(gate, key, receipt)}")
    for red, intent in gate.state.repairs().items():
        if intent["phase"] in REPAIR_OPEN:
            print(f"repair {red[:12]} {intent['phase']}" + (f" #{intent['pr']}" if intent.get("pr") else ""))
    return 0


def leave(gate: Gate) -> int:
    with gate.state.locked():
        queue = gate.state.queue()
        entry = next((e for e in queue if e["pr"] == gate.pr), None)
        if entry:
            gate.state.abandon(entry.get("admission_key"), REQUEUE, "left the queue", keeps_place=False)
            gate.state.removed(entry, gate.actor(), "leave")
        gate.state.take_place(gate.pr)  # an explicit leave gives up a kept place too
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
                # a hold never rides a train: drop an earlier run's head now, not when the hold starts up
                gate.state.write_queue([{**e, "head": None} if e["pr"] == gate.pr else e
                                        for e in gate.state.queue()])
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
                    queue = gate.state.queue()
                    for entry in queue:
                        if entry["pr"] == gate.pr:
                            gate.state.removed(entry, gate.actor(), "its hold was not refreshed by take")
                    gate.state.write_queue([e for e in queue if e["pr"] != gate.pr])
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
    finally:
        if gate.admission_key:  # a hold merges nothing: its admission ends with the hold
            with gate.state.locked():
                gate.state.abandon(gate.admission_key, 0, "hold ended")


# repair-macos: the protected revert controller (ZETA-639)


def script_module(name: str):
    """scripts/<name>.py, loaded once by path: the scripts directory is not a package and need not be on sys.path."""
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # its dataclasses resolve their module while it loads
        spec.loader.exec_module(module)
    return module


def revert_tree_module():
    """scripts/macos_revert_tree.py: the one rollback-tree algorithm, for the revert commit and its verification."""
    return script_module("macos_revert_tree")


def repair_command(gate: Gate) -> int:
    """repair-macos: one pass of scripts/merge_gate_repair.py, which imports this module as merge_gate (run as a
    script this module is __main__, so it is registered first: one Gate and one GateExit for both)."""
    sys.modules.setdefault("merge_gate", sys.modules[__name__])
    return script_module("merge_gate_repair").repair_macos(gate)


def macos_streak(gate: Gate) -> tuple[str, dict, str] | None:
    """Red main macOS as (red, its push check, boundary): red is the oldest first-parent main commit whose own push
    macOS ran red after the newest one that ran green (boundary), so a later red of the same streak never moves the
    range (boundary, red]. None only when a green is seen first: main macOS is not red. GateExit(REQUEUE) when main
    cannot be read or no green is within MAIN_WALK: with no boundary nothing is known, so nothing may act on it or
    settle by it. The caller fetched origin/main."""
    code, out = gate.git("rev-list", "--first-parent", f"-{MAIN_WALK}", "origin/main")
    if code:
        raise GateExit(REQUEUE, "cannot list origin/main for main macOS")
    reds: list[tuple[str, dict]] = []
    for sha in out.split():
        check = gate.check_runs(sha).get(MACOS_CHECK)
        if not macos_ran(gate, sha, check):
            continue
        if outcome(check) == "success":
            return (*reds[-1], sha) if reds else None
        reds.append((sha, check))
    raise GateExit(REQUEUE, f"no green main macOS in the last {MAIN_WALK} first-parent commits"
                            + (f" (red since at least {reds[-1][0][:12]})" if reds else "") + "; no boundary")


def rollback(gate: Gate, intent: dict, main_tip: str):
    """The RevertTreeResult of reverting the intent's attributed merges (attribution.revert: the members the failing
    tests reach), else every merge of (boundary, red], onto main_tip; RevertTreeError when none."""
    return revert_tree_module().compute_revert_tree(gate.git, good_commit=intent["boundary"], red_commit=intent["red"],
                                                    main_tip=main_tip, max_commits=MAIN_WALK,
                                                    merges=(intent.get("attribution") or {}).get("revert"))


def revert_tree_matches(gate: Gate, intent: dict, head: str) -> bool:
    """head's tree is exactly the rollback of the intent's range onto the main commit head is based on (its merge
    base with origin/main): the generated revert, plus main merged in, with no other edit."""
    code, base = gate.git("merge-base", head, "origin/main")
    tree_code, tree = gate.git("rev-parse", f"{head}^{{tree}}")
    if code or tree_code:
        return False
    try:
        return rollback(gate, intent, base).tree == tree
    except revert_tree_module().RevertTreeError:
        return False


def macos_revert(gate: Gate, head: str) -> dict:
    """Admit `run --macos-revert` from facts, never from the flag: the controller's proposed intent names this PR,
    its same-repo head branch is that intent's REVERT_BRANCH at head, main macOS is still red from the intent's red
    commit after its boundary (no newer green covers it), and head's tree is exactly the rollback of (boundary, red]
    onto the main commit head is based on. Wait-free, so the run calls it again under the merge lock on the final
    head right before verify_and_merge. Return the record its queue entry and merge receipt keep."""
    gate.fetch()
    intent = next((i for i in gate.state.repairs().values() if i.get("pr") == gate.pr), None)
    if intent is None or intent["phase"] != "proposed":
        raise GateExit(REFUSED, f"#{gate.pr} is not the revert PR of a proposed repair-macos intent")
    pr = gate.read_pr()
    if not same_repo_branch(pr, intent["branch"]) or pr["head"]["sha"] != head:
        raise GateExit(REFUSED, f"#{gate.pr} is not {intent['branch']} of this repository at {head[:12]}")
    try:
        streak = macos_streak(gate)
    except GateExit as error:
        if error.code != REQUEUE:
            raise
        raise GateExit(REFUSED, f"main macOS is unknown: {error}; the revert is not re-checked") from error
    if streak is None or (streak[0], streak[2]) != (intent["red"], intent["boundary"]):
        raise GateExit(REFUSED, f"main macOS is no longer red from {intent['red'][:12]} after "
                                f"{intent['boundary'][:12]}; the revert is stale")
    if not revert_tree_matches(gate, intent, head):
        raise GateExit(REFUSED, f"{head[:12]} is not the exact rollback of {intent['boundary'][:12]}.."
                                f"{intent['red'][:12]} onto main")
    say(f"macOS revert: #{gate.pr} at {head[:12]} is the exact rollback of {intent['boundary'][:12]}.."
        f"{intent['red'][:12]}; main macOS still red there")
    return {"priority": "macos-revert", "red_main": intent["red"], "boundary": intent["boundary"],
            "red_check": MACOS_CHECK, "matched": intent["nodes"], "fix_head": head}


def same_repo_branch(pr: dict, branch: str) -> bool:
    head, base = pr.get("head") or {}, pr.get("base") or {}
    return (head.get("ref") == branch and base.get("ref") == "main" and bool((head.get("repo") or {}).get("full_name"))
            and (head.get("repo") or {}).get("full_name") == (base.get("repo") or {}).get("full_name"))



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
    priority = run_parser.add_mutually_exclusive_group()
    priority.add_argument("--red-main-fix", action="store_true",
                          help="queue ahead of every non-fix entry: main is red and the PR changes a failing test")
    priority.add_argument("--macos-revert", action="store_true",
                          help="the repair-macos revert PR: admitted only on its controller intent and exact tree")
    run_parser.add_argument("--queue-max-min", type=float, default=180.0,
                            help="bound on the time without the merge lock (queued)")
    run_parser.add_argument("--hold-cap-min", type=float, default=float(HOLD_CAP_MIN),
                            help="cap on the whole merge-lock hold, including time the checks wait for a runner")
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
                      ("--queue-grace-seconds", 900.0))),
        (verify_parser, (("--github-poll-seconds", 60.0), ("--rate-limit-seconds", 300.0))),
    ):
        sub.add_argument("--deadline-min", type=float, default=50.0)
        for flag, default in flags:
            sub.add_argument(flag, type=float, default=default, help=argparse.SUPPRESS)
    commands.add_parser("status", help="show the lock holder, the queue, and pending receipts")
    repair_parser = commands.add_parser("repair-macos", help="one pass of the protected main macOS revert controller")
    repair_parser.set_defaults(deadline_min=10.0, github_poll_seconds=60.0, rate_limit_seconds=300.0)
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
    if args.command == "verify" and args.sha and not re.fullmatch(r"[0-9a-f]{40}", args.sha):
        parser.error("verify takes a full 40-character merge sha")
    if args.command in ("run", "verify") and not 0 < args.deadline_min * 60 < MAX_DEADLINE_SECONDS:
        parser.error(f"--deadline-min must be above 0 and below {MAX_DEADLINE_SECONDS // 60}")
    if args.command == "verify-worker" and not -MAX_DEADLINE_SECONDS < args.budget < MAX_DEADLINE_SECONDS:
        parser.error("invalid inherited verifier budget")
    if args.command == "run" and not args.queue_max_min > 0:
        parser.error("--queue-max-min must be above 0")
    if args.command == "run" and not args.hold_cap_min > 0:
        parser.error("--hold-cap-min must be above 0")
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
        if args.command in ("run", "verify", "verify-worker", "hold", "repair-macos"):
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
        commands = {"run": run, "verify": verify_command, "verify-worker": verify_worker,
                    "hold": keep_hold, "take": take, "renew": renew,
                    "release": release, "leave": leave, "status": status,
                    "repair-macos": repair_command}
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
