"""The protected main macOS revert controller (ZETA-639): one pass of `merge_gate.py repair-macos`.

A host timer runs one pass (scripts/repair_macos_timer.sh). repair.lock (never the merge lock) keeps one pass at a
time; a pass never waits, so every wait is a later pass and nothing depends on another merge. Main macOS red is the
streak after the newest first-parent commit whose own push macOS ran green (the boundary, merge_gate.macos_streak):
red is its oldest red commit, so the range (boundary, red] and the intent under repair/<red>.json never move. With
no green boundary in the walk (or main unreadable) the pass changes nothing: it neither starts nor settles an intent.
Evidence comes only from GitHub Actions' `pytest (macos-latest)` check of a ci-macos-main.yml run of the expected
event, branch, and exact SHA (Gate.check_runs drops every workflow_dispatch macOS check, so the confirmation on the
red commit never masks the push result; the pass reads its own confirmation from check_run_list by run id), with an exact "red" verdict and `FAILED tests/x.py::node` lines; a shard no runner took, a
cancel, or an unreadable log is no failure. The pass then pushes CONFIRM_BRANCH at red (never forced) and
dispatches ci-macos-main.yml there once: its concurrency group is per ref, so it never replaces a pending main run,
and no main run is rerun. A dispatch recorded but not listed is retried at most once, 20 min later. Green:
unreproduced; red on none of the first run's nodes: inconclusive; red on some: confirmed. Confirmed attributes
the red (repair_attribute, ZETA-643): only a member of the range that changed a file the failing test files reach
(scripts/macos_test_reach.py) is reverted; none: unattributed, nothing is reverted and the PR that last changed
each failing test file is told (every PR of the range when no PR merge last changed one); a reach that cannot be read reverts the whole range. Then it builds one commit with
the exact rollback tree (scripts/macos_revert_tree.py: the matched members' merges reverted onto origin/main), pushes it as REVERT_BRANCH (red and boundary in the name) and opens one same-repo PR, adopting a
branch or PR an earlier pass left once its tree is exact. It comments once per phase on every suspect PR (the matched members once attributed;
marker-checked, so a crash never double-posts) with the owner lanes from the merge receipts, and keeps one
`merge_gate.py run <pr> --head <h> --macos-revert` alive for the PR; merge_gate.macos_revert admits that run.
Once main macOS is green after the intent's red commit (or a newer streak starts), the pass closes an open revert
PR unmerged, also for a blocked intent. A settled intent's confirm and revert branches are deleted (never forced).

This module imports merge_gate; merge_gate.py loads it for `repair-macos`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import merge_gate
from merge_gate import (
    CONFIRM_BRANCH,
    MACOS_CHECK,
    NO_RUN_SECONDS,
    REFUSED,
    REPAIR_OPEN,
    REQUEUE,
    Gate,
    GateExit,
    failing_nodes,
    macos_streak,
    macos_verdict,
    merged_sha,
    revert_tree_matches,
    revert_tree_module,
    rollback,
    run_id,
    same_repo_branch,
    say,
    train_members,
    try_flock,
)

MACOS_WORKFLOW = ".github/workflows/ci-macos-main.yml"
REVERT_BRANCH = "repair/macos-revert-{red}-{boundary}"
REPAIR_MARK = "<!-- zeta-macos-repair red={red} boundary={boundary} -->"
REPAIR_EVIDENCE_SECONDS = 900  # a red with no readable failed test node is read again at most this often
REPAIR_RUN_SECONDS = 900  # the controller starts a gate run for its revert PR at most this often
REPAIR_RUN_STARTS = 6  # gate runs one revert PR gets before its intent is blocked


def range_owners(gate: Gate, boundary: str, red: str) -> list[dict]:
    """The PRs merged in (boundary, red], oldest first, train members after their train, each with the lane its
    merge receipt names: who the controller tells."""
    code, out = gate.git("log", "--first-parent", "--reverse", "--format=%H %s", f"{boundary}..{red}")
    owners = []
    for line in out.splitlines() if not code else []:
        sha, _, subject = line.partition(" ")
        if match := re.match(r"Merge pull request #(\d+)", subject):
            receipt = gate.state.receipt(sha) or {}
            lanes = {m.get("pr"): m.get("lane") for m in receipt.get("members", []) if isinstance(m, dict)}
            for pr in [int(match.group(1)), *train_members(gate, sha)]:
                owners.append({"pr": pr, "lane": lanes.get(pr) or receipt.get("lane") or "unknown", "merge": sha})
    return owners


def macos_run(gate: Gate, check: dict | None, sha: str, event: str, branch: str, run: int | None = None) -> bool:
    """check is GitHub Actions' macOS aggregate on exactly sha from a ci-macos-main.yml run of event on branch (and
    the run with id run, when given): the only checks the controller takes evidence from."""
    number = run_id(check)
    if (not check or check.get("name") != MACOS_CHECK or check.get("head_sha") != sha or not number
            or (check.get("app") or {}).get("slug") != "github-actions" or run not in (None, int(number))):
        return False
    status, body = gate.api(f"actions/runs/{number}")
    return status == 200 and isinstance(body, dict) and str(body.get("path", "")).split("@")[0] == MACOS_WORKFLOW \
        and (body.get("event"), body.get("head_branch"), body.get("head_sha")) == (event, branch, sha)


def macos_evidence(gate: Gate, check: dict | None, sha: str, event: str, branch: str,
                   run: int | None = None) -> tuple[str, set[str]]:
    """(macos_verdict, failed test nodes) of a check macos_run accepts; ("invalid", set()) for any other source. Only
    an exact "red" names nodes: a shard no runner took, a cancel, or an unreadable log is never a test failure."""
    if not macos_run(gate, check, sha, event, branch, run):
        return "invalid", set()
    verdict = macos_verdict(gate, sha, check)[0]
    return verdict, failing_nodes(gate, check) if verdict == "red" else set()


def remote_branch(gate: Gate, branch: str) -> str | None:
    code, out = gate.git("ls-remote", "origin", f"refs/heads/{branch}")
    if code:
        raise GateExit(REQUEUE, f"git ls-remote origin {branch} failed")
    return out.split()[0] if out else None


def ensure_branch(gate: Gate, branch: str, sha: str) -> bool:
    """branch on origin points at sha, pushed now when absent; never forced. False when it points elsewhere."""
    tip = remote_branch(gate, branch)
    if tip is None:
        gate.git("push", "-q", "origin", f"{sha}:refs/heads/{branch}")
        tip = remote_branch(gate, branch)  # a failed push or a lost race reads what is there
    return tip == sha


def repair_set(gate: Gate, intent: dict, phase: str, reason: str = "") -> None:
    intent["phase"], intent["reason"] = phase, reason
    gate.state.write_repair(intent)


def repair_observe(gate: Gate, intent: dict, check: dict) -> None:
    """observed -> confirming once the red push run names failed test nodes; else read again later."""
    if time.time() - intent.get("evidence_at", 0) < REPAIR_EVIDENCE_SECONDS:
        return
    verdict, nodes = macos_evidence(gate, check, intent["red"], "push", "main")
    intent["evidence_at"] = time.time()
    if not nodes:
        return repair_set(gate, intent, "observed", f"main macOS {verdict} names no failed test node; no action")
    intent["initial"] = {"run": int(run_id(check)), "check": check.get("id"), "nodes": sorted(nodes)}
    repair_set(gate, intent, "confirming")


def confirm_runs(gate: Gate, branch: str, red: str) -> list[dict] | None:
    """The ci-macos-main.yml dispatch runs on branch at exactly red; None when github cannot list them."""
    status, body = gate.api(f"actions/workflows/{Path(MACOS_WORKFLOW).name}/runs?event=workflow_dispatch"
                            f"&branch={branch}&head_sha={red}&per_page=100")
    runs = body.get("workflow_runs") if status == 200 and isinstance(body, dict) else None
    if not isinstance(runs, list):
        return None
    return [run for run in runs if isinstance(run, dict) and str(run.get("path", "")).split("@")[0] == MACOS_WORKFLOW
            and (run.get("event"), run.get("head_branch"), run.get("head_sha")) == ("workflow_dispatch", branch, red)]


def repair_confirm(gate: Gate, intent: dict, _check: dict) -> None:
    """One isolated confirmation: ci-macos-main.yml dispatched on CONFIRM_BRANCH at the red commit (its concurrency
    group is per ref, so it never replaces a pending main run; no main run is rerun). Confirmed only when that run
    is red on at least one test node the push run failed; green is unreproduced; anything else is inconclusive."""
    red = intent["red"]
    branch = CONFIRM_BRANCH.format(red=red)
    confirm = intent.setdefault("confirm", {"branch": branch, "requests": 0})
    if not ensure_branch(gate, branch, red):
        return repair_set(gate, intent, "blocked", f"{branch} exists at another commit")
    runs = confirm_runs(gate, branch, red)
    if runs is None:
        return
    if len(runs) > 1 or (runs and confirm.get("run") not in (None, runs[0].get("id"))):
        return repair_set(gate, intent, "blocked", f"ambiguous confirmation runs on {branch}")
    if not runs:
        if time.time() - confirm.get("requested_at", 0) < NO_RUN_SECONDS:
            return  # a request github may not list yet
        if confirm.get("accepted") or confirm["requests"] >= 2:
            return repair_set(gate, intent, "blocked", f"no confirmation run on {branch} {NO_RUN_SECONDS // 60} min "
                                                       "after its dispatch")
        # recorded before the call: after a crash the listing above settles whether it ran before any retry
        confirm.update(requested_at=time.time(), requests=confirm["requests"] + 1, accepted=None)
        gate.state.write_repair(intent)
        status, _ = gate.api(f"actions/workflows/{Path(MACOS_WORKFLOW).name}/dispatches", "POST", (f"ref={branch}",))
        confirm["accepted"] = status == 204
        gate.state.write_repair(intent)
        say(f"repair {red[:12]}: confirmation dispatch on {branch}: HTTP {status}")
        return
    run = runs[0]
    confirm["run"] = run.get("id")
    if run.get("status") != "completed":
        return gate.state.write_repair(intent)
    checks = [c for c in gate.check_run_list(red) if c.get("name") == MACOS_CHECK and run_id(c) == str(run.get("id"))]
    verdict, nodes = macos_evidence(gate, checks[0] if len(checks) == 1 else None, red, "workflow_dispatch", branch,
                                    run.get("id"))
    if verdict == "wait":
        return gate.state.write_repair(intent)
    confirm.update(verdict=verdict, nodes=sorted(nodes))
    intent["nodes"] = sorted(set(intent["initial"]["nodes"]) & nodes)
    if verdict == "green":
        return repair_set(gate, intent, "unreproduced", f"confirmation run {run.get('id')} on {red[:12]} is green")
    if not intent["nodes"]:
        return repair_set(gate, intent, "inconclusive", f"confirmation run {run.get('id')} is {verdict} and fails none "
                                                        "of the first run's test nodes")
    repair_set(gate, intent, "confirmed")


def range_members(gate: Gate, intent: dict) -> list[dict]:
    """Each PR of the range with the merge commit that brought its change (the one a revert undoes) and the files it
    changed there: a gate train's members by their merges into the train (the train PR itself is only its members),
    any other PR by its main merge. A member whose train merge is not found shares the whole train merge."""
    members, trains = [], {}
    for owner in intent["owners"]:
        trains.setdefault(owner["merge"], []).append(owner)
    for merge, rows in trains.items():
        units: dict[int, str] = {}
        if inside := set(train_members(gate, merge)):
            code, out = gate.git("log", "--first-parent", "--format=%H %s", f"{merge}^1..{merge}^2")
            for line in out.splitlines() if not code else []:
                sha, _, subject = line.partition(" ")
                if match := re.match(r"Merge pull request #(\d+)\b", subject):
                    units.setdefault(int(match.group(1)), sha)
            rows = [row for row in rows if row["pr"] in inside]  # the train PR's own row is only its members
        for row in rows:
            commit = units.get(row["pr"], merge)
            code, out = gate.git("diff", "--no-renames", "--name-only", f"{commit}^1", commit)
            if code:
                raise reach_module().ReachError(f"cannot read the change of #{row['pr']} ({commit[:12]})")
            members.append({**row, "commit": commit, "files": out.splitlines()})
    return members


def last_changers(gate: Gate, red: str, tests: list[str]) -> list[dict]:
    """For each test file, the PR whose merge last changed it on main's first-parent chain up to red (a train's
    member when its merge into the train is found), with the owner lane its merge receipt names."""
    told = []
    for test in tests:
        code, out = gate.git("log", "--first-parent", "-1", "--format=%H %s", red, "--", test)
        sha, _, subject = out.partition(" ")
        if code or not (match := re.match(r"Merge pull request #(\d+)", subject)):
            continue
        pr, receipt = int(match.group(1)), gate.state.receipt(sha) or {}
        if train_members(gate, sha):
            code, out = gate.git("log", "--first-parent", "-1", "--format=%s", f"{sha}^1..{sha}^2", "--", test)
            if not code and (member := re.match(r"Merge pull request #(\d+)", out)):
                pr = int(member.group(1))
        lanes = {m.get("pr"): m.get("lane") for m in receipt.get("members", []) if isinstance(m, dict)}
        told.append({"pr": pr, "lane": lanes.get(pr) or receipt.get("lane") or "unknown", "merge": sha, "test": test})
    return told


def repair_attribute(gate: Gate, intent: dict) -> None:
    """A confirmed red is a member's only when that member changed a file the failing test files reach at red
    (scripts/macos_test_reach.py): attribution.revert names the merges to undo, matched members only. None reached:
    unattributed, nothing is reverted and the PR that last changed each failing test file is told (every PR of the
    range too when no PR merge last changed one: someone must fix forward). A reach or a
    member change that cannot be read keeps the old rule: every merge of the range (revert None)."""
    tests = sorted({node.split("::")[0] for node in intent["nodes"]})
    attribution = intent["attribution"] = {"tests": tests, "reach": None, "fallback": None, "revert": None,
                                           "members": []}
    errors = reach_module().ReachError
    try:
        reach = reach_module().file_reach(gate.git, intent["red"], tests)
        members = range_members(gate, intent)
    except errors as error:
        attribution["fallback"] = f"reach unknown ({error}): every merge of the range is reverted"
        return gate.state.write_repair(intent)
    attribution["reach"] = len(reach)
    attribution["members"] = [{key: m[key] for key in ("pr", "lane", "merge", "commit")}
                              | {"matched": reach_module().reaches(reach, m["files"])[:5]} for m in members]
    attribution["revert"] = list(dict.fromkeys(m["commit"] for m in attribution["members"] if m["matched"]))
    if attribution["revert"]:
        return gate.state.write_repair(intent)
    tell = attribution["tell"] = last_changers(gate, intent["red"], tests)
    orphans = sorted(set(tests) - {t["test"] for t in tell})
    if orphans:  # no PR merge last changed these test files: nobody owns them, so every PR of the range is told
        told = {t["pr"] for t in tell}
        tell.extend({**o, "test": None} for o in intent["owners"] if o["pr"] not in told)
        attribution["orphans"] = orphans
    repair_set(gate, intent, "unattributed", f"no PR merged in {intent['boundary'][:12]}..{intent['red'][:12]} changes "
                                             f"a file the failing tests reach ({len(reach)} files)"
               + (f"; no PR merge last changed {', '.join(orphans)}: every PR of the range is told" if orphans else ""))


def reach_module():
    return merge_gate.script_module("macos_test_reach")


def suspects(intent: dict) -> list[dict]:
    """Who the controller tells and, once confirmed, whose merges it reverts: the PRs that last changed the failing
    test files when unattributed, the matched members when attributed, else every PR of the range."""
    attribution = intent.get("attribution") or {}
    if intent["phase"] == "unattributed":
        return attribution.get("tell", [])
    if attribution.get("revert"):
        return [m for m in attribution["members"] if m["matched"]]
    return intent["owners"]


def revert_title(intent: dict) -> str:
    prs = ", ".join(f"#{n}" for n in dict.fromkeys(o["pr"] for o in suspects(intent)))
    return f"revert(main): main macOS red at {intent['red'][:12]} ({prs})"


def revert_body(intent: dict) -> str:
    attribution = intent.get("attribution") or {}
    rows = "\n".join(f"| #{o['pr']} | {o['lane']} | `{o.get('commit', o['merge'])}` |" for o in suspects(intent))
    kept = ", ".join(f"#{m['pr']}" for m in attribution.get("members", []) if not m["matched"]) or "none"
    scope = (f"the merges of the PRs that change a file the failing test files reach ({attribution['reach']} files); "
             f"kept, they reach none: {kept}"
             if attribution.get("revert") else f"every merge of that first-parent range ({attribution.get('fallback')})"
             if attribution.get("fallback") else "every merge of that first-parent range")
    nodes = "\n".join(f"- `{node}`" for node in intent["nodes"])
    confirm = intent["confirm"]
    return (f"{REPAIR_MARK.format(red=intent['red'], boundary=intent['boundary'])}\n"
            f"Generated by `scripts/merge_gate.py repair-macos`. Main macOS failed on `{intent['red']}`, the first "
            f"main commit with red macOS after `{intent['boundary']}` (green). The push run "
            f"{intent['initial']['run']} and the isolated confirmation run {confirm['run']} on "
            f"`{confirm['branch']}` failed the same test nodes:\n\n{nodes}\n\n"
            f"This PR reverts {scope}, as one commit:\n\n"
            f"| PR | owner lane | merge |\n|---|---|---|\n{rows}\n\n"
            "It merges only through `merge_gate.py run --macos-revert`: the required checks and `merge resolution` "
            "on its exact head, then, right before the merge, main macOS still red from that commit and the head "
            "tree exactly this rollback onto current main. To keep a PR, close this one and fix forward.")


def repair_propose(gate: Gate, intent: dict, _check: dict) -> None:
    """confirmed -> proposed: the one revert branch for (red, boundary), never forced, and its one PR. A branch or PR
    left by a crashed pass is adopted once its tree is the exact rollback; anything else blocks."""
    branch = intent["branch"] = REVERT_BRANCH.format(red=intent["red"][:12], boundary=intent["boundary"][:12])
    _, main = gate.git("rev-parse", "origin/main")
    tree_errors = revert_tree_module().RevertTreeError
    tip = remote_branch(gate, branch)
    if "attribution" not in intent:  # also for an intent confirmed by a controller before attribution
        repair_attribute(gate, intent)
        if intent["phase"] != "confirmed":
            return
    if tip is None:
        try:
            result = rollback(gate, intent, main)
        except revert_tree_module().RevertConflictError as error:
            return repair_set(gate, intent, "conflict", f"the revert conflicts with main: {error}")
        except tree_errors as error:
            return repair_set(gate, intent, "blocked", f"no rollback tree: {error}")
        intent["merges"] = list(result.merge_commits)
        prs = ", ".join(f"#{n}" for n in dict.fromkeys(o["pr"] for o in suspects(intent)))
        code, commit = gate.git("commit-tree", result.tree, "-p", main, "-m",
                                f"Revert main macOS red range {intent['boundary'][:12]}..{intent['red'][:12]}\n\n"
                                f"Reverts {prs}: main macOS failed {', '.join(intent['nodes'])} twice.")
        if code:
            raise GateExit(REFUSED, f"cannot build the revert commit for {branch}")
        gate.git("push", "-q", "origin", f"{commit}:refs/heads/{branch}")
        tip = remote_branch(gate, branch)
        if tip is None:
            return gate.state.write_repair(intent)  # the push failed: the next pass retries
    if gate.git("fetch", "-q", "origin", f"refs/heads/{branch}")[0] or not revert_tree_matches(gate, intent, tip):
        return repair_set(gate, intent, "blocked", f"{branch} at {tip[:12]} is not the exact rollback tree")
    pr = find_revert_pr(gate, branch)
    if pr is None:
        status, pr = gate.api("pulls", "POST", (f"title={revert_title(intent)}", f"head={branch}", "base=main",
                                                f"body={revert_body(intent)}"))
        if status != 201 or not isinstance(pr, dict) or not isinstance(pr.get("number"), int):
            say(f"repair {intent['red'][:12]}: creating the revert PR: HTTP {status}; the next pass finds or retries it")
            return gate.state.write_repair(intent)
    intent["pr"] = pr["number"]
    repair_set(gate, intent, "proposed")


def find_revert_pr(gate: Gate, branch: str) -> dict | None:
    """The PR, of any state, whose same-repo head branch is branch (newest 100 PRs)."""
    status, body = gate.api("pulls?state=all&sort=created&direction=desc&per_page=100")
    if status != 200 or not isinstance(body, list):
        raise GateExit(REQUEUE, f"cannot list pull requests: HTTP {status}")
    return next((pr for pr in body if isinstance(pr, dict) and same_repo_branch(pr, branch)), None)


def repair_proposed(gate: Gate, intent: dict, _check: dict) -> None:
    """Follow the revert PR: merged or closed settles the intent; else keep one gate run for it alive (pr lock),
    started at most every REPAIR_RUN_SECONDS. The gate run waits outside this controller and its lock."""
    pr = gate.read_pr(intent["pr"])
    if merged_sha(pr):
        return repair_set(gate, intent, "merged", f"#{intent['pr']} merged as {merged_sha(pr)[:12]}")
    if pr.get("state") != "open":
        return repair_set(gate, intent, "closed", f"#{intent['pr']} closed without merging")
    head = pr["head"]["sha"]
    if not same_repo_branch(pr, intent["branch"]) or gate.git("fetch", "-q", "origin", f"refs/heads/{intent['branch']}")[0] \
            or not revert_tree_matches(gate, intent, head):
        return repair_set(gate, intent, "blocked", f"#{intent['pr']} head {head[:12]} is not the exact rollback tree")
    with gate.state.locked():
        live = gate.state.live(intent["pr"])
    starts = intent.setdefault("runs", [])
    if live or (starts and time.time() - starts[-1] < REPAIR_RUN_SECONDS):
        return
    if len(starts) >= REPAIR_RUN_STARTS:
        return repair_set(gate, intent, "blocked", f"{len(starts)} gate runs did not merge #{intent['pr']}")
    starts.append(time.time())
    gate.state.write_repair(intent)
    with gate.state.path(f"repair/{intent['red']}.run.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(merge_gate.__file__), "--state-dir", str(gate.state.root.absolute()), "run",
             str(intent["pr"]), "--head", head, "--macos-revert", "--lane", "macos-repair"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    say(f"repair {intent['red'][:12]}: gate run for #{intent['pr']} at {head[:12]} started (pid {proc.pid})")


REPAIR_STEPS = {"observed": repair_observe, "confirming": repair_confirm, "confirmed": repair_propose,
                "proposed": repair_proposed}


def repair_supersede(gate: Gate, intent: dict) -> None:
    """Main macOS is no longer red from this intent's red commit (a green is seen first, or a newer streak): a
    merged revert settles as merged; an open one is closed, never merged. Also for a blocked intent, so its open PR
    is never left for a hand merge of a stale revert."""
    pr = gate.read_pr(intent["pr"]) if intent.get("pr") else None
    if pr and merged_sha(pr):
        return repair_set(gate, intent, "merged", f"#{intent['pr']} merged as {merged_sha(pr)[:12]}")
    if pr and pr.get("state") == "open":
        status, _ = gate.api(f"pulls/{intent['pr']}", "PATCH", ("state=closed",))
        if status != 200:
            say(f"repair {intent['red'][:12]}: closing #{intent['pr']}: HTTP {status}; the next pass retries")
            return
    repair_set(gate, intent, "superseded", f"main macOS is no longer red from {intent['red'][:12]}")


def repair_branches(gate: Gate, intent: dict) -> None:
    """Delete a settled intent's branches once, never forced: the confirm branch only at its red commit, the revert
    branch only when this controller pushed or adopted it. A failed read or delete is retried on a later pass."""
    branches = [(CONFIRM_BRANCH.format(red=intent["red"]), intent["red"])] if intent.get("confirm") else []
    if intent.get("branch") and (intent.get("pr") or intent.get("merges")):
        branches.append((intent["branch"], None))
    try:
        for branch, sha in branches:
            tip = remote_branch(gate, branch)
            if tip is not None and sha in (None, tip) and gate.git("push", "-q", "origin", "--delete",
                                                                  f"refs/heads/{branch}")[0]:
                return
    except GateExit:
        return
    intent["branches_deleted"] = True
    gate.state.write_repair(intent)


REPAIR_NOTES = {
    "proposed": "opened the revert PR #{pr}; it merges through the protected gate",
    "merged": "the revert PR #{pr} merged",
    "closed": "the revert PR #{pr} was closed without merging; nothing is reverted",
    "superseded": "main macOS is no longer red from this commit; the revert PR #{pr} is closed unmerged",
    "unreproduced": "the isolated confirmation run is green: not reproduced, nothing is reverted",
    "inconclusive": "the confirmation gave no matching test failure: nothing is reverted",
    "conflict": "the revert conflicts with current main: nothing is reverted; fix forward",
    "blocked": "the controller stopped: nothing more is reverted automatically",
    "unattributed": "no PR merged in this range changes a file the failing tests reach, so nothing is reverted; please "
                    "fix forward",
}


def told_heading(intent: dict) -> str:
    if intent["phase"] != "unattributed":
        return "Suspect PRs"
    if (intent.get("attribution") or {}).get("orphans"):
        return "Last changers of the failing test files, and every PR of the range (none reaches them)"
    return "Last changer of the failing test file"


def repair_notify(gate: Gate, intent: dict) -> None:
    """One comment per suspect PR and phase, found again by its marker after a crash. Delivery never changes the
    intent's safety state: a failed comment is retried on a later pass."""
    phase = intent["phase"]
    if phase not in REPAIR_NOTES or (phase == "superseded" and not intent.get("pr")):
        return
    mark = f"<!-- zeta-macos-repair red={intent['red']} phase={phase} -->"
    told = suspects(intent)
    owners = "\n".join(f"- #{o['pr']} (lane {o['lane']}, merge `{o['merge'][:12]}`)" for o in told)
    attribution = intent.get("attribution") or {}
    scope = (f"\n\nThe failing test files reach {attribution['reach']} files; no PR merged in the range changes one: "
             + ", ".join(f"#{n}" for n in dict.fromkeys(o["pr"] for o in intent["owners"]))
             if phase == "unattributed" else "")
    body = (f"{mark}\nmain macOS red at `{intent['red']}` (range after `{intent['boundary'][:12]}`, push run "
            f"{intent.get('initial', {}).get('run')}): "
            f"{REPAIR_NOTES[phase].format(pr=intent.get('pr'))}. {intent.get('reason', '')}\n\n"
            f"Failed test nodes: {', '.join(f'`{n}`' for n in intent.get('nodes') or intent.get('initial', {}).get('nodes', [])) or 'none'}"
            f"{scope}\n\n{told_heading(intent)} "
            f"and owner lanes:\n{owners}")
    for pr in dict.fromkeys(o["pr"] for o in told):
        key = f"{pr}:{phase}"
        if key in intent["notified"]:
            continue
        status, comments = gate.api(f"issues/{pr}/comments?per_page=100")
        if not (status == 200 and isinstance(comments, list)
                and any(isinstance(c, dict) and mark in str(c.get("body", "")) for c in comments)):
            status, _ = gate.api(f"issues/{pr}/comments", "POST", (f"body={body}",))
            if status != 201:
                say(f"repair {intent['red'][:12]}: comment on #{pr}: HTTP {status}; the next pass retries")
                continue
        intent["notified"].append(key)
        gate.state.write_repair(intent)


def repair_macos(gate: Gate) -> int:
    """One controller pass (a host timer runs it; see the module doc). Only one runs: repair.lock, never the merge
    lock. It reads main once, settles intents main moved past, and advances the intent of the current red streak
    as far as it can without waiting; every wait is a later pass."""
    fd = try_flock(gate.state.path("repair.lock"))
    if fd is None:
        say("another repair-macos pass holds repair.lock")
        return 0
    try:
        gate.fetch()
        try:
            streak, unknown = macos_streak(gate), None
        except GateExit as error:
            if error.code != REQUEUE:
                raise
            streak, unknown = None, str(error)
        for red, intent in gate.state.repairs().items():
            moved_past = unknown is None and (streak is None or streak[0] != red)
            if moved_past and (intent["phase"] in REPAIR_OPEN or (intent["phase"] == "blocked" and intent.get("pr"))):
                repair_supersede(gate, intent)
            if intent["phase"] not in REPAIR_OPEN and not intent.get("branches_deleted") \
                    and (intent["phase"] != "blocked" or moved_past):
                repair_branches(gate, intent)
            repair_notify(gate, intent)
        if unknown is not None:
            say(f"main macOS is unknown ({unknown}); nothing changes")
            return 0
        if streak is None:
            say("main macOS is not red after a green boundary; nothing to repair")
            return 0
        red, check, boundary = streak
        intent = gate.state.repair(red)
        if intent is None:
            intent = {"red": red, "boundary": boundary, "phase": "observed", "created_at": time.time(),
                      "owners": range_owners(gate, boundary, red), "notified": []}
            gate.state.write_repair(intent)
        if intent["boundary"] != boundary:
            repair_set(gate, intent, "blocked", f"the boundary moved from {intent['boundary'][:12]} to {boundary[:12]}")
        while intent["phase"] in REPAIR_STEPS:
            phase = intent["phase"]
            REPAIR_STEPS[phase](gate, intent, check)
            if intent["phase"] == phase:
                break
        repair_notify(gate, intent)
        say(f"repair {red[:12]}: {intent['phase']}" + (f" ({intent['reason']})" if intent.get("reason") else ""))
        return 0
    finally:
        os.close(fd)
