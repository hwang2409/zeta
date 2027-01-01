"""merge_gate.py repair-macos (ZETA-639) and `run --macos-revert`, against real git and the scripted fake gh."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

import pytest

from tests.test_merge_gate import (
    MAC,
    PENDING,
    PY312,
    REQUIRED,
    Harness,
    git,
    harnessed,
    merge_sha,
    pr_reply,
)


@pytest.fixture(name="gate")
def gate_fixture(tmp_path: Path):
    yield from harnessed(tmp_path)


APP = {"slug": "github-actions"}
PUSH_RUN, CONFIRM_RUN, REVERT = 501, 601, 40
NODE = "tests/test_x.py::test_a"
LOG = f"2026-12-30T00:00:00Z FAILED {NODE} - AssertionError\n"
WORKFLOW = ".github/workflows/ci-macos-main.yml"
REPO = {"full_name": "o/r"}


def mac_check(cid: int, sha: str, run: int, conclusion: str = "failure") -> dict:
    return {"id": cid, "name": MAC, "status": "completed", "conclusion": conclusion, "head_sha": sha, "app": APP,
            "details_url": f"https://github.com/o/r/actions/runs/{run}/job/{cid}"}


def checks(sha: str, *macs: dict, extra: tuple[str, ...] = ()) -> dict:
    names = [*REQUIRED, PY312, *extra]
    return {"body": {"check_runs": [
        {"id": index, "name": name, "status": "completed", "conclusion": "success", "head_sha": sha}
        for index, name in enumerate(names, 1)] + list(macs)}}


def wf_run(run: int, sha: str, event: str, branch: str, status: str = "completed",
           conclusion: str | None = "failure") -> dict:
    return {"id": run, "path": WORKFLOW, "event": event, "head_branch": branch, "head_sha": sha, "status": status,
            "conclusion": conclusion, "run_attempt": 1}


def jobs(*shards: tuple[int, str]) -> dict:
    return {"body": {"jobs": [{"id": job, "name": f"pytest (macos-latest, shard {n}/2)", "conclusion": conclusion}
                              for n, (job, conclusion) in enumerate(shards, 1)]}}


def land(gate: Harness, pr: int, files: dict[str, str]) -> str:
    repo = gate.repo
    side = repo.pull(pr, files)
    git(repo.work, "checkout", "-q", "main")
    git(repo.work, "merge", "-q", "--no-ff", "-m", f"Merge pull request #{pr} from o/b{pr}", side)
    git(repo.work, "push", "-q", "origin", "main")
    repo.main = git(repo.work, "rev-parse", "HEAD")
    return repo.main


class Main:
    """Main: base (tests/test_x.py), G = #21 (macOS green), R = #22 (edits tests/test_x.py; push macOS red on NODE),
    T = #23 (no macOS yet)."""

    def __init__(self, gate: Harness) -> None:
        (gate.repo.work / "tests").mkdir(exist_ok=True)
        gate.repo.advance_main({"tests/test_x.py": "def test_a():\n    assert True\n"})
        self.base = gate.repo.main
        self.good = land(gate, 21, {"pr21.txt": "x"})
        self.red = land(gate, 22, {"tests/test_x.py": "def test_a():\n    assert False\n"})
        self.tip = land(gate, 23, {"pr23.txt": "x"})
        self.stub(gate)

    def stub(self, gate: Harness) -> None:
        """github for good (macOS green), red (push macOS red on NODE), and tip (no macOS yet)."""
        self.confirm = f"repair/macos-confirm-{self.red}"
        self.branch = f"repair/macos-revert-{self.red[:12]}-{self.good[:12]}"
        gate.set(f"GET commits/{self.good}/check-runs", checks(self.good, mac_check(10, self.good, 400, "success")))
        gate.set(f"GET commits/{self.red}/check-runs", checks(self.red, mac_check(20, self.red, PUSH_RUN)))
        gate.set(f"GET commits/{self.tip}/check-runs", checks(self.tip))
        gate.set(f"GET actions/runs/{PUSH_RUN}", {"body": wf_run(PUSH_RUN, self.red, "push", "main")})
        gate.set(f"GET actions/runs/{PUSH_RUN}/jobs", jobs((901, "success"), (902, "failure")))
        gate.set("LOG actions/jobs/902/logs", {"text": LOG})
        gate.set("GET actions/workflows/ci-macos-main.yml/runs", {"body": {"workflow_runs": []}})
        gate.set("POST actions/workflows/ci-macos-main.yml/dispatches", {"status": 204, "body": {}})
        gate.set("GET pulls", {"body": []})
        gate.set("POST pulls", {"status": 201, "body": {"number": REVERT}})
        gate.set(f"GET pulls/{REVERT}", self.revert_reply())
        gate.set("GET issues/*/comments", {"body": []})
        gate.set("POST issues/*/comments", {"status": 201, "body": {}})

    def revert_reply(self, ref: str | None = None) -> dict:
        body = {**pr_reply("")["body"], "number": REVERT, "head": {"ref": ref or self.branch, "repo": REPO},
                "base": {"ref": "main", "repo": REPO}}
        return {"body": body, "branch": ref or self.branch}

    def confirm_done(self, gate: Harness, conclusion: str, log: str = LOG) -> None:
        """The confirmation dispatch ran on the red commit: its check lands on red beside the push check."""
        gate.set("GET actions/workflows/ci-macos-main.yml/runs", {"body": {"workflow_runs": [
            wf_run(CONFIRM_RUN, self.red, "workflow_dispatch", self.confirm, conclusion=conclusion)]}})
        gate.set(f"GET actions/runs/{CONFIRM_RUN}",
                 {"body": wf_run(CONFIRM_RUN, self.red, "workflow_dispatch", self.confirm, conclusion=conclusion)})
        gate.set(f"GET commits/{self.red}/check-runs", checks(
            self.red, mac_check(20, self.red, PUSH_RUN), mac_check(30, self.red, CONFIRM_RUN, conclusion)))
        shard = "failure" if conclusion == "failure" else "success"
        gate.set(f"GET actions/runs/{CONFIRM_RUN}/jobs", jobs((903, shard), (904, "success")))
        gate.set("LOG actions/jobs/903/logs", {"text": log})


def intent(gate: Harness, red: str) -> dict:
    return json.loads((gate.state / "repair" / f"{red}.json").read_text())


def count(gate: Harness, key: str) -> int:
    return gate.call_keys().count(key)


def held_lock(gate: Harness, name: str):
    gate.state.mkdir(exist_ok=True)
    handle = open(gate.state / name, "a")  # noqa: SIM115  (the caller closes it)
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def reset(gate: Harness, key: str) -> None:
    """Replay key's replies from the first: the fake gh counts calls per key across runs."""
    counts = gate.tmp / "scenario.json.counts"
    data = json.loads(counts.read_text())
    data.pop(key, None)
    counts.write_text(json.dumps(data))


def repair(gate: Harness) -> str:
    code, output = gate.run("repair-macos")
    assert code == 0, output
    return output


def proposed(gate: Harness) -> Main:
    """Run the controller from a confirmed red to an open revert PR (its gate run held off by the PR's lock)."""
    main = Main(gate)
    lock = held_lock(gate, f"pr-{REVERT}.lock")
    try:
        repair(gate)
        main.confirm_done(gate, "failure")
        output = repair(gate)
    finally:
        lock.close()
    assert intent(gate, main.red)["phase"] == "proposed", output
    return main


def test_confirmed_red_opens_one_exact_revert_pr_once(gate: Harness) -> None:
    main = Main(gate)
    lock = held_lock(gate, f"pr-{REVERT}.lock")
    try:
        output = repair(gate)
        state = intent(gate, main.red)
        assert state["phase"] == "confirming" and state["boundary"] == main.good, output
        assert state["initial"] == {"run": PUSH_RUN, "check": 20, "nodes": [NODE]}
        assert state["owners"] == [{"pr": 22, "lane": "unknown", "merge": main.red}]
        # the isolated confirmation: a branch at exactly red, one dispatch of the existing workflow, no main rerun
        assert git(gate.repo.origin, "rev-parse", main.confirm) == main.red
        assert count(gate, "POST actions/workflows/ci-macos-main.yml/dispatches") == 1
        assert not any(key.startswith("rerun") for key in gate.call_keys())
        gate.set("GET actions/workflows/ci-macos-main.yml/runs", {"body": {"workflow_runs": [
            wf_run(CONFIRM_RUN, main.red, "workflow_dispatch", main.confirm, "in_progress", None)]}})
        repair(gate)
        assert intent(gate, main.red)["phase"] == "confirming"
        main.confirm_done(gate, "failure")
        output = repair(gate)
        state = intent(gate, main.red)
        assert (state["phase"], state["pr"], state["nodes"]) == ("proposed", REVERT, [NODE]), output
        tip = git(gate.repo.origin, "rev-parse", main.branch)
        # one commit on main whose tree is main with #22 undone; nothing else changed
        assert git(gate.repo.origin, "rev-parse", f"{tip}^") == main.tip
        assert git(gate.repo.origin, "diff", "--name-only", main.tip, tip) == "tests/test_x.py"
        assert git(gate.repo.origin, "rev-parse", f"{tip}:tests/test_x.py") == git(
            gate.repo.origin, "rev-parse", f"{main.good}:tests/test_x.py")
        posted = [c for c in gate.calls() if c["key"] == "POST pulls"]
        assert len(posted) == 1 and f"head={main.branch}" in posted[0]["argv"] and "base=main" in posted[0]["argv"]
        assert count(gate, "POST issues/22/comments") == 1
        before = gate.call_keys()
        repair(gate)  # idempotent: no second push, PR, dispatch, or comment
        after = gate.call_keys()[len(before):]
        assert not [k for k in after if k.startswith(("POST", "PATCH"))], after
        assert git(gate.repo.origin, "rev-parse", main.branch) == tip
    finally:
        lock.close()
    assert gate.lock_free("merge.lock")


def test_controller_adopts_the_pr_a_crashed_pass_opened(gate: Harness) -> None:
    main = proposed(gate)
    state = intent(gate, main.red)
    del state["pr"]
    state["phase"] = "confirmed"
    (gate.state / "repair" / f"{main.red}.json").write_text(json.dumps(state))
    gate.set("GET pulls", {"body": [main.revert_reply()["body"]]})
    lock = held_lock(gate, f"pr-{REVERT}.lock")
    try:
        repair(gate)
    finally:
        lock.close()
    assert intent(gate, main.red)["pr"] == REVERT
    assert count(gate, "POST pulls") == 1


def test_one_controller_pass_at_a_time(gate: Harness) -> None:
    Main(gate)
    lock = held_lock(gate, "repair.lock")
    try:
        output = repair(gate)
    finally:
        lock.close()
    assert "another repair-macos pass holds repair.lock" in output
    assert gate.calls() == []


@pytest.mark.parametrize("case", ["cancelled shard, other green", "log unreadable", "no node named"])
def test_red_with_no_named_test_failure_never_starts_a_repair(gate: Harness, case: str) -> None:
    main = Main(gate)
    if case == "cancelled shard, other green":  # the shape of the recent main macOS infra reds
        gate.set(f"GET actions/runs/{PUSH_RUN}/jobs", jobs((901, "success"), (902, "cancelled")))
    elif case == "log unreadable":
        gate.set("LOG actions/jobs/902/logs", {"exit": 1, "text": ""})
    else:
        gate.set("LOG actions/jobs/902/logs", {"text": "FAILED tests/test_x.py - collection error\n"})
    output = repair(gate)
    if case == "cancelled shard, other green":  # no test ran: not a red main macOS result at all
        assert not (gate.state / "repair").exists() and "nothing to repair" in output, output
    else:
        assert intent(gate, main.red)["phase"] == "observed", output
    assert count(gate, "POST actions/workflows/ci-macos-main.yml/dispatches") == 0
    assert "confirm" not in git(gate.repo.origin, "branch", "--list", "repair/*")


@pytest.mark.parametrize("conclusion, log, phase", [
    ("success", LOG, "unreproduced"),
    ("failure", "FAILED tests/test_x.py::test_b - KeyError\n", "inconclusive"),  # same file, other node
])
def test_unconfirmed_red_reverts_nothing_and_keeps_the_push_red(
    gate: Harness, conclusion: str, log: str, phase: str
) -> None:
    main = Main(gate)
    repair(gate)
    main.confirm_done(gate, conclusion, log)
    output = repair(gate)
    assert intent(gate, main.red)["phase"] == phase, output
    assert count(gate, "POST pulls") == 0 and "revert" not in git(gate.repo.origin, "branch", "--list", "repair/*")
    assert count(gate, "POST issues/22/comments") == 1
    # the confirmation check on red never masks its push result: the existing file hold still refuses
    head = gate.repo.pull(41, {"tests/test_x.py": "other\n"})
    gate.set("GET pulls/41", pr_reply(head))
    gate.set(f"GET commits/{head}/check-runs", checks(head, extra=("merge resolution",)))  # unlabeled: no PR macOS
    gate.set("DELETE issues/41/labels/macos-run", {"status": 404, "body": {}})  # the hold requests one PR macOS run
    gate.set("POST issues/41/labels", {"body": [{"name": "macos-run"}]})
    code, output = gate.run("run", "41", "--lane", "a")
    assert code == 1 and f"main macOS red on {main.red[:12]}" in output and gate.merges() == [], output


def revert_checks(gate: Harness, main: Main) -> str:
    tip = git(gate.repo.origin, "rev-parse", main.branch)
    gate.repo.publish(REVERT, tip)  # like github, refs/pull/<n>/head follows the PR branch
    gate.set(f"GET commits/{tip}/check-runs", checks(tip, extra=("merge resolution",)))
    return tip


def test_exact_revert_passes_the_file_hold_and_merges_through_the_gate(gate: Harness) -> None:
    main = proposed(gate)
    tip = revert_checks(gate, main)
    gate.set(f"DELETE issues/{REVERT}/labels/macos-run", {"status": 404, "body": {}})  # the hold requests one PR macOS run
    gate.set(f"POST issues/{REVERT}/labels", {"body": [{"name": "macos-run"}]})
    code, output = gate.run("run", str(REVERT), "--head", tip, "--lane", "x")  # as a plain PR: the file hold
    assert code == 1 and "fails tests/test_x.py, which this PR changes" in output, output
    code, output = gate.run("run", str(REVERT), "--head", tip, "--macos-revert", "--lane", "macos-repair")
    assert code == 0, output
    assert [argv[2] for argv in gate.merges()] == [str(REVERT)]
    receipt = gate.receipt(merge_sha(REVERT))
    assert (receipt["priority"], receipt["red_main"], receipt["boundary"]) == ("macos-revert", main.red, main.good)
    assert receipt["solo"] == "macos-revert"
    keys = gate.call_keys()
    assert keys.index(f"GET commits/{tip}/check-runs") < keys.index(f"merge {REVERT}")
    # merged: the next pass settles the intent and tells the suspect PR
    repair(gate)
    assert intent(gate, main.red)["phase"] == "merged"
    assert count(gate, "POST issues/22/comments") == 2


@pytest.mark.parametrize("case, why", [
    ("other PR", "is not the revert PR of a proposed repair-macos intent"),
    ("wrong branch", "is not repair/macos-revert-"),
    ("fork", "is not repair/macos-revert-"),
    ("edited tree", "is not the exact rollback"),
    ("newer green", "main macOS is no longer red"),
])
def test_macos_revert_is_refused_before_the_queue_unless_it_is_the_exact_repair(
    gate: Harness, case: str, why: str
) -> None:
    main = proposed(gate)
    pr, tip = REVERT, revert_checks(gate, main)
    if case == "other PR":  # an arbitrary patch cannot claim the override
        pr, tip = 41, gate.repo.pull(41, {"tests/test_x.py": "def test_a():\n    assert True\n"})
        gate.set("GET pulls/41", pr_reply(tip))
    elif case == "wrong branch":
        git(gate.repo.work, "push", "-q", "origin", f"{tip}:refs/heads/elsewhere")
        gate.set(f"GET pulls/{REVERT}", main.revert_reply("elsewhere"))
    elif case == "fork":
        reply = main.revert_reply()
        reply["body"]["head"]["repo"] = {"full_name": "someone/r"}
        gate.set(f"GET pulls/{REVERT}", reply)
    elif case == "edited tree":
        git(gate.repo.work, "fetch", "-q", "origin", main.branch)
        git(gate.repo.work, "checkout", "-q", "--detach", "FETCH_HEAD")
        tip = gate.repo.commit("sneak", {"pr23.txt": "changed"})
        git(gate.repo.work, "push", "-q", "origin", f"{tip}:refs/heads/{main.branch}")
    else:
        gate.set(f"GET commits/{main.tip}/check-runs", checks(main.tip, mac_check(40, main.tip, 700, "success")))
    code, output = gate.run("run", str(pr), "--head", tip, "--macos-revert", "--lane", "x")
    assert code == 7 and "--macos-revert refused" in output and why in output, output
    assert "took the merge lock" not in output and gate.merges() == []


def test_revert_stale_at_merge_time_fails_closed_without_a_normal_merge(gate: Harness) -> None:
    main = proposed(gate)
    tip = revert_checks(gate, main)
    green, go = gate.tmp / "main-green", gate.tmp / "checks-done"
    gate.set(f"GET commits/{main.tip}/check-runs", {**checks(main.tip), "until": str(green)},
             checks(main.tip, mac_check(40, main.tip, 700, "success")))
    reset(gate, f"GET commits/{main.tip}/check-runs")
    gate.set(f"GET commits/{tip}/check-runs", {**PENDING, "until": str(go)},
             checks(tip, extra=("merge resolution",)))
    run = gate.start("run", str(REVERT), "--head", tip, "--macos-revert", "--lane", "macos-repair")
    run.wait_for(f"{REQUIRED[0]}=pending")
    green.touch()  # a newer main commit goes green on macOS while the revert holds the lock
    go.touch()
    assert run.finish() == 1, run.output
    assert "no longer red" in run.output and gate.merges() == [], run.output
    # the next pass closes the stale revert PR unmerged
    gate.set(f"PATCH pulls/{REVERT}", {"body": {}})
    repair(gate)
    assert intent(gate, main.red)["phase"] == "superseded"
    assert count(gate, f"PATCH pulls/{REVERT}") == 1


def test_controller_starts_one_gate_run_for_its_revert_pr(gate: Harness) -> None:
    main = proposed(gate)
    tip = revert_checks(gate, main)
    gate.set(f"GET commits/{tip}/check-runs", {**PENDING, "until": str(gate.tmp / "never")})
    repair(gate)
    started = intent(gate, main.red)["runs"]
    assert len(started) == 1
    repair(gate)  # started REPAIR_RUN_SECONDS ago at most, and its pr lock: no second run
    assert len(intent(gate, main.red)["runs"]) == 1


def test_red_with_no_green_in_the_walk_keeps_the_revert_pr_open(gate: Harness) -> None:
    main = proposed(gate)
    gate.set(f"PATCH pulls/{REVERT}", {"body": {}})
    # no green in the walk: main stays red from main.red, and nothing older has a macOS result
    for sha in git(gate.repo.origin, "rev-list", "--first-parent", f"{main.red}^").split():
        gate.set(f"GET commits/{sha}/check-runs", checks(sha))
    lock = held_lock(gate, f"pr-{REVERT}.lock")
    try:
        output = repair(gate)
    finally:
        lock.close()
    assert intent(gate, main.red)["phase"] == "proposed", output
    assert count(gate, f"PATCH pulls/{REVERT}") == 0, output
    posted = [c for c in gate.calls() if c["key"] == "POST issues/22/comments"]
    assert not [c for c in posted if any("phase=superseded" in arg for arg in c["argv"])], output
    assert "no boundary" in output, output


def test_newer_green_closes_the_open_pr_of_a_blocked_intent_and_deletes_its_branches(gate: Harness) -> None:
    main = proposed(gate)
    state = intent(gate, main.red)
    state["phase"], state["reason"] = "blocked", "6 gate runs did not merge #40"
    (gate.state / "repair" / f"{main.red}.json").write_text(json.dumps(state))
    gate.set(f"PATCH pulls/{REVERT}", {"body": {}})
    gate.set(f"GET commits/{main.tip}/check-runs", checks(main.tip, mac_check(40, main.tip, 700, "success")))
    output = repair(gate)
    assert intent(gate, main.red)["phase"] == "superseded", output
    assert count(gate, f"PATCH pulls/{REVERT}") == 1
    assert git(gate.repo.origin, "branch", "--list", "repair/*") == "", output


def land_train(gate: Harness, train: int, members: dict[int, dict[str, str]]) -> str:
    """A gate train merged as one main merge: each member merged into train/gate-1 by its own merge commit."""
    repo, start = gate.repo, gate.repo.main
    heads = {pr: repo.pull(pr, files, base=start) for pr, files in members.items()}
    git(repo.work, "checkout", "-q", "--detach", start)
    for pr, head in heads.items():
        git(repo.work, "merge", "-q", "--no-ff", "-m", f"Merge pull request #{pr} ({head[:12]}) into train/gate-1", head)
    side = git(repo.work, "rev-parse", "HEAD")
    git(repo.work, "checkout", "-q", "main")
    git(repo.work, "merge", "-q", "--no-ff", "-m", f"Merge pull request #{train} from o/train/gate-1", side)
    git(repo.work, "push", "-q", "origin", "main")
    repo.main = git(repo.work, "rev-parse", "HEAD")
    return repo.main


class Reach(Main):
    """Main: base (src/zeta/lock.py, src/zeta/other.py, tests/test_x.py importing zeta.lock), #20 (the test file's
    last change), G = #21 (macOS green), then the range: #22 and #23 (red: push macOS red on NODE), unless members
    names a gate train #30 of those members as the whole range."""

    def __init__(self, gate: Harness, pr22: dict[str, str], pr23: dict[str, str],
                 test: str = "from zeta.lock import poll\n\n\ndef test_a():\n    assert poll()\n",
                 train: bool = False, base: dict[str, str] | None = None, owned: bool = True) -> None:
        for folder in ("tests/support", "src/zeta"):
            (gate.repo.work / folder).mkdir(parents=True, exist_ok=True)
        gate.repo.advance_main({"tests/__init__.py": "", "tests/conftest.py": "import pytest\n",
                                "tests/test_x.py": "" if owned else test,
                                "src/zeta/__init__.py": "", "src/zeta/lock.py": "def poll():\n    return True\n",
                                "src/zeta/other.py": "X = 1\n", "src/zeta/broken.py": "def (:\n", **(base or {})})
        self.base = gate.repo.main
        if owned:
            land(gate, 20, {"tests/test_x.py": test})
        self.good = land(gate, 21, {"pr21.txt": "x"})
        if train:
            self.red = self.tip = land_train(gate, 30, {22: pr22, 23: pr23})
        else:
            middle = land(gate, 22, pr22)
            gate.set(f"GET commits/{middle}/check-runs", checks(middle))
            self.red = self.tip = land(gate, 23, pr23)
        self.stub(gate)


def confirmed(gate: Harness, main: Main) -> str:
    """Run the controller through one confirmed red (its gate run held off by the revert PR's lock)."""
    lock = held_lock(gate, f"pr-{REVERT}.lock")
    try:
        repair(gate)
        main.confirm_done(gate, "failure")
        return repair(gate)
    finally:
        lock.close()


def reverted(gate: Harness, main: Main) -> list[str]:
    tip = git(gate.repo.origin, "rev-parse", main.branch)
    assert git(gate.repo.origin, "rev-parse", f"{tip}^") == main.tip
    return git(gate.repo.origin, "diff", "--name-only", main.tip, tip).split()


def test_red_no_member_reaches_reverts_nothing_and_tells_the_test_owner(gate: Harness) -> None:
    # main macOS red on efe1e69ea: a timing test of earlier locking PRs, in a range whose PRs touch none of it
    main = Reach(gate, {"src/zeta/other.py": "X = 2\n"}, {"pr23.txt": "x"})
    output = confirmed(gate, main)
    state = intent(gate, main.red)
    assert state["phase"] == "unattributed", output
    assert count(gate, "POST pulls") == 0 and "revert" not in git(gate.repo.origin, "branch", "--list", "repair/*")
    assert [m["matched"] for m in state["attribution"]["members"]] == [[], []]
    assert [(t["pr"], t["test"]) for t in state["attribution"]["tell"]] == [(20, "tests/test_x.py")]
    posted = [c for c in gate.calls() if c["key"].startswith("POST issues/")]
    assert [c["key"] for c in posted] == ["POST issues/20/comments"], posted
    body = next(arg for arg in posted[0]["argv"] if arg.startswith("body="))
    assert main.red in body and str(PUSH_RUN) in body and NODE in body and "#22, #23" in body, body
    repair(gate)  # marker-checked: one comment
    assert count(gate, "POST issues/20/comments") == 1


def test_train_red_reverts_only_the_member_the_test_reaches(gate: Harness) -> None:
    main = Reach(gate, {"src/zeta/lock.py": "def poll():\n    return False\n"}, {"src/zeta/other.py": "X = 2\n"},
                 train=True)
    output = confirmed(gate, main)
    state = intent(gate, main.red)
    assert state["phase"] == "proposed", output
    assert reverted(gate, main) == ["src/zeta/lock.py"]
    assert [(m["pr"], m["matched"]) for m in state["attribution"]["members"]] == [
        (22, ["src/zeta/lock.py"]), (23, [])]
    assert count(gate, "POST issues/22/comments") == 1
    assert count(gate, "POST issues/23/comments") == count(gate, "POST issues/30/comments") == 0


def test_red_member_changing_conftest_reaches_every_test(gate: Harness) -> None:
    main = Reach(gate, {"tests/conftest.py": "import pytest\nimport os\n"}, {"src/zeta/other.py": "X = 2\n"})
    output = confirmed(gate, main)
    assert intent(gate, main.red)["phase"] == "proposed", output
    assert reverted(gate, main) == ["tests/conftest.py"]


PLUGINS = {  # what pytest loads for every test beyond the test file's own imports
    "conftest.py": 'pytest_plugins = ("tests.support.guard",)\n',
    "tests/conftest.py": "import pytest\n\n\n@pytest.fixture(autouse=True)\ndef held():\n"
                         "    from zeta import held\n\n    return held\n",
    "tests/support/__init__.py": "", "tests/support/guard.py": "from zeta.guarded import G\n",
    "src/zeta/guarded.py": "G = 1\n", "src/zeta/held.py": "H = 1\n",
}


@pytest.mark.parametrize("changed", ["tests/support/guard.py", "src/zeta/guarded.py", "src/zeta/held.py"])
def test_red_member_changing_a_pytest_plugin_or_fixture_import_reaches_every_test(gate: Harness, changed: str) -> None:
    # a pytest_plugins module, its own import, and a module an autouse conftest fixture imports load for every test
    main = Reach(gate, {changed: "X = 2\n"}, {"src/zeta/other.py": "X = 2\n"}, base=PLUGINS)
    output = confirmed(gate, main)
    state = intent(gate, main.red)
    assert state["phase"] == "proposed", output
    assert [(m["pr"], m["matched"]) for m in state["attribution"]["members"]] == [(22, [changed]), (23, [])]
    assert reverted(gate, main) == [changed]


def test_red_member_changing_a_module_of_a_namespace_package_reaches_the_test_importing_it(gate: Harness) -> None:
    # src/zeta/remote has no __init__.py: zeta.remote.transport still loads, and so does its relative import
    base = {"src/zeta/remote/transport.py": "from .wire import W\n", "src/zeta/remote/wire.py": "W = 1\n"}
    (gate.repo.work / "src/zeta/remote").mkdir(parents=True)
    main = Reach(gate, {"src/zeta/remote/wire.py": "W = 2\n"}, {"src/zeta/other.py": "X = 2\n"}, base=base,
                 test="from zeta.remote.transport import W\n\n\ndef test_a():\n    assert W == 1\n")
    output = confirmed(gate, main)
    state = intent(gate, main.red)
    assert state["phase"] == "proposed", output
    assert [(m["pr"], m["matched"]) for m in state["attribution"]["members"]] == [
        (22, ["src/zeta/remote/wire.py"]), (23, [])]
    assert reverted(gate, main) == ["src/zeta/remote/wire.py"]


def test_unattributed_red_with_no_test_owner_tells_every_pr_of_the_range(gate: Harness) -> None:
    # the failing test file's last change is no PR merge: someone must still be told to fix forward
    main = Reach(gate, {"src/zeta/other.py": "X = 2\n"}, {"pr23.txt": "x"}, owned=False)
    output = confirmed(gate, main)
    state = intent(gate, main.red)
    assert state["phase"] == "unattributed", output
    assert count(gate, "POST issues/22/comments") == count(gate, "POST issues/23/comments") == 1, gate.calls()
    assert count(gate, "POST pulls") == 0
    assert "every PR of the range is told" in state["reason"], state
    assert state["attribution"]["orphans"] == ["tests/test_x.py"]


def test_red_with_unknown_reach_reverts_the_whole_range(gate: Harness) -> None:
    main = Reach(gate, {"src/zeta/other.py": "X = 2\n"}, {"pr23.txt": "x"},
                 test="from zeta import broken\n\n\ndef test_a():\n    assert broken\n")
    output = confirmed(gate, main)
    state = intent(gate, main.red)
    assert state["phase"] == "proposed", output
    assert reverted(gate, main) == ["pr23.txt", "src/zeta/other.py"]
    body = next(arg for c in gate.calls() if c["key"] == "POST pulls" for arg in c["argv"] if arg.startswith("body="))
    assert "reach unknown (cannot parse src/zeta/broken.py" in body, body
    assert any(arg.endswith("(#22, #23)") for c in gate.calls() if c["key"] == "POST pulls" for arg in c["argv"])
