from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import pytest

from evals.computer_macos.fixture import (
    BROWSER,
    TASKS,
    TERMINAL_CHECKS,
    TEXTEDIT,
    grade_files,
    seed,
    serve,
)
from evals.computer_macos.results import SCHEMA, atomic_json, compare
from evals.computer_macos.run import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    desktop_lock,
    eval_home,
    parser,
    run_trial,
)
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.protocol.types import TextContent, ToolCall
from zeta.tools.computer.fake import FakeBackend as FakeComputer


def http(url, payload=None):
    with build_opener(ProxyHandler({})).open(url, data=payload, timeout=3) as response:
        return response.read()


def test_http_grader_requires_correct_page_sequence_and_exactly_one_submission():
    with serve(TASKS["browser-navigate"]) as web:
        http(web.url + "2", b"target=three")
        assert web.grade() == "did not visit all fixture pages"
        for suffix in ("", "1", "2"):
            http(web.url + suffix)
        assert web.grade() is None
        http(web.url + "2", b"target=three")
        assert "2 submissions" in web.grade()


@pytest.mark.parametrize(("posts", "reason"), [
    ([b"filter=Pending", b"refresh=complete", b"approve=C-417"], None),
    ([b"filter=Pending", b"approve=C-417", b"refresh=complete"], "POST 2 has incorrect fields: approve, refresh"),
    ([b"filter=Pending", b"refresh=complete", b"approve=C-418"], "POST 3 has incorrect fields: approve"),
    ([b"filter=Pending", b"refresh=complete", b"approve=C-417&approve=C-417"], "POST 3 has incorrect fields: approve"),
    ([b"filter=Pending", b"refresh=complete", b"approve=C-417", b"approve=C-417"], "expected 3 POSTs; found 4"),
])
def test_ordered_post_grader_requires_refresh_and_exact_fields(posts, reason):
    with serve(TASKS["browser-reorder-after-filter"]) as web:
        http(web.url)
        for payload in posts:
            http(web.url, payload)
        assert web.grade() == reason


def test_terminal_grader_checks_visits_and_counts_repeats_not_initial_visit():
    task_id = "browser-pagination-trap"
    task = replace(TASKS[task_id], post_sequence=())
    with serve(task, terminal=TERMINAL_CHECKS[task_id]) as web:
        for suffix in ("", "3"):
            http(web.url + suffix)
        assert web.grade() == "did not visit pages 1, 2 and 4"
        for _ in range(4):
            http(web.url + "1")
        assert web.grade() is None
        http(web.url + "1")
        assert web.grade() == "repeated page 2 more than three times"


@pytest.mark.parametrize(("title_revision", "publish", "passes"), [
    ("2", b"publish=2&state=saved", True),
    ("2", b"publish=1&state=saved", False),
    ("2", b"publish=2&state=invalid", False),
    ("1", b"publish=2&state=saved", False),
])
def test_publish_requires_completed_autosaves_and_latest_revision(title_revision, publish, passes):
    task_id = "browser-debounced-save"
    with serve(TASKS[task_id], terminal=TERMINAL_CHECKS[task_id]) as web:
        http(web.url)
        http(web.url, b"autosave=days&value=45&revision=1")
        http(web.url, b"autosave=title&value=North+Harbor+Retention&revision=" + title_revision.encode())
        http(web.url, publish)
        assert (web.grade() is None) is passes


@pytest.mark.parametrize(("posts", "passes"), [
    ([b"loaded=stock", b"loaded=orders", b"loaded=returns", b"orders=17&returns=3&stock=46&net=32"], True),
    ([b"loaded=stock", b"loaded=orders", b"orders=17&returns=3&stock=46&net=32", b"loaded=returns"], False),
    ([b"loaded=stock", b"loaded=orders", b"orders=17&returns=3&stock=46&net=32"], False),
])
def test_tab_grader_requires_loaded_sources_before_a_single_final_submit(posts, passes):
    task_id = "browser-reconcile-tabs"
    with serve(TASKS[task_id], terminal=TERMINAL_CHECKS[task_id]) as web:
        http(web.url)
        for payload in posts:
            http(web.url, payload)
        assert (web.grade() is None) is passes


@pytest.mark.parametrize(("queries", "passes"), [
    ([b"Marin+Ochoa", b"Ochoa"], True),
    ([b"Marin+Ochoa", b"Marin+Ochoa", b"marin+ochoa", b"Ochoa"], False),
    ([b"Marin+Ochoa"], False),
])
def test_search_grader_counts_normalized_queries_and_requires_a_match(queries, passes):
    task_id = "browser-search-trap"
    with serve(TASKS[task_id], terminal=TERMINAL_CHECKS[task_id]) as web:
        http(web.url)
        for value in queries:
            http(web.url, b"query=" + value)
        http(web.url, b"confirm=P-611")
        assert (web.grade() is None) is passes


def test_file_grader_checks_names_contents_extras_and_symlinks(tmp_path):
    task = TASKS["finder-move-two"]
    folder = tmp_path / "files"
    seed(folder, task)
    assert "missing" in grade_files(folder, task)
    (folder / "Reports").mkdir()
    for name in ("north.txt", "south.txt"):
        (folder / name).rename(folder / "Reports" / name)
    assert grade_files(folder, task) is None
    (folder / "index.txt").write_text("changed")
    assert grade_files(folder, task) == "incorrect file contents: index.txt"
    (folder / "index.txt").unlink()
    (tmp_path / "other").write_text("index\n")
    (folder / "index.txt").symlink_to(tmp_path / "other")
    assert grade_files(folder, task) == "incorrect file type: index.txt"


def test_lock_fails_fast_and_reuses_same_inode(tmp_path):
    path = tmp_path / "desktop.lock"
    with desktop_lock(path):
        inode = path.stat().st_ino
        with pytest.raises(RuntimeError, match="already held"), desktop_lock(path):
            pytest.fail("the desktop lock allowed a second owner")
    with desktop_lock(path):
        assert path.stat().st_ino == inode


def test_readme_commands_parse_and_comparison_handles_partial_results(tmp_path):
    commands = (Path(__file__).parents[1] / "evals/computer_macos/README.md").read_text().splitlines()
    for command in commands:
        prefix = "uv run python -m evals.computer_macos.run "
        if command.startswith(prefix):
            import shlex

            parser().parse_args(shlex.split(command.removeprefix(prefix)))
    base, head = tmp_path / "base.json", tmp_path / "head.json"
    trial = {"task": "browser-click", "trial": 1, "success": False, "wall_seconds": 3, "screenshots": 2,
                 "actions": {"left_click": 1}, "input_tokens": None, "output_tokens": None}
    atomic_json(base, {"schema": SCHEMA, "trials": [trial]})
    atomic_json(head, {"schema": SCHEMA, "trials": [dict(trial, success=True, input_tokens=55, output_tokens=5),
                                                  dict(trial, task="browser-pagination-trap")]})
    table = compare(base, head)
    assert "| browser-click | 0/1 (0%) → 1/1 (100%) | 3.0 → 3.0 | 1 → 1 | 2 → 2 | — → 60 |" in table
    assert "| **v2** | — → 0/1 (0%) |" in table
    assert "| **legacy** | 0/1 (0%) → 1/1 (100%) |" in table
    assert "| v2 arc D | — → 0/1 (0%) |" in table
    assert "95% Wilson interval: — → 0%–79%" in table
    original = head.read_text()
    with pytest.raises(ValueError, match="Out of range"):
        atomic_json(head, {"bad": float("nan")})
    assert head.read_text() == original
    atomic_json(head, {"schema": SCHEMA, "trials": [trial, trial]})
    with pytest.raises(ValueError, match="duplicate trial"):
        compare(base, head)
    head.write_text("truncated")
    with pytest.raises(json.JSONDecodeError):
        compare(base, head)


class ScriptedProvider(FakeBackend):
    provider = DEFAULT_PROVIDER
    model = DEFAULT_MODEL


class Desktop(FakeComputer):
    folder = None
    url = ""
    closed = False
    stopped = False
    forced = False

    async def preflight(self):
        pass

    async def open_window(self, task, folder, url):
        self.folder, self.url = folder, url
        await asyncio.to_thread(http, url)

    async def close_window(self):
        assert self.folder.exists()
        self.closed = True

    async def verify_windows(self):
        return "unchanged"

    async def foreign_interrupted(self):
        return False

    def stop_input(self):
        self.stopped = True

    def force_stop(self):
        self.forced = True

    async def click(self, x, y, button, count, modifiers=()):
        await super().click(x, y, button, count, modifiers)
        await asyncio.to_thread(http, self.url, b"target=confirm")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_trial_drives_real_loop_and_resets_on_success_or_cancel(tmp_path, cancel):
    provider = ScriptedProvider([
        ScriptedTurn(tool_calls=[ToolCall("shot", "computer", {"action": "screenshot"})],
                     usage={"input_tokens": 100, "output_tokens": 20}),
        ScriptedTurn(tool_calls=[ToolCall("batch", "computer", {"action": "batch", "actions": [
            {"action": "left_click", "coordinate": [60, 60]}, {"action": "wait", "duration": 0},
        ]})]),
        ScriptedTurn(content=[TextContent("done")], delay=4 if cancel else 0),
    ])
    backend = Desktop(frontmost_bundle_id=BROWSER)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home:
        operation = run_trial("browser-click", 1, provider, backend, workspace, home, rows)
        if cancel:
            loop = asyncio.get_running_loop()
            current = asyncio.current_task()
            assert current is not None
            interrupt = loop.call_later(0.4, current.cancel)
            try:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(operation, 10)
            finally:
                interrupt.cancel()
            assert rows[0]["failure_reason"] == "cancelled"
        else:
            row = await asyncio.wait_for(operation, 10)
            assert row["success"], row["failure_reason"]
            assert row["steps"] == 3
            assert row["screenshots"] == 2
            assert row["computer_calls"] == 2
            assert row["actions"] == {"screenshot": 1, "left_click": 1, "wait": 1}
            assert row["input_tokens"] >= 100
            assert row["output_tokens"] == 20
            assert row["estimated_cost_usd"] > 0
            assert [schema["name"] for schema in provider.calls[0][1]] == ["computer"]
    assert rows[0]["fixture_requests"] == [
        {"method": "GET", "path": "/", "fields": {}},
        {"method": "POST", "path": "/", "fields": {"target": ["confirm"]}},
    ]
    assert backend.closed
    assert not backend.folder.exists()
    assert backend.stopped is cancel
    with pytest.raises(OSError):
        http(backend.url)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["pass", "wrong-file", "wrong-browser", "cancel"])
async def test_multiapp_grades_both_phases_with_single_window_and_retained_history(tmp_path, outcome):
    phases = []
    typing_started = asyncio.Event()
    release_type = asyncio.Event()

    class HandoffDesktop(Desktop):
        async def open_window(self, task, folder, url):
            self.folder = folder
            phases.append(("open", task.app))
            if url and outcome != "wrong-browser":
                await asyncio.to_thread(http, url)
            elif not url:
                self.document = folder / task.document

        async def close_window(self):
            await super().close_window()
            phases.append(("close",))

        async def verify_windows(self):
            phases.append(("verify",))
            return "unchanged"

        async def type_text(self, text):
            typing_started.set()
            if outcome == "cancel":
                await asyncio.wait_for(release_type.wait(), 10)
            self.document.write_text(text + ("\n" if outcome == "wrong-file" else ""), encoding="utf-8")

    provider = ScriptedProvider([
        ScriptedTurn(content=[TextContent("The code from the matrix is OPS-L2-W.")]),
        ScriptedTurn(tool_calls=[ToolCall("type", "computer", {"action": "type", "text": "RQ-52: OPS-L2-W"})]),
        ScriptedTurn(content=[TextContent("done")]),
    ])
    backend = HandoffDesktop(frontmost_bundle_id=TEXTEDIT)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home:
        operation = asyncio.create_task(run_trial("multiapp-browser-code-note", 1, provider, backend, workspace, home, rows))
        try:
            if outcome == "cancel":
                await asyncio.wait_for(typing_started.wait(), 10)
                operation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(operation, 10)
            else:
                await asyncio.wait_for(operation, 10)
        finally:
            release_type.set()
            if not operation.done():
                operation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(operation, 10)

    assert phases == [("open", BROWSER), ("close",), ("verify",), ("open", TEXTEDIT), ("close",), ("verify",)]
    assert b"The code from the matrix is OPS-L2-W." in provider.request_bytes[1]
    assert b"In the open approval.txt" in provider.request_bytes[1]
    assert rows[0]["window_check"] == "unchanged"
    assert rows[0]["agent_turns"] == 2
    assert not backend.folder.exists()
    assert rows[0]["success"] is (outcome == "pass")
    assert rows[0]["failure_reason"] == {
        "pass": None,
        "wrong-file": "incorrect file contents: approval.txt",
        "wrong-browser": "did not visit the fixture root",
        "cancel": "cancelled",
    }[outcome]


@pytest.mark.asyncio
@pytest.mark.parametrize(("locked", "secure_input", "frontmost", "missing", "reason"), [
    (False, False, BROWSER, None, None),
    (True, False, BROWSER, None, "screen is locked"),
    (False, True, BROWSER, None, "secure input is active"),
    (False, False, "com.apple.UserNotificationCenter", None, "system dialog is frontmost"),
    (False, True, "com.apple.SecurityAgent", None, "system dialog is frontmost"),
    (False, False, "com.apple.CoreServicesUIAgent", None, "system dialog is frontmost"),
    (False, False, BROWSER, "screen_recording", "Grant Screen & System Audio Recording"),
    (False, False, BROWSER, "accessibility", "invalid permission flags"),
    (False, False, BROWSER, "kill_switch", "kill_switch"),
])
async def test_preflight_only_checks_hello_and_state(monkeypatch, locked, secure_input, frontmost, missing, reason):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from evals.computer_macos.reset import UnsafeDesktop
    from zeta.tools.computer.helper_client import HelperClient

    ops = []

    def call(_client, op, **_args):
        ops.append(op)
        if op == "hello":
            hello = {"accessibility": True, "screen_recording": True, "kill_switch": True}
            if missing == "screen_recording":
                hello[missing] = False
            elif missing is not None:
                del hello[missing]
            return hello
        assert op == "state", f"unexpected preflight operation: {op}"
        return {"locked": locked, "secure_input": secure_input, "frontmost_bundle_id": frontmost}

    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", call)
    desktop = GuardedDesktop(["unused-helper"])
    if reason is None:
        await desktop.preflight()
    else:
        with pytest.raises(UnsafeDesktop, match=reason):
            await desktop.preflight()
    assert ops == (["hello"] if missing else ["hello", "state"])


@pytest.mark.asyncio
@pytest.mark.parametrize("stalls", ["helper", "runtime"])
async def test_trial_abort_has_one_cleanup_budget(monkeypatch, tmp_path, stalls):
    from evals.computer_macos import run
    from zeta.runtime.loop import AgentLoop

    blocked = asyncio.Event()
    backend = Desktop(frontmost_bundle_id=BROWSER)
    if stalls == "runtime":
        real_close = AgentLoop.close
        reaped = asyncio.Event()

        async def close(loop):
            blocked.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 10)
            finally:
                await real_close(loop)
                reaped.set()
        monkeypatch.setattr(AgentLoop, "close", close)
    else:
        async def close_window():
            blocked.set()
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        monkeypatch.setattr(backend, "close_window", close_window)
    # 2 s gives storage reset the same 1 s floor as production (8 s budget); the 10 s stall still exceeds it.
    monkeypatch.setattr(run, "CLEANUP_SECONDS", 2)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    provider = ScriptedProvider([ScriptedTurn(content=[TextContent("done")])])
    with eval_home(tmp_path) as home:
        task = asyncio.create_task(run_trial("browser-click", 1, provider, backend, workspace, home, rows))
        try:
            await asyncio.wait_for(blocked.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
    if stalls == "runtime":
        await asyncio.wait_for(reaped.wait(), 10)
    assert backend.forced
    assert rows[0]["success"] is False
    assert rows[0]["failure_reason"] == "cancelled"
    assert "exceeded cleanup budget" in rows[0]["cleanup_error"]
    assert not backend.folder.exists()


@pytest.mark.asyncio
async def test_host_finder_skips_without_starting_helper(monkeypatch, tmp_path):
    from evals.computer_macos.reset import Desktop, SkipTask
    from zeta.tools.computer.helper_client import HelperClient

    def unexpected_start(_client):
        pytest.fail("a host Finder trial must not start window setup")

    monkeypatch.setattr(HelperClient, "start", unexpected_start)
    desktop = Desktop(["unused-helper"])
    with pytest.raises(SkipTask, match="^finder runs only in a VM target$"):
        await desktop.open_window(TASKS["finder-folder"], tmp_path, "")


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_existing_windows_flag_and_post_launch_snapshot(monkeypatch, tmp_path, strict):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from evals.computer_macos.reset import SkipTask, UnsafeDesktop
    from zeta.tools.computer.helper_client import HelperClient

    commands = []

    def request(_client, op, **args):
        commands.append(op)
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        if op == "confine_prepare":
            return {"has_windows": args.get("require_no_windows", False)}
        if op == "confine_launch":
            return {"launch": "isolated-textedit"}
        if op == "confine_claim":
            return {"claimed": True}
        assert op == "confine_verify"
        return {"window_check": "changed"}

    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    desktop = GuardedDesktop(["unused-helper"], require_no_windows=strict)
    with pytest.raises(SkipTask if strict else UnsafeDesktop, match="close your" if strict else "windows changed"):
        await desktop.open_window(TASKS["textedit-fill"], tmp_path, "")
    assert commands == [
        "hello", "confine_prepare",
        *([] if strict else ["confine_launch", "confine_claim", "confine_verify"]),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_claim", [None, "claim", "registration"])
async def test_browser_claim_and_cleanup_use_only_the_child(monkeypatch, tmp_path, refuse_claim):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from evals.computer_macos.reset import TaskSafetyStop
    from zeta.tools.computer.helper_client import HelperClient, HelperError

    events = []
    url = "http://127.0.0.1:12345/fixture/"

    class Child:
        pid = 31415
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            events.append("terminate child")
            self.returncode = -15

        kill = terminate

        def wait(self, *, timeout):
            assert timeout == 1
            assert self.returncode is not None

    child = Child()

    def launch(argv, **_kwargs):
        assert argv[0] == str(tmp_path / "browser")
        assert argv[1] == f"--user-data-dir={tmp_path / 'chrome-profile'}"
        assert {"--no-first-run", "--no-default-browser-check"}.issubset(argv)
        assert [arg for arg in argv[1:] if not arg.startswith("--")] == [url]
        events.append("launch child")
        return child

    def request(_client, op, **args):
        events.append(op)
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        if op == "state":
            return {"locked": False, "secure_input": False, "frontmost_bundle_id": BROWSER}
        if op == "confine_prepare":
            assert args["bundle"] == BROWSER and args["fixture_target"] == url
            return {"has_windows": False}
        if op == "confine_launch":
            return {"launch": "isolated-browser"}
        if op == "confine_claim":
            assert args == {"pid": child.pid}
            if refuse_claim:
                raise HelperError("not_permitted", "fixture window not owned")
            return {"claimed": True}
        if op == "confine_close":
            assert args == {"pid": child.pid}
            assert child.poll() is None
            if refuse_claim == "registration":
                return {"closed": False, "browser_registration_refused": True}
            child.terminate()
            return {"closed": True}
        assert op == "confine_verify"
        return {"window_check": "unchanged"}

    monkeypatch.setenv("ZETA_EVAL_BROWSER", str(tmp_path / "browser"))
    monkeypatch.setattr("evals.computer_macos.reset.subprocess.Popen", launch)
    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    desktop = GuardedDesktop(["unused-helper"])
    task = TASKS["browser-click"]
    try:
        if refuse_claim:
            with pytest.raises(TaskSafetyStop, match="fixture window not owned"):
                await desktop.open_window(task, tmp_path / "fixture", url)
        else:
            assert await desktop.open_window(task, tmp_path / "fixture", url) == "isolated-browser"
    finally:
        await desktop.close_window()
    assert events == [
        "hello", "confine_prepare", "confine_launch", "state", "launch child", "confine_claim",
        *([] if refuse_claim else ["confine_verify"]), "confine_close", "terminate child",
    ]
    assert await desktop.verify_windows() == "unchanged"
    assert desktop.browser_terminated_pid == (child.pid if refuse_claim == "registration" else None)


@pytest.mark.asyncio
async def test_abort_past_cleanup_budget_kills_owned_browser(monkeypatch, tmp_path):
    # Smoke retention-k1-dbb3130e3: launch saw changed windows, the close loop outran the budget,
    # and the harness's own Chrome for Testing child kept running.
    from evals.computer_macos import run
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from evals.computer_macos.reset import UnsafeDesktop
    from zeta.tools.computer.helper_client import HelperClient

    class Child:
        pid = 31415
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self, *, timeout):
            assert self.returncode is not None

    child = Child()

    def request(_client, op, **args):
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        if op == "state":
            return {"locked": False, "secure_input": False, "frontmost_bundle_id": BROWSER}
        if op == "confine_prepare":
            return {"has_windows": False}
        if op == "confine_launch":
            return {"launch": "isolated-browser"}
        if op == "confine_claim":
            return {"claimed": True}
        if op == "confine_verify":
            return {"window_check": "changed", "window_changes": [{"pid": 1}]}
        assert op == "confine_close"
        return {"closed": False}  # the helper never settles the browser

    monkeypatch.setenv("ZETA_EVAL_BROWSER", str(tmp_path / "browser"))
    monkeypatch.setattr("evals.computer_macos.reset.subprocess.Popen", lambda *_a, **_k: child)
    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    monkeypatch.setattr(HelperClient, "kill", lambda _client: None)
    monkeypatch.setattr(run, "CLEANUP_SECONDS", 0.3)
    backend = GuardedDesktop(["unused-helper"])
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home, pytest.raises(UnsafeDesktop, match="window reset exceeded cleanup budget"):
        await asyncio.wait_for(run_trial("browser-click", 1, ScriptedProvider([]), backend, workspace, home, rows), 10)
    assert rows[0]["failure_reason"] == "pre-existing windows changed during fixture launch"
    assert child.returncode == -9, "the harness's own browser child outlived the aborted trial"
    assert backend.browser is None


@pytest.mark.asyncio
async def test_capture_safety_stop_resets_and_next_trial_preflights(tmp_path):
    from evals.computer_macos.reset import TaskSafetyStop

    class CaptureOnce(Desktop):
        unsafe = None
        preflights = 0

        async def preflight(self):
            assert self.unsafe is None
            self.preflights += 1

        async def screenshot(self, display=None):
            if self.preflights == 1:
                self.unsafe = TaskSafetyStop("capture window identity lost")
                raise self.unsafe
            return await super().screenshot(display)

    backend = CaptureOnce(frontmost_bundle_id=BROWSER)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home:
        for trial in (1, 2):
            provider = ScriptedProvider([
                ScriptedTurn(tool_calls=[ToolCall("shot", "computer", {"action": "screenshot"})]),
                ScriptedTurn(tool_calls=[ToolCall("click", "computer", {"action": "left_click", "coordinate": [60, 60]})]),
                ScriptedTurn(content=[TextContent("done")]),
            ])
            await asyncio.wait_for(run_trial("browser-click", trial, provider, backend, workspace, home, rows), 10)
            assert not backend.folder.exists()
    assert rows[0]["failure_reason"] == "capture window identity lost"
    assert rows[0]["window_check"] == "unchanged"
    assert rows[1]["success"]
    assert backend.preflights == 2


@pytest.mark.asyncio
async def test_cancel_during_chrome_spawn_reaps_late_child(monkeypatch, tmp_path):
    from evals.computer_macos.reset import Desktop as GuardedDesktop

    entered, release, reaped = threading.Event(), threading.Event(), threading.Event()
    launch_threads = []
    killed = []
    coordinator = threading.get_ident()

    class Child:
        pid = 31415

        def kill(self):
            killed.append(self.pid)

        def wait(self, *, timeout):
            assert timeout == 1
            reaped.set()

    def popen(*_args, **_kwargs):
        launch_threads.append(threading.get_ident())
        entered.set()
        assert release.wait(timeout=10)
        return Child()

    monkeypatch.setenv("ZETA_EVAL_BROWSER", str(tmp_path / "browser"))
    monkeypatch.setattr("evals.computer_macos.reset.subprocess.Popen", popen)
    desktop = GuardedDesktop(["unused-helper"])
    launch = asyncio.create_task(desktop._launch_browser(tmp_path / "fixture", "http://127.0.0.1:12345/"))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        assert launch_threads != [coordinator]
        launch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(launch, 10.0)
        assert not killed
    finally:
        release.set()
        if not launch.done():
            launch.cancel()
            await asyncio.wait({launch}, timeout=10.0)
    assert await asyncio.to_thread(reaped.wait, 10)
    assert killed == [Child.pid]
    assert desktop.browser is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "fatal"), [("action_refused", False), ("not_permitted", True)])
async def test_helper_refusal_reaches_agent_tool_result(monkeypatch, tmp_path, code, fatal):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from zeta.config.settings import ComputerUseConfig
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry
    from zeta.tools.computer.helper_client import HelperClient, HelperError

    def request(_client, op, **args):
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        if op == "state":
            return {"locked": False, "secure_input": False, "frontmost_bundle_id": BROWSER}
        if op == "fingerprint":
            return {"token": 1}
        assert op == "key"
        raise HelperError(code, "test refusal")

    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    desktop = GuardedDesktop(["unused-helper"])
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(),
                            computer=ComputerUseConfig(enabled=True, default_app_access="allow"))
    registry.computer_backend = desktop
    try:
        result = await registry.execute(ToolCall("key", "computer", {"action": "key", "text": "cmd+o"}))
        assert result["isError"] is True
        assert "test refusal" in result["content"][0]["text"]
        assert (desktop.unsafe is not None) is fatal
    finally:
        await registry.close()


FOREIGN_PID = 27182


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["foreign", "foreign-moved", "other-bundle", "own-browser", "foreign-removed", "mixed"])
async def test_only_foreign_browser_windows_invalidate_instead_of_abort(monkeypatch, tmp_path, change):
    # 2026-12-01: another session's Chrome for Testing window aborted a whole sol leg.
    import os
    import signal

    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from evals.computer_macos.reset import UnsafeDesktop
    from zeta.tools.computer.helper_client import HelperClient

    class Child:
        pid = 31415
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            signalled.append(self.pid)
            self.returncode = -9

        def wait(self, *, timeout):
            assert self.returncode is not None

    signalled = []
    foreign = {"bundle_id": BROWSER, "pid": FOREIGN_PID, "change": "added"}
    # other-bundle: a change labeled with another prepared bundle (a TextEdit stage) is never foreign.
    windows = [row | {"window_number": 7 + i, "layer": 0} for i, row in enumerate({
        "foreign": [foreign],
        "foreign-moved": [foreign | {"change": "bounds-changed"}],
        "other-bundle": [foreign | {"bundle_id": TEXTEDIT}],
        "own-browser": [foreign | {"pid": Child.pid}],
        "foreign-removed": [foreign | {"change": "removed"}],
        "mixed": [foreign, foreign | {"pid": Child.pid}],
    }[change])]

    def request(_client, op, **args):
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        if op == "state":
            return {"locked": False, "secure_input": False, "frontmost_bundle_id": BROWSER}
        if op == "confine_prepare":
            return {"has_windows": False}
        if op == "confine_launch":
            return {"launch": "isolated-browser"}
        if op == "confine_claim":
            return {"claimed": True}
        if op == "confine_close":
            child.kill()
            return {"closed": True}
        assert op == "confine_verify"
        return {"window_check": "changed", "window_changes": windows}

    child = Child()
    monkeypatch.setenv("ZETA_EVAL_BROWSER", str(tmp_path / "browser"))
    monkeypatch.setattr("evals.computer_macos.reset.subprocess.Popen", lambda *_a, **_k: child)
    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    monkeypatch.setattr(HelperClient, "kill", lambda _client: signalled.append("helper"))
    monkeypatch.setattr(HelperClient, "signal", lambda _client, signum: signalled.append(signum))
    monkeypatch.setattr(os, "kill", lambda pid, signum: signalled.append(pid))
    monkeypatch.setattr(os, "killpg", lambda pid, signum: signalled.append(pid))
    backend = GuardedDesktop(["unused-helper"])
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home:
        trial = run_trial("browser-click", 1, ScriptedProvider([]), backend, workspace, home, rows)
        if change.startswith("foreign") and change != "foreign-removed":
            row = await asyncio.wait_for(trial, 10)
            assert row["invalid_reason"] == "foreign window"
            assert row["success"] is False
            assert row["window_changes"] == windows
        else:
            with pytest.raises(UnsafeDesktop) as stopped:
                await asyncio.wait_for(trial, 10)
            assert type(stopped.value) is UnsafeDesktop, "a non-foreign change must stop the suite"
            assert "invalid_reason" not in rows[0]
    assert FOREIGN_PID not in signalled
    assert signal.SIGUSR1 not in signalled, "input stop is only for a running agent"
    assert child.returncode == -9, "the harness still reaps its own browser"


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "statuses", "status"), [
    ("foreign-once", ["invalid", "pass", "pass"], "complete"),
    ("foreign-twice", ["invalid", "invalid", "pass"], "complete"),
    ("busy", ["invalid"], "desktop busy"),
])
async def test_suite_waits_and_retries_foreign_window_trials(monkeypatch, tmp_path, scenario, statuses, status):
    from types import SimpleNamespace

    from evals.computer_macos import reset, run
    from zeta.providers import factory

    invalid = {"foreign-once": [True], "foreign-twice": [True, True], "busy": [True]}[scenario]
    probes = []

    class SuiteDesktop(Desktop):
        async def hello(self):
            return {}

        async def preflight(self, hello=None):
            pass

        async def browser_windows_still(self, seconds, poll):
            # Busy: windows keep changing after the first trial. Otherwise the retry gate sees one change.
            probes.append(seconds)
            return not (scenario == "busy" and self.trials) and len(probes) != 2

        async def foreign_interrupted(self):
            self.trials.append(None)
            return bool(invalid) and invalid.pop(0)

        def close(self):
            pass

    backend = SuiteDesktop(frontmost_bundle_id=BROWSER)
    backend.trials = []

    def provider(*_args, **_kwargs):
        return ScriptedProvider([
            ScriptedTurn(tool_calls=[ToolCall("shot", "computer", {"action": "screenshot"})]),
            ScriptedTurn(tool_calls=[ToolCall("click", "computer", {"action": "left_click", "coordinate": [60, 60]})]),
            ScriptedTurn(content=[TextContent("done")]),
        ]), DEFAULT_MODEL

    helper = tmp_path / "helper"
    helper.touch()
    monkeypatch.setenv("ZETA_COMPUTER_HELPER", str(helper))
    monkeypatch.setattr(run, "sys", SimpleNamespace(platform="darwin"))
    # test-contract: seam the suite measures a committed revision; this tree has uncommitted test edits
    monkeypatch.setattr(run, "_revision", lambda: "0" * 40)
    monkeypatch.setattr(reset, "Desktop", lambda *_a, **_k: backend)
    monkeypatch.setattr(factory, "build_backend", provider)
    monkeypatch.setattr(run, "QUIET_SECONDS", 0.05)
    monkeypatch.setattr(run, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(run, "BUSY_SECONDS", 0.3)
    args = parser().parse_args(["run", "--tasks", "browser-click", "--trials", "2"])
    output = tmp_path / "results.json"
    operation = run.suite(args, tmp_path, output)
    if status == "desktop busy":
        with pytest.raises(run.DesktopBusy):
            await asyncio.wait_for(operation, 10)
    else:
        await asyncio.wait_for(operation, 10)
    result = json.loads(output.read_text())
    assert result["status"] == status
    assert [row["trial"] for row in result["trials"]] == [1, 1, 2][:len(statuses)]
    assert ["pass" if row["success"] else row.get("invalid_reason") and "invalid" for row in result["trials"]] == statuses
    assert all(row.get("invalid_reason") in (None, "foreign window") for row in result["trials"])
    assert len(probes) > len(statuses), "the retry gate waited for a quiet period"
    assert probes[:3] == [run.POLL_SECONDS, run.QUIET_SECONDS, run.QUIET_SECONDS], "a retry needs a full quiet period"
    if status == "complete":
        passes = statuses.count("pass")
        assert f"| browser-click | {passes}/{passes} (100%) → {passes}/{passes} (100%) |" in compare(output, output)


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_window", [True, False])
async def test_not_frontmost_refusal_is_foreign_only_with_a_foreign_window(monkeypatch, foreign_window):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from zeta.tools.computer.backend import ComputerError
    from zeta.tools.computer.helper_client import HelperClient, HelperError

    ops = []

    def request(_client, op, **args):
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        ops.append(op)
        if op == "key":
            raise HelperError("action_refused", "claimed window is not frontmost")
        if op == "confine_prepare":
            assert args["bundle"] == BROWSER and args["require_no_windows"] is True
            return {"has_windows": foreign_window}
        assert op == "confine_verify" and args == {"finish": True}
        return {"window_check": "changed"}

    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    desktop = GuardedDesktop(["unused-helper"])
    assert await desktop.foreign_interrupted() is False
    assert ops == [], "no refusal and no window change needs no probe"
    with pytest.raises(ComputerError):
        await desktop._call("key", combo="tab")
    assert await desktop.foreign_interrupted() is foreign_window
    assert ops == ["key", "confine_prepare", "confine_verify"]
    assert await desktop.foreign_interrupted() is False, "a refusal counts for one trial only"


@pytest.mark.asyncio
@pytest.mark.parametrize(("task_id", "gated"), [("browser-click", True), ("multiapp-browser-summary", True), ("textedit-fill", False)])
async def test_first_attempt_gate_runs_only_for_browser_tasks(monkeypatch, tmp_path, task_id, gated):
    import time

    from evals.computer_macos import run
    from zeta.providers import factory

    probes = []

    class Probe:
        cleanup_deadline = None

        async def browser_windows_still(self, seconds, poll):
            probes.append(seconds)
            return True

    async def trial(task_id, trial, provider, backend, workspace, home, rows):
        rows.append(row := {"success": True, "estimated_cost_usd": 0})
        return row

    monkeypatch.setattr(run, "run_trial", trial)
    monkeypatch.setattr(factory, "build_backend", lambda *_a, **_k: (ScriptedProvider([]), DEFAULT_MODEL))
    args = parser().parse_args(["run", "--tasks", task_id])
    budget = run.SuiteBudget(time.monotonic() + 100, run.BUSY_SECONDS)
    await asyncio.wait_for(run.trial_with_retry(
        args, task_id, 1, Probe(), tmp_path, tmp_path, {"trials": []}, tmp_path / "results.json", budget), 10)
    assert probes == ([run.POLL_SECONDS] if gated else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["still", "added"])
async def test_still_browser_window_probe_blocks_only_on_change(monkeypatch, change):
    # A Chrome for Testing window that was already open and stays still must not hold the suite.
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from zeta.tools.computer.helper_client import HelperClient

    ops = []

    def request(_client, op, **args):
        if op == "hello":
            return dict.fromkeys(("screen_recording", "accessibility", "kill_switch"), True)
        ops.append((op, args.get("finish")))
        if op == "confine_prepare":
            assert args["bundle"] == BROWSER
            return {"has_windows": True}
        assert op == "confine_verify"
        return {"window_check": "unchanged" if change == "still" or args.get("finish") else "changed"}

    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    desktop = GuardedDesktop(["unused-helper"])
    assert await asyncio.wait_for(desktop.browser_windows_still(0.03, 0.01), 10) is (change == "still")
    assert ops[0] == ("confine_prepare", None) and ops[-1] == ("confine_verify", True)
    assert {op for op, _ in ops} == {"confine_prepare", "confine_verify"}, "the probe never acts on windows"
    assert desktop.window_changes == [], "a probe does not count as a trial's window change"


@pytest.mark.asyncio
async def test_timed_out_trial_keeps_its_failure_even_with_only_foreign_changes(monkeypatch, tmp_path):
    from evals.computer_macos import run
    from evals.computer_macos.reset import UnsafeDesktop

    class Stalled(Desktop):
        async def open_window(self, task, folder, url):
            self.folder = folder
            await asyncio.wait_for(asyncio.Event().wait(), 10)

        async def foreign_interrupted(self):
            return True

    monkeypatch.setattr(run, "TRIAL_SECONDS", 0.05)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home, pytest.raises(UnsafeDesktop, match="exceeded"):
        await asyncio.wait_for(run_trial(
            "browser-click", 1, ScriptedProvider([]), Stalled(frontmost_bundle_id=BROWSER), workspace, home, rows), 10)
    assert "invalid_reason" not in rows[0], "a trial that stops the suite is not a retried foreign-window trial"


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", [None, "stage", "confine_claim", "act", "pull"])
async def test_vm_textedit_trial_fixture_seam(monkeypatch, tmp_path, stall):
    from evals.computer_macos import run

    events = []
    rows = []
    entered = asyncio.Event()
    guest = Path('/Users/admin/.zeta-cu-runs') / ('a' * 64) / 'fixture'

    async def event(name):
        events.append(name)
        if name == stall:
            entered.set()
            await asyncio.wait_for(asyncio.Event().wait(), 10)

    class Transport:
        retirement_required = False

        async def check_owner(self):
            pass

        async def stage(self, folder, task):
            assert (folder / 'tide.txt').read_bytes() == b''
            await event('stage')
            return guest

        async def pull(self, folder, task):
            await event('pull')
            (folder / 'tide.txt').write_text(task.expected['tide.txt'])
            await event('publish')

        async def cleanup_fixture(self):
            await event('cleanup')

    def seed_host(folder, task):
        events.append('seed-host')
        seed(folder, task)

    async def grade(folder, task, deadline):
        assert task is TASKS['textedit-fill']
        events.append('grade')
        return grade_files(folder, TASKS['textedit-fill'])

    async def act(*args, **kwargs):
        await event('act')

    class RemoteWindow:
        async def preflight(self):
            pass

        async def _call(self, op, **args):
            if op in {'confine_prepare', 'confine_launch'}:
                assert args.get('fixture_target', args.get('target')) == str(guest / 'tide.txt'), 'a guest launch received a host fixture path'
            await event(op)
            return {'has_windows': False, 'launch': 'textedit', 'claimed': True, 'window_check': 'unchanged'}

        async def close_window(self):
            await event('close')

        async def verify_windows(self):
            return 'unchanged'

    monkeypatch.setattr(run, 'seed', seed_host)
    # test-contract: seam observe grading at the VM storage interface
    monkeypatch.setattr(run.vm_io, 'grade_vm_files', grade)
    monkeypatch.setattr(run, 'agent_run', act)
    transport = Transport()
    class RemoteDesktop(RemoteWindow, run.VmDesktop):
        pass

    desktop = RemoteDesktop(transport, ['unused-ssh'])
    workspace = tmp_path / 'trial'
    workspace.mkdir()
    with eval_home(tmp_path) as home:
        trial = asyncio.create_task(run_trial('textedit-fill', 1, None, desktop, workspace, home, rows))
        try:
            if stall:
                gate = asyncio.create_task(asyncio.wait_for(entered.wait(), 10))
                try:
                    await asyncio.wait({trial, gate}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
                    assert entered.is_set(), f'{stall} was never reached: {rows}'
                finally:
                    gate.cancel()
                    await asyncio.wait_for(asyncio.gather(gate, return_exceptions=True), 10)
                trial.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(trial, 10)
            else:
                await asyncio.wait_for(trial, 10)
        finally:
            if not trial.done():
                trial.cancel()
                await asyncio.wait({trial}, timeout=10)
    if stall:
        assert transport.retirement_required and not rows[0]['success']
        assert 'publish' not in events and 'grade' not in events
    else:
        assert [r['success'] for r in rows] == [True], rows
        assert events == ['seed-host', 'stage', 'confine_prepare', 'confine_launch', 'confine_claim',
                          'confine_verify', 'act', 'pull', 'publish', 'grade', 'close', 'cleanup']


@pytest.mark.asyncio
@pytest.mark.parametrize('flags', [[], ['--group', 'v2'], ['--tasks', 'browser-click'],
                                  ['--tasks', 'textedit-fill', '--trials', '2'],
                                  ['--tasks', 'textedit-fill'],
                                  ['--tasks', 'textedit-fill', 'textedit-fill', '--require-no-existing-windows'],
                                  ['--tasks', 'textedit-fill', '--trials', '1', '--require-no-existing-windows']])
async def test_vm_selection_never_uses_host_helper_or_lock(monkeypatch, tmp_path, flags):
    from evals.computer_macos import run

    args = parser().parse_args(['run', *flags])
    args.vm_guest = 'probe'
    reached = []

    def local_lock(*args):
        reached.append('desktop lock')
        raise RuntimeError('desktop lock reached')

    helper = tmp_path / 'helper' / 'zeta-computer-helper'
    helper.parent.mkdir()
    helper.touch()
    monkeypatch.setattr(run.sys, 'platform', 'darwin')
    monkeypatch.setattr(run, 'desktop_lock', local_lock)
    monkeypatch.delenv('ZETA_COMPUTER_HELPER', raising=False)
    with pytest.raises((RuntimeError, ValueError)) as exc:
        await run.suite(args, tmp_path, tmp_path / 'rows.json')
    assert reached == [], 'invalid VM selection fell back to the real desktop lock'
    assert 'VM' in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', [None, 'extra', 'directory', 'missing', 'link', 'fifo', 'oversize', 'truncated', 'delayed'])
async def test_vm_pull_refuses_to_mask_or_publish_incomplete_inventory(monkeypatch, tmp_path, fault):
    import os

    task = TASKS['textedit-fill']
    host = tmp_path / 'host'
    guest = tmp_path / 'guest'
    seed(host, task)
    seed(guest, task)
    answer = task.expected['tide.txt'].encode()
    source = guest / 'tide.txt'
    source.write_bytes(answer)
    if fault == 'extra':
        (guest / 'extra.txt').touch()
    if fault == 'directory':
        (guest / 'extra').mkdir()
    if fault in {'missing', 'link', 'fifo'}:
        source.unlink()
    if fault == 'link':
        source.symlink_to(host / 'tide.txt')
    if fault == 'fifo':
        os.mkfifo(source)
    if fault == 'oversize':
        source.write_bytes(b'x' * 65537)

    refused = False
    from evals.computer_macos import vm_textedit as vm

    if fault is None:
        source.unlink()
        guest.rmdir()
    transport = _fake_vm(monkeypatch, tmp_path, guest)
    if fault is None:
        await transport.stage(host, task)
        (tmp_path / 'runs' / ('a' * 64) / 'fixture' / 'tide.txt').write_bytes(answer)
    if fault == 'truncated':
        # test-contract: seam inject a truncated external byte frame
        monkeypatch.setattr(transport, '_ssh', lambda *_: asyncio.sleep(0, result=b'{"inventory":'))
    if fault == 'delayed':
        # test-contract: seam inject a delayed SSH process
        monkeypatch.setattr(transport, '_ssh_argv', lambda *_: ['/bin/sleep', '10'])
        monkeypatch.setattr(vm, 'OP_SECONDS', 0.2)
    try:
        await transport.pull(host, task)
    except (RuntimeError, TimeoutError):
        refused = True
    assert refused == bool(fault), 'single-file copy masked an invalid guest inventory or failed transfer'
    assert (host / 'tide.txt').read_bytes() == (b'' if fault else answer)
    assert list(host.iterdir()) == [host / 'tide.txt']


def _fake_vm(monkeypatch, root, fixture, fault=None):
    import hashlib
    import os

    from evals.computer_macos import vm_textedit as vm

    transport = object.__new__(vm.VmTextEdit)
    transport.name = 'probe'
    transport.generation = 'a' * 64
    transport.mac = '02:00:00:00:00:01'
    transport.sha = hashlib.sha256(b'helper').hexdigest()
    transport.root = root
    transport.fixture = fixture
    transport.retirement_required = False
    transport.trial_deadline = float("inf")
    transport.staged = True
    owner = root / '.zeta-cu-owner'
    owner.mkdir(mode=0o700)
    record = owner / 'owner'
    record.write_text(f'{transport.generation}\n{transport.mac}\n{transport.sha}\n')
    record.chmod(0o600)
    helper = root / 'zeta-computer-helper'
    helper.write_bytes(b'helper')
    if fault == 'marker':
        record.unlink()
    if fault == 'generation':
        record.write_text(record.read_text().replace('a' * 64, 'b' * 64))
    if fault == 'owner-mac':
        record.write_text(record.read_text().replace(transport.mac, '02:00:00:00:00:09'))
    if fault == 'helper':
        helper.write_bytes(b'a different helper with the same version')

    async def check_owner():
        pass

    def ssh_argv(op):
        command = vm._GUEST.replace('/Users/admin', str(root)).replace(
            'nic()', '"02:00:00:00:00:09"' if fault == 'nic' else f'"{transport.mac}"')
        command = command.replace('".zeta-cu-runs"', '"runs"')
        return ['/usr/bin/perl', '-e', command, op, transport.generation, transport.mac, transport.sha]

    # Recreate the sole fixed path in a private temp directory; no real SSH or home writes.
    canonical = root / 'runs' / transport.generation / 'fixture'
    if fixture.exists():
        canonical.parent.mkdir(parents=True)
        os.rename(fixture, canonical)
        fixture.symlink_to(canonical)
    monkeypatch.setattr(transport, 'check_owner', check_owner)
    # test-contract: seam run the literal remote program with private paths and a fake NIC
    monkeypatch.setattr(transport, '_ssh_argv', ssh_argv)
    return transport


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['marker', 'generation', 'owner-mac', 'nic', 'helper'])
@pytest.mark.parametrize('action', ['stage', 'pull', 'cleanup'])
async def test_vm_acting_session_rechecks_identity_before_action(monkeypatch, tmp_path, fault, action):

    task = TASKS['textedit-fill']
    host = tmp_path / 'host'
    seed(host, task)
    fixture = tmp_path / 'guest'
    if action != 'stage':
        seed(fixture, task)
    refused = False
    transport = _fake_vm(monkeypatch, tmp_path, fixture, fault)
    try:
        if action == 'stage':
            await transport.stage(host, task)
        elif action == 'pull':
            await transport.pull(host, task)
        elif action == 'cleanup':
            await transport.cleanup_fixture()
    except RuntimeError as exc:
        refused = 'identity' in str(exc)
    assert refused, 'pinned image-family SSH alone does not bind the acting session to a clone and helper'
    assert not (tmp_path / 'runs' / ('a' * 64) / 'fixture').exists() if action == 'stage' else fixture.exists()
    assert (host / 'tide.txt').read_bytes() == b''


async def _fake_foreground(transport, *, before_commit='pass'):
    import os
    import socket
    import sys

    owner, eval_socket = socket.socketpair()
    reader, writer = os.pipe()
    code = f"""import os, socket
from pathlib import Path
with socket.socket(fileno={owner.fileno()}) as control, control.makefile('rb') as frames:
    with os.fdopen({writer}, 'wb', buffering=0) as output:
        for frame in frames:
            if frame.startswith(b'COMMIT '):
                {before_commit}
            output.write(frame)
"""
    try:
        process = await asyncio.wait_for(asyncio.create_subprocess_exec(
            sys.executable, '-u', '-c', code, pass_fds=(owner.fileno(), writer),
        ), 10)
    except BaseException:
        eval_socket.close()
        os.close(reader)
        raise
    finally:
        owner.close()
        os.close(writer)
    transport.control_fd = eval_socket.detach()
    transport.reader_fd = reader
    return process


async def _stop_fake_foreground(process):
    if process.returncode is None:
        process.kill()
    await asyncio.wait_for(process.wait(), 10)


@pytest.mark.asyncio
async def test_vm_cancelled_input_reaps_ssh_without_remote_stop_claim(monkeypatch, tmp_path):
    import signal
    import sys
    from types import SimpleNamespace

    from evals.computer_macos.vm_textedit import VmDesktop

    receipt = tmp_path / 'receipt'
    children = []
    real_spawn = asyncio.create_subprocess_exec
    code = """import json, pathlib, sys, time
prepare, number, raw = sys.stdin.readline().split(' ', 2)
assert prepare == 'PREPARE'
pathlib.Path(sys.argv[1]).write_text(raw)
time.sleep(30)
"""

    async def check_owner():
        pass

    async def start(*args, **kwargs):
        child = await real_spawn(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', start)
    transport = SimpleNamespace(retirement_required=False, check_owner=check_owner)
    owner = await _fake_foreground(transport)
    desktop = VmDesktop(transport, [sys.executable, '-c', code, str(receipt)])
    # Start an actual local transport child; no Tart/SSH/helper is contacted.
    request = asyncio.create_task(desktop.type_text('synthetic'))
    try:
        async with asyncio.timeout(10):
            while not receipt.exists() or not receipt.stat().st_size:
                # test-contract: latency readiness comes from a separate process's receipt file
                await asyncio.sleep(0.01)
        assert json.loads(receipt.read_text())["op"] == "type"
        desktop.stop_input()
        assert children[-1].returncode is None, 'VM stop_input must not kill local SSH'
    finally:
        request.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, 10)
        finally:
            await asyncio.wait_for(desktop.shutdown(), 10)
            await _stop_fake_foreground(owner)
    assert children[-1].returncode == -signal.SIGKILL
    assert transport.retirement_required, 'local SSH exit alone cannot certify remote stop'


@pytest.mark.asyncio
async def test_vm_output_collision_never_enters_second_bootstrap(monkeypatch, tmp_path):
    from evals.computer_macos import run

    entered = asyncio.Event()
    bootstraps = []

    class OwnedGuest:
        def __init__(self, name, lane):
            self.name = name

        async def bootstrap(self):
            bootstraps.append(self.name)
            entered.set()
            if len(bootstraps) > 1:
                raise RuntimeError('sentinel bootstrap')
            await asyncio.wait_for(asyncio.Event().wait(), 30)

    monkeypatch.setattr(run, 'VmTextEdit', OwnedGuest)
    # test-contract: seam substitute checkout provenance, not VM behavior
    monkeypatch.setattr(run, '_revision', lambda: 'test-revision')
    monkeypatch.setattr(run.sys, 'platform', 'darwin')
    monkeypatch.delenv('ZETA_COMPUTER_HELPER', raising=False)
    flags = ['run', '--tasks', 'textedit-fill', '--trials', '1', '--require-no-existing-windows', '--vm-guest']
    output = tmp_path / 'result.json'
    first = asyncio.create_task(run.suite(parser().parse_args([*flags, 'first']), tmp_path, output))
    try:
        gate = asyncio.create_task(asyncio.wait_for(entered.wait(), 10))
        try:
            done, _ = await asyncio.wait({first, gate}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
            if first in done:
                first.result()
            assert entered.is_set()
        finally:
            gate.cancel()
            await asyncio.wait_for(asyncio.gather(gate, return_exceptions=True), 10)
        with pytest.raises((RuntimeError, ValueError)):
            await asyncio.wait_for(run.suite(parser().parse_args([*flags, 'peer']), tmp_path, output), 10)
        assert bootstraps == ['first'], 'peer started with the reserved result path'
        assert output.read_bytes() == b'', 'peer published a result'
    finally:
        first.cancel()
        await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', [None, 'host', 'marker', 'helper', 'nic', 'owner-sigkill'])
async def test_vm_mutation_not_forwarded_after_live_identity_loss(monkeypatch, tmp_path, fault):
    import hashlib

    from evals.computer_macos.vm_textedit import VmDesktop

    transport = _fake_vm(monkeypatch, tmp_path, tmp_path / 'fixture')
    helper = tmp_path / 'zeta-computer-helper'
    seen = tmp_path / 'dispatches'
    helper.write_text(f'''#!/usr/bin/perl
$|=1;
while (<STDIN>) {{
    /"id":\\s*(\\d+)/ or die;
    my $id=$1;
    open(my $log,'>>',{json.dumps(str(seen))}) or die;
    print $log $_;
    close($log);
    print qq({{"id":$id,"ok":true,"version":"0.1.0"}}\\n);
}}
''')
    helper.chmod(0o700)
    transport.sha = hashlib.sha256(helper.read_bytes()).hexdigest()
    owner = tmp_path / '.zeta-cu-owner' / 'owner'
    owner.write_text(f'{transport.generation}\n{transport.mac}\n{transport.sha}\n')
    live = tmp_path / 'nic'
    live.write_text(transport.mac)
    host_valid = True
    entered, released = (tmp_path / n for n in ('entered', 'released'))

    async def check_owner():
        if not host_valid:
            raise RuntimeError('test host ownership lost')

    monkeypatch.setattr(transport, 'check_owner', check_owner)
    # test-contract: seam drive the fixed guest command via a fake local pinned endpoint
    argv = transport._ssh_argv('exec')
    argv[2] = argv[2].replace(f'"{transport.mac}"', f'do {{ open(my $f, "<", "{live}") or die; <$f> }};'.rstrip(';'))
    before_commit = "pass"
    if fault == 'owner-sigkill':
        pause = f'if Path({str(entered)!r}).exists():\n Path({str(released)!r}).touch()\n time.sleep(30)'
        before_commit = f'import time; exec({pause!r})'
    foreground = await _fake_foreground(transport, before_commit=before_commit)
    desktop = VmDesktop(transport, argv)
    dispatch = None
    try:
        assert (await desktop.hello())['version'] == '0.1.0'
        if fault == 'host':
            host_valid = False
        elif fault == 'marker':
            owner.unlink()
        elif fault == 'helper':
            helper.write_text('identity changed')
        elif fault == 'nic':
            live.write_text('02:00:00:00:00:09')
        if fault == 'owner-sigkill':
            entered.touch()
        dispatch = asyncio.create_task(desktop.type_text('synthetic input'))
        if fault == 'owner-sigkill':
            async with asyncio.timeout(10):
                while not released.exists():
                    # test-contract: latency fake guest receipt in a separate process
                    await asyncio.sleep(0.01)
            await _stop_fake_foreground(foreground)
        try:
            await asyncio.wait_for(dispatch, 10)
        except RuntimeError:
            pass
        expected = ['hello', 'type'] if fault is None else ['hello']
        assert [json.loads(line)['op'] for line in seen.read_text().splitlines()] == expected, 'unexpected helper dispatch'
        assert transport.retirement_required == bool(fault)
    finally:
        await _stop_fake_foreground(foreground)
        if dispatch is not None and not dispatch.done():
            dispatch.cancel()
            await asyncio.wait_for(asyncio.gather(dispatch, return_exceptions=True), 10)
        await asyncio.wait_for(desktop.shutdown(), 10)


@pytest.mark.asyncio
async def test_vm_storage_deadline_reaps_candidate_before_publish(monkeypatch, tmp_path):
    import sys

    from evals.computer_macos import vm_textedit as vm

    host, guest = tmp_path / 'host', tmp_path / 'guest'
    task = TASKS['textedit-fill']
    seed(host, task)
    seed(guest, task)
    (guest / 'tide.txt').write_text(task.expected['tide.txt'])
    transport = _fake_vm(monkeypatch, tmp_path, guest)
    marker = tmp_path / 'candidate-prepared'
    # test-contract: seam block after writing the candidate but before fsync completes
    real_worker = getattr(vm, '_storage_argv', None)

    def stalled_candidate(op, path):
        if op != 'candidate':
            return real_worker(op, path)
        code = 'import pathlib, sys, time; pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read()); pathlib.Path(sys.argv[2]).touch(); time.sleep(30)'
        return [sys.executable, '-c', code, str(path), str(marker)]

    # test-contract: seam substitute the stalled storage process argv
    monkeypatch.setattr(vm, '_storage_argv', stalled_candidate, raising=False)
    pull = asyncio.create_task(transport.pull(host, task))
    try:
        async with asyncio.timeout(10):
            while not marker.exists() and not pull.done():
                # test-contract: latency readiness comes from a separate process's receipt file
                await asyncio.sleep(0.01)
        assert (host / 'tide.txt').read_bytes() == b'', 'saved bytes published without the cancellable candidate boundary'
        assert marker.exists(), 'candidate process never started'
        pull.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pull, 10)
    finally:
        if not pull.done():
            pull.cancel()
            await asyncio.wait_for(asyncio.gather(pull, return_exceptions=True), 10)
    assert (host / 'tide.txt').read_bytes() == b''
    assert list(host.iterdir()) == [host / 'tide.txt']


_TEXTEDIT_ID = "11111111-1111-1111-1111-111111111111:1"
_TEXT_AREA = f'{_TEXTEDIT_ID} AXTextArea value="The tide is low."'


def _rendered_observation(lines):
    header = f"AX snapshot: {len(lines)} elements; bounds=[x,y,width,height] in screenshot pixels"
    return {"isError": False, "content": [
        {"type": "text", "text": "screenshot 8x8 image/png scale=1 origin=0,0"},
        {"type": "image", "data": "test image"},
        {"type": "text", "text": "\n".join([header, *lines])},
    ], "structuredContent": {"computer": {
        "action": "observe", "control": "idle", "frontmost_bundle_id": TEXTEDIT,
        "has_screenshot": True, "ax_partial": False, "ax_elements": len(lines),
    }}}


def test_vm_proof_observation_decodes_json_fields():
    from evals.computer_macos.run import _proof_observation

    row = fr'{_TEXTEDIT_ID} AXTextArea label="a quote: \"; value=literal" value="The tide is l\u006fw." focused bounds=[0,0,8,8]'
    assert _proof_observation(_rendered_observation([row]), "The tide is low.") == (_TEXTEDIT_ID, "The tide is low.")


@pytest.mark.parametrize("fault, lines, expected", [
    ("partial", [_TEXT_AREA], "The tide is low."),
    ("error", [_TEXT_AREA], "The tide is low."),
    ("spill", [_TEXT_AREA], "The tide is low."),
    ("rows", [], "The tide is low."),
    ("rows", [_TEXT_AREA, _TEXT_AREA], "The tide is low."),
    ("rows", [_TEXT_AREA, 'AXTextArea'], "The tide is low."),
    ("rows", [_TEXT_AREA, _TEXT_AREA.replace(" AXTextArea", "  AXTextArea")], "The tide is low."),
    ("id", [_TEXT_AREA.replace(_TEXTEDIT_ID, "bogus")], "The tide is low."),
    ("missing", [_TEXT_AREA.split(" value=")[0]], "The tide is low."),
    ("empty", [_TEXT_AREA.replace("The tide is low.", "")], "The tide is low."),
    ("bad-json", [_TEXT_AREA[:-1]], "The tide is low."),
    ("trailing", [_TEXT_AREA + ' value="second"'], "The tide is low."),
    ("wrong-before", [_TEXT_AREA.replace("low", "high")], "The tide is low."),
    ("wrong-after", [_TEXT_AREA], "The tide is high."),
])
def test_vm_proof_observation_refuses_ambiguous_or_malformed_results(fault, lines, expected):
    from evals.computer_macos.run import _proof_observation

    result = _rendered_observation(lines)
    if fault == "partial":
        result["structuredContent"]["computer"]["ax_partial"] = True
    if fault == "error":
        result["isError"] = True
    if fault == "spill":
        result["content"][-1]["path"] = "spill.txt"
    with pytest.raises(ValueError):
        _proof_observation(result, expected)


def test_vm_proof_cli_requires_fixed_args_and_foreground_owner(monkeypatch, tmp_path):
    from evals.computer_macos import run

    proof = ["prove-vm-edit-text", "--vm-guest", "probe", "--output", str(tmp_path / "result.json")]
    for argv in (proof[:-2], [proof[0], *proof[3:]], [*proof, "--model", "unused"],
                 [*proof, "--provider", "unused"], [*proof, "--tasks", "textedit-fill"]):
        with pytest.raises(SystemExit) as exc:
            parser().parse_args(argv)
        assert exc.value.code == 2
    monkeypatch.setattr(run.sys, "argv", ["run.py", *proof])
    monkeypatch.delenv("ZETA_EVAL_VM_NAME", raising=False)
    monkeypatch.delenv("ZETA_COMPUTER_HELPER", raising=False)
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
    assert not (tmp_path / "result.json").exists()


def test_vm_proof_cli_retains_guest_on_unverified_teardown(monkeypatch, tmp_path):
    from evals.computer_macos import run

    async def unverified(*args):
        raise run.vm_io.unverified_teardown()

    # test-contract: seam simulate the existing VM teardown failure at the CLI's suite boundary
    monkeypatch.setattr(run, "_interruptible", unverified)
    monkeypatch.setattr(run.vm_io, "teardown_unverified", False)
    monkeypatch.setattr(run.sys, "argv", [
        "run.py", "prove-vm-edit-text", "--vm-guest", "probe", "--output", str(tmp_path / "result.json"),
    ])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 74


def test_vm_proof_storage_rejects_unknown_selector(tmp_path):
    from evals.computer_macos.vm_textedit import _storage_work

    # test-contract: seam call the storage subprocess entrypoint with an invalid selector
    with pytest.raises(ValueError, match="unsupported VM TextEdit fixture selector"):
        _storage_work("grade", tmp_path / "unread", "arbitrary")


@pytest.mark.asyncio
@pytest.mark.parametrize('scenario', ['pass', 'cancel', 'deadline', 'unsaved', 'wrong-receipt'])
async def test_vm_valid_owned_suite_public_edit_save_without_provider(monkeypatch, tmp_path, scenario):
    import base64
    import hashlib
    import os
    import sys
    from io import BytesIO

    from PIL import Image

    from evals.computer_macos import run
    from evals.computer_macos.reset import UnsafeDesktop
    from zeta.providers import factory
    from zeta.tools import ToolRegistry

    calls = []
    execute = ToolRegistry.execute
    edit_signal = None

    async def record_execute(self, call, **kwargs):
        assert not kwargs and call.name == 'computer'
        assert os.environ['ZETA_ACCOUNT_HOME'] == os.environ['ZETA_HOME'] != str(Path.home() / '.zeta')
        nonlocal edit_signal
        edit_signal = self.abort_signal
        with events.open('a') as out:
            print(f"public:{call.arguments['action']}", file=out)
        result = await execute(self, call)
        calls.append((call.arguments, result))
        assert result["isError"] is False, result
        if scenario == 'wrong-receipt' and call.arguments['action'] == 'edit_text':
            result['content'][0]['text'] = result['content'][0]['text'].replace('1 changed', '0 changed')
        return result

    wire_call = run.VmDesktop._call

    async def record_wire(self, op, **kwargs):
        if op == 'ax_action':
            assert edit_signal is not None and kwargs['abort_signal'] == edit_signal
        return await wire_call(self, op, **kwargs)

    # test-contract: seam record real public dispatch and check the same abort signal reaches the wire
    monkeypatch.setattr(ToolRegistry, 'execute', record_execute)
    # test-contract: seam inspect abort identity at the real VM wire entry
    monkeypatch.setattr(run.VmDesktop, '_call', record_wire)

    transport = _fake_vm(monkeypatch, tmp_path, tmp_path / 'unused')
    helper = tmp_path / 'zeta-computer-helper'
    events = tmp_path / 'events'
    image = BytesIO()
    Image.new('RGB', (8, 8)).save(image, format='PNG')

    script = '''import json, pathlib, sys
assert sys.argv[1:] == ['--confine-to-window']
root = pathlib.Path(__file__).parent
claimed = False
path = root / 'runs' / GENERATION / 'fixture' / 'tide.txt'
text = None
observations = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req['op']
    with (root / 'events').open('a') as out:
        print(op, file=out)
    reply = dict(id=req['id'], ok=True, version='0.1.0', kill_switch=True, accessibility=True,
                 screen_recording=True, locked=False, secure_input=False, frontmost_bundle_id='com.apple.TextEdit', has_windows=False,
                 launch='textedit', window_check='unchanged', closed=True)
    if op == 'confine_claim':
        claimed = True
        reply['claimed'] = True
        text = path.read_text()
        assert text == 'The tide is low.'
    if op == 'ax_snapshot':
        assert claimed
        observations += 1
        reply.update(nodes=[dict(id=f'11111111-1111-1111-1111-111111111111:{observations}',
                                 role='AXTextArea', value=text)], partial=False, has_window=True)
    if op == 'ax_action':
        assert claimed and observations == 1 and req['action'] == 'edit_text'
        assert req['element_id'] == '11111111-1111-1111-1111-111111111111:1'
        assert req['edits'] == [dict(old=text, new='The tide is high.')]
        text = req['edits'][0]['new']
        reply.update(changed_operations=1, final_chars=len(text), final_lines=1, revision='a' * 64)
    if op == 'screenshot':
        reply.update(png_b64=PNG, width=8, height=8, scale=1, origin_x=0, origin_y=0)
    if op == 'fingerprint':
        reply.update(ok=False, error=dict(code='settle_unavailable', message='visual settle unavailable'))
    if op == 'key':
        assert claimed and observations == 2 and req['combo'] == 'cmd+s', req
        if SAVE:
            path.write_text(text)
    assert op != 'type'
    print(json.dumps(reply), flush=True)
'''
    helper.write_text(f'#!{sys.executable}\nGENERATION = {transport.generation!r}\n'
                      f'SAVE = {scenario != "unsaved"!r}\nPNG = {base64.b64encode(image.getvalue()).decode()!r}\n' + script)
    helper.chmod(0o700)
    transport.sha = hashlib.sha256(helper.read_bytes()).hexdigest()
    (tmp_path / '.zeta-cu-owner' / 'owner').write_text(f'{transport.generation}\n{transport.mac}\n{transport.sha}\n')
    transport.fixture = tmp_path / 'runs' / transport.generation / 'fixture'

    desktop_type = run.VmDesktop
    # Keep isinstance in the real run_trial path, only substitute the private local endpoint.
    class FakeVmDesktop(desktop_type):
        def __init__(self, vm):
            super().__init__(vm, vm._ssh_argv('exec'))

        async def shutdown(self):
            assert not transport.fixture.exists()
            assert output.read_bytes() == b''
            await super().shutdown()
            with events.open('a') as out:
                print('shutdown', file=out)

    async def bootstrap():
        pass

    def no_provider(*args, **kwargs):
        pytest.fail('no-model journey reached provider construction')

    monkeypatch.setattr(run, 'VmDesktop', FakeVmDesktop)
    monkeypatch.setattr(transport, 'bootstrap', bootstrap)
    monkeypatch.setattr(run, 'VmTextEdit', lambda *_: transport)
    # test-contract: seam substitute checkout provenance, not VM behavior
    monkeypatch.setattr(run, '_revision', lambda: 'test-revision')
    monkeypatch.setattr(run.sys, 'platform', 'darwin')
    monkeypatch.setattr(factory, 'build_backend', no_provider)
    args = parser().parse_args(['prove-vm-edit-text', '--vm-guest', 'probe', '--output', str(tmp_path / 'result.json')])
    output = tmp_path / 'result.json'
    monkeypatch.setenv('ZETA_COMPUTER_HELPER', str(helper))
    with pytest.raises(ValueError, match='no helper override'):
        await asyncio.wait_for(run.suite(args, tmp_path, output), 10)
    assert not output.exists()
    monkeypatch.delenv('ZETA_COMPUTER_HELPER')
    owner = await _fake_foreground(transport)
    try:
        if scenario in {'cancel', 'deadline'}:
            worker = run.vm_io._storage_argv
            receipt = tmp_path / 'publish-started'
            graded = []
            publish_children = []
            create_subprocess_exec = asyncio.create_subprocess_exec

            async def track_publish_child(*argv, **kwargs):
                child = await create_subprocess_exec(*argv, **kwargs)
                if str(receipt) in argv:
                    publish_children.append(child)
                return child

            def stall_publish(op, *values):
                if op == 'grade':
                    graded.append(True)
                if op == 'publish':
                    code = 'import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(30)'
                    return [sys.executable, '-c', code, str(receipt)]
                return worker(op, *values)

            # test-contract: seam stall the final rename worker and observe grade entry
            monkeypatch.setattr(run.vm_io, '_storage_argv', stall_publish)
            # test-contract: seam record the real publish child without changing its lifecycle
            monkeypatch.setattr(asyncio, 'create_subprocess_exec', track_publish_child)
            publish_timeout = None
            timeout_at = asyncio.timeout_at

            def track_publish_timeout(deadline):
                nonlocal publish_timeout
                timer = timeout_at(deadline)
                if deadline == transport.trial_deadline:
                    publish_timeout = timer
                return timer

            if scenario == 'deadline':
                # test-contract: seam retain the real fixture deadline to expire it after worker entry
                monkeypatch.setattr(asyncio, 'timeout_at', track_publish_timeout)
            suite_task = asyncio.create_task(run.suite(args, tmp_path, output))
            try:
                async with asyncio.timeout(10):
                    while not receipt.exists() and not suite_task.done():
                        # test-contract: latency receipt from the owned final-publication worker
                        await asyncio.sleep(0.01)
                assert receipt.exists(), 'final fixture publish did not enter bounded worker'
                if scenario == 'cancel':
                    suite_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(suite_task, 10)
                else:
                    assert publish_timeout is not None, 'fixture publication did not arm the trial deadline'
                    publish_timeout.reschedule(asyncio.get_running_loop().time())
                    with pytest.raises(UnsafeDesktop, match=f'task exceeded {run.TRIAL_SECONDS}s'):
                        await asyncio.wait_for(suite_task, 10)
                assert not graded and output.exists() and output.read_bytes() == b''
                assert len(publish_children) == 1
                child = publish_children[0]
                returncode = child.returncode
                assert returncode is not None, 'fixture publish child was not reaped'
                assert child.stdin.is_closing() and child.stdout.at_eof() and child.stderr.at_eof()
                # test-contract: latency a terminal child must be immediately waitable
                assert await asyncio.wait_for(child.wait(), 0.1) == returncode
                assert not [path for path in tmp_path.rglob('.zeta-cu-*') if path != tmp_path / '.zeta-cu-owner']
            finally:
                if not suite_task.done():
                    suite_task.cancel()
                    await asyncio.wait_for(asyncio.gather(suite_task, return_exceptions=True), 10)
                # Clean up a leaked sleeper only after checking production teardown.
                for child in publish_children:
                    if child.returncode is None:
                        child.kill()
                        await asyncio.wait_for(child.communicate(), 10)
            return
        if scenario in {'unsaved', 'wrong-receipt'}:
            reason = ('incorrect file contents: tide.txt' if scenario == 'unsaved'
                      else 'rendered or structured receipt did not match')
            with pytest.raises(UnsafeDesktop, match=reason):
                await asyncio.wait_for(run.suite(args, tmp_path, output), 20)
            actions = [args['action'] for args, _ in calls]
            assert actions == (['observe', 'edit_text', 'observe', 'key'] if scenario == 'unsaved'
                               else ['observe', 'edit_text'])
            assert output.read_bytes() == b'' and not transport.fixture.exists()
            return
        result = await asyncio.wait_for(run.suite(args, tmp_path, output), 20)
    finally:
        await _stop_fake_foreground(owner)
    assert result['status'] == 'complete' and result['trials'][0]['success']
    assert [args['action'] for args, _ in calls] == ['observe', 'edit_text', 'observe', 'key']
    before = calls[0][1]['content'][-1]['text']
    assert calls[1][0]['edits'] == [{'old': json.loads(before.rsplit(' value=', 1)[1]), 'new': 'The tide is high.'}]
    assert result['provider'] is result['model'] is None
    assert result['trials'][0]['task'] == 'vm-public-edit-proof'
    assert json.loads(output.read_text()) == result
    ops = events.read_text().splitlines()
    assert [op for op in ops if op.startswith('public:') or op in {'confine_claim', 'ax_action', 'key', 'confine_close'}] == [
        'confine_claim', 'public:observe', 'public:edit_text', 'ax_action', 'public:observe', 'public:key', 'key', 'confine_close',
    ]
    assert ops[-1] == 'shutdown' and ops.count('shutdown') == 1
    assert not transport.fixture.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['escape-cap', 'duplicate', 'boolean', 'extra'])
async def test_vm_malformed_foreground_marker_refused(monkeypatch, tmp_path, fault):
    import fcntl
    import os

    transport = _fake_vm(monkeypatch, tmp_path, tmp_path / 'guest')
    # test-contract: seam restore real ownership check while keeping Tart in a private fake
    monkeypatch.undo()
    tart = tmp_path / 'tart-local'
    identity = json.dumps({'MACAddress': transport.mac, 'Running': True})
    tart.write_text(f"#!/bin/sh\nprintf '%s' '{identity}'\n")
    tart.chmod(0o700)
    state = tmp_path / 'tart-home/cu-v2-managed'
    state.mkdir(parents=True)
    marker = state / f'{transport.name}.owned'
    row = {'schema': 1, 'name': transport.name, 'mac': transport.mac, 'generation': transport.generation,
           'owner_pid': os.getppid(), 'created_at': 1}
    raw = json.dumps(row)
    with (state / f'{transport.name}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker.write_text(raw)
        marker.chmod(0o600)
        await asyncio.wait_for(transport.check_owner(), 10)
        malformed = {'escape-cap': raw + ' ' * 4096, 'duplicate': raw.replace('"schema": 1', '"schema": 1, "schema": 1'),
                     'boolean': raw.replace('"schema": 1', '"schema": true'),
                     'extra': raw.replace('"schema": 1', '"schema": 1, "extra": 0')}[fault]
        marker.write_text(malformed)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(transport.check_owner(), 10)
        assert marker.read_text() == malformed


@pytest.mark.asyncio
async def test_vm_forced_reap_does_not_wait_for_inherited_pipe(tmp_path):
    import os
    import signal
    import sys

    from evals.computer_macos.vm_textedit import _output

    pidfile = tmp_path / 'descendant'
    code = '''import pathlib, subprocess, sys, time
p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
pathlib.Path(sys.argv[1]).write_text(str(p.pid))
time.sleep(30)
'''
    operation = asyncio.create_task(_output([sys.executable, '-c', code, str(pidfile)], b'', 0))
    try:
        async with asyncio.timeout(10):
            while not pidfile.exists() or not pidfile.stat().st_size:
                # test-contract: latency receipt from descendant-owning subprocess
                await asyncio.sleep(0.01)
        operation.cancel()
        done, _ = await asyncio.wait({operation}, timeout=6)
        assert operation in done, 'forced SSH reap waited for a descendant holding the pipe'
        with pytest.raises(RuntimeError, match='teardown'):
            operation.result()
    finally:
        if pidfile.exists() and pidfile.stat().st_size:
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        operation.cancel()
        await asyncio.wait_for(asyncio.gather(operation, return_exceptions=True), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize('case', [
    'success', 'aborted', 'cancel-owner', 'cancel-spawn', 'cancel-prepare', 'cancel-ready',
    'cancel-recheck', 'cancel-commit', 'cancel-reply', 'fail-before', 'fail-after',
    'bad-receipt', 'owner-restart', 'duplicate-commit', 'duplicate-input',
])
async def test_vm_edit_text_terminal_delivery(monkeypatch, tmp_path, case):
    import hashlib
    import sys

    from evals.computer_macos.reset import UnsafeDesktop
    from evals.computer_macos.vm_textedit import VmDesktop
    from zeta.core.abort import AbortSignal
    from zeta.tools.computer.backend import ComputerError

    transport = _fake_vm(monkeypatch, tmp_path, tmp_path / 'fixture')
    helper = tmp_path / 'zeta-computer-helper'
    seen, release = tmp_path / 'seen', tmp_path / 'release'
    receipt = {'changed_operations': 1, 'final_chars': 1, 'final_lines': 1, 'revision': 'a' * 64}
    helper.write_text(f'''#!{sys.executable}
import json, pathlib, sys, time
seen, release = map(pathlib.Path, ({str(seen)!r}, {str(release)!r}))
for line in sys.stdin:
    req = json.loads(line)
    assert 'abort_signal' not in req and req['action'] == 'edit_text'
    with seen.open('a') as out:
        print(req['id'], file=out)
    if {case == 'cancel-reply'!r}:
        while not release.exists():
            time.sleep(.01)
    if {case == 'fail-after'!r}:
        sys.exit(1)
    print(json.dumps(dict(id=req['id'], ok=True, **{({} if case == 'bad-receipt' else receipt)!r})), flush=True)
''')
    helper.chmod(0o700)
    transport.sha = hashlib.sha256(helper.read_bytes()).hexdigest()
    (tmp_path / '.zeta-cu-owner' / 'owner').write_text(f'{transport.generation}\n{transport.mac}\n{transport.sha}\n')
    # test-contract: seam drive the actual guest guard through a private local endpoint
    argv = transport._ssh_argv('exec')
    owner = await _fake_foreground(transport)
    desktop = VmDesktop(transport, argv)
    signal = AbortSignal()
    if case == 'aborted':
        signal.abort()
    entered, proceed = asyncio.Event(), asyncio.Event()

    async def pause(phase):
        if case == f'cancel-{phase}':
            entered.set()
            await asyncio.wait_for(proceed.wait(), 10)

    checks = 0
    replacement = None

    async def check_owner():
        nonlocal checks, replacement
        checks += 1
        await pause('owner' if checks == 1 else 'recheck')
        if checks == 2 and case == 'fail-before':
            raise RuntimeError('foreground identity changed')
        if checks == 2 and case == 'owner-restart':
            await _stop_fake_foreground(owner)
            from types import SimpleNamespace

            replacement = SimpleNamespace()
            replacement.process = await _fake_foreground(replacement)
            raise RuntimeError('foreground owner changed')

    loop = asyncio.get_running_loop()
    send = loop.sock_sendall

    async def observe_send(sock, data):
        prepare = data.startswith(b'PREPARE ')
        await pause('prepare' if prepare else 'commit')
        await send(sock, data)
        if not prepare and case == 'duplicate-commit':
            await send(sock, data)

    spawn = asyncio.create_subprocess_exec

    async def open_endpoint(*args, **kwargs):
        child = await spawn(*args, **kwargs)
        if case == 'cancel-ready' and child.stdout is not None:
            real_read = child.stdout.readuntil

            async def read(separator=b'\n'):
                await pause('ready')
                return await real_read(separator)

            child.stdout.readuntil = read
        return child

    async def edit():
        return await desktop.edit_text('window-element', 'com.apple.TextEdit', [{'op': 'append', 'text': 'x'}], abort_signal=signal)

    # test-contract: seam place gates at real transport await points, not in edit_text
    monkeypatch.setattr(transport, 'check_owner', check_owner)
    monkeypatch.setattr(loop, 'sock_sendall', observe_send)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', open_endpoint)
    opened = desktop._open_transport

    async def open_transport():
        await pause('spawn')
        return await opened()

    # test-contract: seam gate transport acquisition before its owned child starts
    monkeypatch.setattr(desktop, '_open_transport', open_transport)
    request = asyncio.create_task(edit())
    try:
        if case.startswith('cancel-'):
            if case == 'cancel-reply':
                async with asyncio.timeout(3):
                    while not seen.exists() and not request.done():
                        # test-contract: latency receipt from a separate fake helper process
                        await asyncio.sleep(.01)
                assert seen.exists(), 'public VM edit never reached fake Swift'
            else:
                ready = asyncio.create_task(asyncio.wait_for(entered.wait(), 10))
                try:
                    await asyncio.wait({ready, request}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
                    assert entered.is_set(), f'public VM edit never reached {case}'
                finally:
                    ready.cancel()
                    await asyncio.wait_for(asyncio.gather(ready, return_exceptions=True), 10)
            signal.abort()
            request.cancel()
            # A callback after Task.cancel lets the owner observe cancellation before gates open.
            await asyncio.sleep(0)
            request.cancel()
            if case in ['cancel-commit', 'cancel-reply']:
                assert not request.done(), 'committed edit detached before terminal reply'
            proceed.set()
            release.touch()
        outcome, = await asyncio.wait_for(asyncio.gather(request, return_exceptions=True), 10)
        pre_cancel = ['aborted', 'cancel-owner', 'cancel-spawn', 'cancel-prepare', 'cancel-ready', 'cancel-recheck']
        uncertain = ['fail-after', 'bad-receipt']
        refused = ['fail-before', 'owner-restart']
        if case in pre_cancel:
            assert isinstance(outcome, asyncio.CancelledError), f'pre-commit edit was not cancelled: {outcome!r}'
        elif case in uncertain:
            assert isinstance(outcome, ComputerError) and outcome.code == 'outcome_unverified', repr(outcome)
        elif case in refused:
            assert isinstance(outcome, UnsafeDesktop) and 'clone retirement required' in str(outcome), repr(outcome)
        else:
            assert outcome == receipt, f'public VM edit did not deliver its receipt: {outcome!r}'
        committed = case not in pre_cancel + refused
        assert signal.terminal_delivery_required is committed
        assert (seen.read_text().splitlines() if seen.exists() else []) == (['1'] if committed else [])
        if case in ['duplicate-commit', 'owner-restart', 'fail-after', 'bad-receipt']:
            with pytest.raises((RuntimeError, ComputerError)):
                await asyncio.wait_for(edit(), 10)
            assert (seen.read_text().splitlines() if seen.exists() else []) == (['1'] if committed else [])
        if case == 'duplicate-input':
            # Repeated public input is a new sequence, never a replay of the first COMMIT.
            assert await asyncio.wait_for(edit(), 10) == receipt
            assert seen.read_text().splitlines() == ['1', '2']
    finally:
        proceed.set()
        release.touch()
        if not request.done():
            request.cancel()
            await asyncio.wait_for(asyncio.gather(request, return_exceptions=True), 10)
        try:
            await asyncio.wait_for(desktop.shutdown(), 10)
        finally:
            await _stop_fake_foreground(owner)
            if replacement is not None or checks < 1 or case == 'cancel-owner':
                import os
                holder = replacement if replacement is not None else transport
                if replacement is not None:
                    await _stop_fake_foreground(replacement.process)
                for fd in (holder.control_fd, holder.reader_fd):
                    try:
                        os.close(fd)
                    except OSError:
                        pass
