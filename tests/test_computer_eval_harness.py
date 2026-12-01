from __future__ import annotations

import asyncio
import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import pytest

from evals.computer_macos.fixture import SAFARI, TASKS, grade_files, seed, serve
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
    with serve(TASKS["safari-navigate"]) as web:
        http(web.url + "2", b"target=three")
        assert web.grade() == "did not visit all fixture pages"
        for suffix in ("", "1", "2"):
            http(web.url + suffix)
        assert web.grade() is None
        http(web.url + "2", b"target=three")
        assert "2 submissions" in web.grade()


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
    trial = {"task": "safari-click", "trial": 1, "success": False, "wall_seconds": 3, "screenshots": 2,
                 "actions": {"left_click": 1}, "input_tokens": None, "output_tokens": None}
    atomic_json(base, {"schema": SCHEMA, "trials": [trial]})
    atomic_json(head, {"schema": SCHEMA, "trials": [dict(trial, success=True, input_tokens=55, output_tokens=5)]})
    table = compare(base, head)
    assert "| safari-click | 0/1 (0%) → 1/1 (100%) | 3.0 → 3.0 | 1 → 1 | 2 → 2 | — → 60 |" in table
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

    def stop_input(self):
        self.stopped = True

    def force_stop(self):
        self.forced = True

    async def click(self, x, y, button, count):
        await super().click(x, y, button, count)
        await asyncio.to_thread(http, self.url, b"target=confirm")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_trial_drives_real_loop_and_resets_on_success_or_cancel(tmp_path, cancel):
    provider = ScriptedProvider([
        ScriptedTurn(tool_calls=[ToolCall("shot", "computer", {"action": "screenshot"})],
                     usage={"input_tokens": 100, "output_tokens": 20}),
        ScriptedTurn(tool_calls=[ToolCall("click", "computer", {"action": "left_click", "coordinate": [60, 60]})]),
        ScriptedTurn(content=[TextContent("done")], delay=4 if cancel else 0),
    ])
    backend = Desktop(frontmost_bundle_id=SAFARI)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    with eval_home(tmp_path) as home:
        operation = run_trial("safari-click", 1, provider, backend, workspace, home, rows)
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
            assert row["actions"] == {"screenshot": 1, "left_click": 1}
            assert row["input_tokens"] >= 100
            assert row["output_tokens"] == 20
            assert row["estimated_cost_usd"] > 0
            assert [schema["name"] for schema in provider.calls[0][1]] == ["computer"]
    assert backend.closed
    assert not backend.folder.exists()
    assert backend.stopped is cancel
    with pytest.raises(OSError):
        http(backend.url)


@pytest.mark.asyncio
@pytest.mark.parametrize(("locked", "secure_input", "frontmost", "missing", "reason"), [
    (False, False, SAFARI, None, None),
    (True, False, SAFARI, None, "screen is locked"),
    (False, True, SAFARI, None, "secure input is active"),
    (False, False, "com.apple.UserNotificationCenter", None, "system dialog is frontmost"),
    (False, True, "com.apple.SecurityAgent", None, "system dialog is frontmost"),
    (False, False, "com.apple.CoreServicesUIAgent", None, "system dialog is frontmost"),
    (False, False, SAFARI, "screen_recording", "screen_recording"),
    (False, False, SAFARI, "accessibility", "accessibility"),
    (False, False, SAFARI, "kill_switch", "kill_switch"),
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
    backend = Desktop(frontmost_bundle_id=SAFARI)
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
    monkeypatch.setattr(run, "CLEANUP_SECONDS", 0.2)
    workspace = tmp_path / "trial"
    workspace.mkdir()
    rows = []
    provider = ScriptedProvider([ScriptedTurn(content=[TextContent("done")])])
    with eval_home(tmp_path) as home:
        task = asyncio.create_task(run_trial("safari-click", 1, provider, backend, workspace, home, rows))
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
@pytest.mark.parametrize("strict", [False, True])
async def test_existing_windows_flag_and_post_launch_snapshot(monkeypatch, tmp_path, strict):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from evals.computer_macos.reset import SkipTask, UnsafeDesktop
    from zeta.tools.computer.helper_client import HelperClient

    commands = []

    def request(_client, op, **args):
        commands.append(op)
        if op == "confine_prepare":
            return {"has_windows": args.get("require_no_windows", False)}
        if op == "confine_launch":
            return {"launch": "appleevent"}
        if op == "confine_claim":
            return {"claimed": True}
        assert op == "confine_verify"
        return {"window_check": "changed"}

    monkeypatch.setattr(HelperClient, "start", lambda _client: None)
    monkeypatch.setattr(HelperClient, "request", request)
    desktop = GuardedDesktop(["unused-helper"], require_no_windows=strict)
    with pytest.raises(SkipTask if strict else UnsafeDesktop, match="close your" if strict else "windows changed"):
        await desktop.open_window(TASKS["safari-click"], tmp_path, "http://127.0.0.1/fixture/")
    assert commands == (["confine_prepare"] if strict else ["confine_prepare", "confine_launch", "confine_claim", "confine_verify"])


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

    backend = CaptureOnce(frontmost_bundle_id=SAFARI)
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
            await asyncio.wait_for(run_trial("safari-click", trial, provider, backend, workspace, home, rows), 10)
            assert not backend.folder.exists()
    assert rows[0]["failure_reason"] == "capture window identity lost"
    assert rows[0]["window_check"] == "unchanged"
    assert rows[1]["success"]
    assert backend.preflights == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "fatal"), [("action_refused", False), ("not_permitted", True)])
async def test_helper_refusal_reaches_agent_tool_result(monkeypatch, tmp_path, code, fatal):
    from evals.computer_macos.reset import Desktop as GuardedDesktop
    from zeta.config.settings import ComputerUseConfig
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry
    from zeta.tools.computer.helper_client import HelperClient, HelperError

    def request(_client, op, **args):
        if op == "state":
            return {"locked": False, "secure_input": False, "frontmost_bundle_id": SAFARI}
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
