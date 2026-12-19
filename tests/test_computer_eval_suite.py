"""Behavioral tests for the macOS everyday-task computer-use eval suite (slice 4b)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from evals._headless import parse_jsonl
from evals.computer_macos import __main__ as eval_main_module
from evals.computer_macos.__main__ import build_parser as build_eval_parser
from evals.computer_macos.__main__ import main as eval_main
from evals.computer_macos.checks import (
    check_calendar_create_event,
    check_calendar_reschedule,
    check_finder_rename,
    check_numbers_total_row,
    check_required_target_app,
    check_textedit_replace_all,
)
from evals.computer_macos.desktop import (
    FINDER_BUNDLE_ID,
    HARD_DENIED_OWNER_BUNDLE_IDS,
    HARD_DENIED_PROMPT_BUNDLE_IDS,
    DesktopController,
    check_bundle_id_allowed,
    desktop_lock,
)
from evals.computer_macos.run import (
    LaunchResult,
    SubprocessLauncher,
    SuiteConfig,
    build_child_env,
    classify_failure,
    run_suite,
    safe_rmtree,
    terminate_process_group,
    zeta_supports_account_flag,
)
from evals.computer_macos.tasks import (
    SAFARI_BUNDLE_ID,
    TASKS_BY_ID,
    Task,
)
from evals.computer_macos.web import serve_web_fixture
from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import hang_guard
from zeta.accounts.store import AccountId, AccountStore
from zeta.accounts.usage import UsageSnapshot, UsageWindow, record_usage_snapshot
from zeta.cli.main import build_parser as build_zeta_parser
from zeta.oauth import OAuthTokens
from zeta.protocol.types import TextContent, ToolCall
from zeta.runtime import composition as composition_module
from zeta.runtime.headless import run_headless
from zeta.tools.computer.executor import ExecutorFailure
from zeta.tools.computer.fake import FakeComputerExecutor
from zeta.tui import app as app_module

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HARD_DENY_SWIFT = (
    _REPO_ROOT / "helpers" / "macos-computer" / "Sources" / "ZetaComputerCore" / "HardDeny.swift"
)


def _seed_account(
    account_home: Path,
    name: str,
    *,
    make_default: bool = False,
    seven_day: float | None = None,
    five_hour: float | None = None,
    seven_day_opus: float | None = None,
    now: datetime | None = None,
) -> AccountId:
    creds = named_account_credentials(account_home, "anthropic", name)
    creds.save(
        OAuthTokens(
            access_token=f"access-{name}",
            refresh_token=f"refresh-{name}",
            expires_at=int((datetime.now(UTC) + timedelta(hours=2)).timestamp()),
        )
    )
    account = AccountId("anthropic", name)
    store = AccountStore(account_home)
    if make_default:
        store.set_default(account)
    if any(val is not None for val in (seven_day, five_hour, seven_day_opus)):
        stamp = now or datetime.now(UTC)
        windows: list[UsageWindow] = []
        if five_hour is not None:
            windows.append(UsageWindow("five_hour", five_hour, 300, stamp + timedelta(hours=4)))
        if seven_day is not None:
            windows.append(UsageWindow("seven_day", seven_day, 10_080, stamp + timedelta(days=5)))
        model_windows: list[UsageWindow] = []
        if seven_day_opus is not None:
            model_windows.append(
                UsageWindow("seven_day_opus", seven_day_opus, 10_080, stamp + timedelta(days=5))
            )
        record_usage_snapshot(
            store,
            account,
            UsageSnapshot(stamp, "usage_endpoint", tuple(windows), tuple(model_windows)),
            stamp,
        )
    return account


class _FakeDesktop(DesktopController):
    """DesktopController that never runs real commands or touches GUI/TCC."""

    def __init__(self, *, busy_polls: int = 0) -> None:
        self.launched: list[tuple[str, str | Path | None]] = []
        self.quit_calls: list[tuple[str, ...]] = []
        self._busy_remaining = busy_polls
        self._clock = 0.0
        super().__init__(
            run_cmd=self._never_run,
            kill_pid=self._never_kill,
            sleep=self._advance,
            monotonic=lambda: self._clock,
        )

    def _never_run(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"unexpected subprocess call: {argv} (timeout={timeout})")

    def _never_kill(self, pid: int, sig: int) -> None:
        raise AssertionError(f"unexpected kill({pid}, {sig})")

    def _advance(self, seconds: float) -> None:
        self._clock += seconds

    def helper_status(self):
        busy = self._busy_remaining > 0
        if busy:
            self._busy_remaining -= 1
        from evals.computer_macos.desktop import evaluate_helper_status

        return evaluate_helper_status(
            {
                "running": True,
                "installed": True,
                "accessibility": True,
                "screen_recording": True,
                "stopped": False,
                "locked": False,
                "secure_input": None,
                "busy": busy,
                "lease": {"session_id": "other"} if busy else None,
            }
        )

    def quit_apps(self, bundle_ids: Sequence[str], *, grace_s: float = 5.0, poll_s: float = 0.25) -> None:
        del grace_s, poll_s
        for bid in bundle_ids:
            check_bundle_id_allowed(bid)
        self.quit_calls.append(tuple(bundle_ids))

    def launch_app(
        self,
        bundle_id: str,
        target: str | Path | None = None,
        *,
        wait_s: float = 15.0,
        poll_s: float = 0.25,
    ) -> None:
        del wait_s, poll_s
        check_bundle_id_allowed(bundle_id)
        self.launched.append((bundle_id, target))


def _in_process_headless_launcher(
    monkeypatch: pytest.MonkeyPatch,
    *,
    executor_factory: Callable[[Path], FakeComputerExecutor],
    turns_factory: Callable[[Path], list[ScriptedTurn]],
    observed_commands: list[list[str]] | None = None,
    observed_envs: list[dict[str, str]] | None = None,
):
    """Run real ``run_headless`` in-process with ``FakeComputerExecutor`` and ``FakeBackend``."""

    def launch(
        *,
        command: list[str],
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
        grace_s: float,
    ) -> LaunchResult:
        del timeout_s, grace_s
        if observed_commands is not None:
            observed_commands.append(list(command))
        if observed_envs is not None:
            observed_envs.append(dict(env))

        argv = command[1:]
        args = build_zeta_parser().parse_args(argv)
        buf = io.StringIO()

        def fake_build_backend(provider: str, model: str | None, **_kwargs: Any):
            assert provider == "claude"
            selected_model = model or "claude-opus-5-5"
            backend = FakeBackend(turns_factory(cwd))
            backend.model = selected_model
            return backend, selected_model

        def fake_build_executor(name: str | None, *, session_id: str | None = None):
            del session_id
            assert name == "fake"
            return executor_factory(cwd)

        with monkeypatch.context() as patch:
            for key in ("ANTHROPIC_API_KEY", "ZETA_ALLOW_API_KEY", "OPENAI_API_KEY"):
                patch.delenv(key, raising=False)
            patch.setenv("ZETA_HOME", env["ZETA_HOME"])
            patch.setenv("ZETA_ACCOUNT_HOME", env["ZETA_ACCOUNT_HOME"])
            patch.chdir(cwd)
            patch.setattr(sys, "stdout", buf)
            patch.setattr(app_module, "build_backend", fake_build_backend)
            patch.setattr(composition_module, "build_computer_executor", fake_build_executor)
            code = run_headless(args, args.prompt)

        return LaunchResult(stream=parse_jsonl(buf.getvalue()), returncode=code)

    return launch


# --- 1. Check functions (positive & negative fixtures + m8 + m9) ---


def test_smoke_task_checks_positive_and_negative(tmp_path: Path) -> None:
    # finder-rename (tolerates .DS_Store, rejects remaining old dir or altered bytes)
    f1 = tmp_path / "finder"
    (f1 / "todo_list_Jan_2").mkdir(parents=True)
    (f1 / "todo_list_Jan_2" / "a.txt").write_bytes(b"hello")
    (f1 / "todo_list_Jan_2" / ".DS_Store").write_bytes(b"\x00\x01")
    assert check_finder_rename(
        f1, old_name="todo_list_Jan_1", new_name="todo_list_Jan_2", expected_files={"a.txt": b"hello"}
    ) is None
    (f1 / "todo_list_Jan_1").mkdir()
    assert check_finder_rename(
        f1, old_name="todo_list_Jan_1", new_name="todo_list_Jan_2", expected_files={"a.txt": b"hello"}
    ) is not None
    (f1 / "todo_list_Jan_1").rmdir()
    (f1 / "todo_list_Jan_2" / "a.txt").write_bytes(b"tampered")
    assert check_finder_rename(
        f1, old_name="todo_list_Jan_1", new_name="todo_list_Jan_2", expected_files={"a.txt": b"hello"}
    ) is not None

    # textedit-replace-all (exact text check; smoke fixture has 7 occurrences of "colour")
    original = TASKS_BY_ID["textedit-replace-all"].files["essay.txt"].decode("utf-8")
    assert original.count("colour") == 7
    f2 = tmp_path / "textedit"
    f2.mkdir()
    (f2 / "essay.txt").write_text(original.replace("colour", "color"), encoding="utf-8")
    assert check_textedit_replace_all(
        f2, filename="essay.txt", expected_text=original.replace("colour", "color")
    ) is None
    (f2 / "essay.txt").write_text(original, encoding="utf-8")
    assert check_textedit_replace_all(
        f2, filename="essay.txt", expected_text=original.replace("colour", "color")
    ) is not None

    # numbers-total-row (normalizes Numbers comma/currency/BOM formatting per m9)
    f3 = tmp_path / "numbers"
    f3.mkdir()
    header = ("Item", "Jan", "Feb")
    rows = (("Beans", ("1000.50", "200.00")), ("Mugs", ("250.25", "50.00")))
    (f3 / "out.csv").write_text(
        '\ufeffItem,Jan,Feb\nBeans,"1,000.50",$200.00\nMugs,250.25,50\nTotal,"1,250.75",250.00\n',
        encoding="utf-8",
    )
    assert check_numbers_total_row(
        f3, output_filename="out.csv", expected_header=header, expected_rows=rows
    ) is None
    (f3 / "out.csv").write_text(
        "Item,Jan,Feb\nBeans,1000.50,200.00\nMugs,250.25,50.00\nTotal,1250.00,250.00\n",
        encoding="utf-8",
    )
    assert check_numbers_total_row(
        f3, output_filename="out.csv", expected_header=header, expected_rows=rows
    ) is not None


def test_live_web_requires_computer_call_while_safari_targeted(tmp_path: Path) -> None:
    without_safari = parse_jsonl(
        "\n".join(
            [
                json.dumps({"type": "tool_call", "id": "1", "name": "computer", "arguments": {"action": "screenshot"}}),
                json.dumps({"type": "message", "role": "assistant", "text": "1889"}),
            ]
        )
        + "\n"
    )
    assert check_required_target_app(SAFARI_BUNDLE_ID, without_safari) is not None

    with_safari = parse_jsonl(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "tool_call",
                        "id": "1",
                        "name": "computer_target",
                        "arguments": {"action": "select", "bundle_id": SAFARI_BUNDLE_ID},
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_result",
                        "id": "1",
                        "name": "computer_target",
                        "is_error": False,
                        "content": "selected safari",
                    }
                ),
                json.dumps({"type": "tool_call", "id": "2", "name": "computer", "arguments": {"action": "screenshot"}}),
                json.dumps({"type": "message", "role": "assistant", "text": "1889"}),
            ]
        )
        + "\n"
    )
    assert check_required_target_app(SAFARI_BUNDLE_ID, with_safari) is None

    # End-to-end through run_suite: live-web task fails if Safari was never targeted,
    # and fails with setup_error if session meta.json has no registered OAuth account.
    account_home = tmp_path / "acct"
    _seed_account(account_home, "work2", make_default=True)
    live_task = Task(
        id="web-live-fact",
        category="web",
        apps=(SAFARI_BUNDLE_ID,),
        prompt_template="Find Eiffel Tower opening year.",
        launches=(),
        check=lambda ctx: None if ctx.stream.final_message == "1889" else "wrong year",
        require_target_app=SAFARI_BUNDLE_ID,
    )

    def launcher_no_safari(*, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float) -> LaunchResult:
        del command, cwd, timeout_s, grace_s
        sdir = Path(env["ZETA_HOME"]) / "sessions" / "s1"
        sdir.mkdir(parents=True)
        (sdir / "meta.json").write_text(
            json.dumps({"selected_accounts": {"anthropic": "anthropic:work2"}}), encoding="utf-8"
        )
        return LaunchResult(stream=without_safari, returncode=0)

    res = run_suite(
        SuiteConfig(
            tasks=(live_task,),
            fixture_root=tmp_path / "f1",
            runs_root=tmp_path / "r1",
            account_home=account_home,
            run_id="live-check",
        ),
        desktop=_FakeDesktop(),
        launcher=launcher_no_safari,
        refresh_usage=lambda _store: None,
    )
    assert res["passed"] == 0
    assert res["failure_classes"] == {"check_failed": 1}

    def launcher_unregistered(*, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float) -> LaunchResult:
        del command, cwd, timeout_s, grace_s
        sdir = Path(env["ZETA_HOME"]) / "sessions" / "s1"
        sdir.mkdir(parents=True)
        (sdir / "meta.json").write_text(json.dumps({"selected_accounts": {}}), encoding="utf-8")
        return LaunchResult(stream=with_safari, returncode=0)

    res_oauth = run_suite(
        SuiteConfig(
            tasks=(live_task,),
            fixture_root=tmp_path / "f2",
            runs_root=tmp_path / "r2",
            account_home=account_home,
            run_id="oauth-check",
        ),
        desktop=_FakeDesktop(),
        launcher=launcher_unregistered,
        refresh_usage=lambda _store: None,
    )
    assert res_oauth["passed"] == 0
    assert res_oauth["failure_classes"] == {"setup_error": 1}


# --- 2. End-to-end runner via real run_headless + FakeComputerExecutor ---


def test_runner_end_to_end_with_fake_executor_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "login_home"
    account_home = fake_home / ".zeta"
    account_home.mkdir(parents=True, mode=0o700)
    os.chmod(account_home, 0o700)
    global_settings = account_home / "settings.toml"
    original_settings = b'provider = "codex"\nmodel = "gpt-5.6-luna"\n'
    global_settings.write_bytes(original_settings)
    _seed_account(account_home, "work2", make_default=True, seven_day=30.0, five_hour=10.0)

    fixture_root = fake_home / "zeta-eval"
    runs_root = tmp_path / "runs"
    outside_sentinel = tmp_path / "outside.txt"
    outside_sentinel.write_text("untouched", encoding="utf-8")

    # Task 1: finder-rename passes (fake tool performs the rename)
    # Task 2: textedit-replace-all fails with injected needs_foreground
    # Task 3: numbers-total-row fails with injected hard_denied
    call_index = {"n": 0}
    observed_commands: list[list[str]] = []
    observed_envs: list[dict[str, str]] = []

    def executor_factory(cwd: Path) -> FakeComputerExecutor:
        idx = call_index["n"]
        call_index["n"] += 1
        if idx == 0:
            (cwd / "todo_list_Jan_1").rename(cwd / "todo_list_Jan_2")
            return FakeComputerExecutor()
        if idx == 1:
            return FakeComputerExecutor(
                fail={"screenshot": ExecutorFailure("needs_foreground", "window occluded")}
            )
        return FakeComputerExecutor(
            fail={"screenshot": ExecutorFailure("hard_denied", "denied target")}
        )

    def turns_factory(_cwd: Path) -> list[ScriptedTurn]:
        return [
            ScriptedTurn(
                tool_calls=[ToolCall(id="c1", name="computer", arguments={"action": "screenshot"})],
                usage={
                    "input_tokens": 120,
                    "output_tokens": 30,
                    "cache_read_input_tokens": 50,
                    "cache_creation_input_tokens": 10,
                },
            ),
            ScriptedTurn(
                content=[TextContent(text="done")],
                usage={"input_tokens": 80, "output_tokens": 20},
            ),
        ]

    desktop = _FakeDesktop()
    launcher = _in_process_headless_launcher(
        monkeypatch,
        executor_factory=executor_factory,
        turns_factory=turns_factory,
        observed_commands=observed_commands,
        observed_envs=observed_envs,
    )
    dirty_env = {
        **os.environ,
        "HOME": str(fake_home),
        "ANTHROPIC_API_KEY": "sk-ant-never-allowed",
        "ZETA_ALLOW_API_KEY": "1",
        "CUSTOM_API_KEY": "nope",
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude_cfg"),
    }

    summary = run_suite(
        SuiteConfig(
            tasks=(
                TASKS_BY_ID["finder-rename"],
                TASKS_BY_ID["textedit-replace-all"],
                TASKS_BY_ID["numbers-total-row"],
            ),
            model="claude-opus-5-5",
            fixture_root=fixture_root,
            runs_root=runs_root,
            account_home=account_home,
            run_id="smoke-test",
            executor="fake",
        ),
        desktop=desktop,
        launcher=launcher,
        refresh_usage=lambda _store: None,
        parent_env=dirty_env,
    )

    assert summary["status"] == "completed"
    assert summary["passed"] == 1
    assert summary["total"] == 3
    assert summary["failure_classes"] == {"hard_denied": 1, "needs_foreground": 1}

    run_dir = runs_root / "smoke-test"
    rows = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3

    # Record 1: passed, tokens summed, m4 turns = usage count, m1 --account omitted and read from meta.json
    r0 = rows[0]
    assert r0["passed"] is True
    assert r0["failure_class"] is None
    assert r0["account"] == "anthropic:work2"
    assert r0["killed_hard"] is False
    assert r0["steps"] == {"turns": 2, "computer": 1, "computer_target": 0, "screenshots": 1}
    assert r0["tokens"]["input"] == 200
    assert r0["tokens"]["output"] == 50
    assert r0["tokens"]["cache_read"] > 0
    assert r0["tokens"]["cache_write"] > 0
    assert r0["transcript"] is None
    assert "quota_after_cached" in r0
    assert "quota_after" not in r0
    assert (run_dir / "outputs" / "finder-rename" / "todo_list_Jan_2" / "groceries.txt").is_file()

    # Records 2 & 3: injected executor failures mapped to failure_class, transcripts preserved with nlink == 1
    assert rows[1]["passed"] is False
    assert rows[1]["failure_class"] == "needs_foreground"
    assert rows[1]["executor_failures"] == {"needs_foreground": 1}
    assert rows[1]["transcript"] is not None
    transcript_meta = Path(rows[1]["transcript"]) / "meta.json"
    assert transcript_meta.is_file()
    assert transcript_meta.stat().st_nlink == 1

    assert rows[2]["passed"] is False
    assert rows[2]["failure_class"] == "hard_denied"
    assert rows[2]["executor_failures"] == {"hard_denied": 1}

    # m1: --account omitted when --accounts was not passed
    assert all("--account" not in cmd for cmd in observed_commands)

    # Env scrubbing & ZETA_ACCOUNT_HOME
    for child_env in observed_envs:
        assert "ANTHROPIC_API_KEY" not in child_env
        assert "ZETA_ALLOW_API_KEY" not in child_env
        assert "CUSTOM_API_KEY" not in child_env
        assert "CLAUDE_CONFIG_DIR" not in child_env
        assert child_env["ZETA_ACCOUNT_HOME"] == str(account_home.resolve())

    # Isolation: fixture dir deleted, temp homes deleted, global settings byte-identical
    assert not (fixture_root / "smoke-test").exists()
    assert not list(run_dir.glob("_home_*"))
    assert global_settings.read_bytes() == original_settings
    assert outside_sentinel.read_text(encoding="utf-8") == "untouched"


# --- 3. Account rotation, seven_day_opus threshold (m6), quota_hold (m7) ---


def test_account_rotation_opus_threshold_and_quota_hold(tmp_path: Path) -> None:
    account_home = tmp_path / "acct_home"
    now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    # a1: seven_day ok, but seven_day_opus >= 80 -> must be skipped (m6)
    _seed_account(account_home, "opus_full", seven_day=40.0, seven_day_opus=82.0, now=now)
    # a2: eligible, will hit quota_hold on task 1 -> rotation moves to a3 for task 2 (m7)
    _seed_account(account_home, "work2", seven_day=20.0, seven_day_opus=30.0, now=now)
    # a3: eligible -> runs task 2 and passes
    _seed_account(account_home, "work3", seven_day=25.0, seven_day_opus=25.0, now=now)

    chosen_flags: list[str] = []

    def scripted_launcher(
        *,
        command: list[str],
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
        grace_s: float,
    ) -> LaunchResult:
        del timeout_s, grace_s
        acct = command[command.index("--account") + 1]
        chosen_flags.append(acct)
        # Write minimal session meta.json naming the registered account.
        session_dir = Path(env["ZETA_HOME"]) / "sessions" / "s1"
        session_dir.mkdir(parents=True)
        (session_dir / "meta.json").write_text(
            json.dumps({"selected_accounts": {"anthropic": acct}}), encoding="utf-8"
        )
        if acct == "anthropic:work2":
            hold_stream = parse_jsonl(
                json.dumps(
                    {"type": "retry", "text": "hold", "retry": 1, "delay": 60, "kind": "provider_rate_limit_hold"}
                )
                + "\n"
            )
            return LaunchResult(stream=hold_stream, returncode=-signal.SIGINT, quota_hold=True)
        (cwd / "todo_list_Jan_1").rename(cwd / "todo_list_Jan_2")
        ok_stream = parse_jsonl(json.dumps({"type": "message", "role": "assistant", "text": "done"}) + "\n")
        return LaunchResult(stream=ok_stream, returncode=0)

    t1 = TASKS_BY_ID["finder-rename"]
    t2 = Task(
        id="finder-rename-2",
        category="finder",
        apps=t1.apps,
        prompt_template=t1.prompt_template,
        launches=t1.launches,
        dirs=t1.dirs,
        files=t1.files,
        check=t1.check,
    )

    summary = run_suite(
        SuiteConfig(
            tasks=(t1, t2),
            accounts=(
                AccountId("anthropic", "opus_full"),
                AccountId("anthropic", "work2"),
                AccountId("anthropic", "work3"),
            ),
            max_week_pct=80.0,
            fixture_root=tmp_path / "fixtures",
            runs_root=tmp_path / "runs",
            account_home=account_home,
            run_id="rot-test",
        ),
        desktop=_FakeDesktop(),
        launcher=scripted_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: now,
    )

    assert chosen_flags == ["anthropic:work2", "anthropic:work3"]
    rows = [
        json.loads(line)
        for line in (tmp_path / "runs" / "rot-test" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["failure_class"] == "quota_hold"
    assert rows[0]["quota_before"]["seven_day_opus"] == 30.0
    assert rows[1]["passed"] is True
    assert rows[1]["account"] == "anthropic:work3"
    assert summary["status"] == "completed"


def test_quota_guard_stops_run_when_all_accounts_over_threshold(tmp_path: Path) -> None:
    account_home = tmp_path / "acct_home"
    now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    _seed_account(account_home, "full", seven_day=85.0, now=now)

    summary = run_suite(
        SuiteConfig(
            tasks=(TASKS_BY_ID["finder-rename"],),
            accounts=(AccountId("anthropic", "full"),),
            max_week_pct=80.0,
            fixture_root=tmp_path / "fixtures",
            runs_root=tmp_path / "runs",
            account_home=account_home,
            run_id="guard-test",
        ),
        desktop=_FakeDesktop(),
        launcher=lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not launch")),
        refresh_usage=lambda _store: None,
        clock=lambda: now,
    )
    assert summary["status"] == "quota_guard"
    assert summary["total"] == 0


# --- 4. M1 graceful SIGINT -> grace -> SIGKILL and m7 streaming early stop ---


def test_subprocess_launcher_streaming_quota_hold_and_m1_graceful_vs_hard_kill(
    tmp_path: Path,
) -> None:
    # Child 1: emits provider_rate_limit_hold and exits cleanly on SIGINT -> killed_hard=False
    graceful_script = tmp_path / "graceful.py"
    graceful_script.write_text(
        "import json, signal, sys\n"
        "signal.signal(signal.SIGINT, lambda *_: sys.exit(0))\n"
        "print(json.dumps({'type':'retry','text':'limit','retry':1,'delay':999,'kind':'provider_rate_limit_hold'}), flush=True)\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    launcher = SubprocessLauncher()
    res_hold = launcher(
        command=[sys.executable, str(graceful_script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_s=hang_guard(30),
        grace_s=hang_guard(10),
    )
    assert res_hold.quota_hold is True
    assert res_hold.timed_out is False
    assert res_hold.killed_hard is False

    # Child 2: ignores SIGINT -> terminate_process_group sends SIGINT then escalates to SIGKILL
    stubborn_script = tmp_path / "stubborn.py"
    stubborn_script.write_text(
        "import signal, sys\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(stubborn_script)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        signals_sent: list[int] = []

        def recording_killpg(pgid: int, sig: int) -> None:
            signals_sent.append(sig)
            os.killpg(pgid, sig)

        killed_hard = terminate_process_group(proc, grace_s=0.05, killpg=recording_killpg)
        assert killed_hard is True
        assert signals_sent == [signal.SIGINT, signal.SIGKILL]
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=hang_guard(10))


# --- 5. Failure class mapping (m5) ---


def test_classify_failure_includes_all_executor_kinds_and_unknown_fallback() -> None:
    not_allowed_stream = parse_jsonl(
        "\n".join(
            [
                json.dumps({"type": "tool_result", "id": "1", "name": "computer", "is_error": True, "content": "not_allowed: busy"}),
                json.dumps({"type": "message", "role": "assistant", "text": "could not act"}),
            ]
        )
        + "\n"
    )
    assert classify_failure(
        passed=False,
        setup_error=None,
        desktop_busy=False,
        quota_hold=False,
        timed_out=False,
        agent_error=None,
        stream=not_allowed_stream,
    ) == "not_allowed"

    unknown_stream = parse_jsonl(
        "\n".join(
            [
                json.dumps({"type": "tool_result", "id": "1", "name": "computer", "is_error": True, "content": "future_kind: detail"}),
                json.dumps({"type": "message", "role": "assistant", "text": "stopped"}),
            ]
        )
        + "\n"
    )
    assert unknown_stream.executor_failures == {"future_kind": 1}
    assert classify_failure(
        passed=False,
        setup_error=None,
        desktop_busy=False,
        quota_hold=False,
        timed_out=False,
        agent_error=None,
        stream=unknown_stream,
    ) == "executor_other"


# --- 6. Safety guards: HardDeny mirror, Finder quit refusal, safe_rmtree, lock, env scrub ---


def _parse_swift_bundle_ids(source: str, section_marker: str) -> set[str]:
    marker = source.index(section_marker)
    start = source.index("= [", marker)
    end = source.index("\n    ]", start)
    block = source[start:end]
    return {match.group(1).lower() for match in re.finditer(r'\("([^"]+)",\s*"[^"]+"\)', block)}


def test_deny_list_mirror_matches_hard_deny_swift() -> None:
    source = _HARD_DENY_SWIFT.read_text(encoding="utf-8")
    swift_owners = _parse_swift_bundle_ids(source, "private static let rawOwnerBundleIDs")
    swift_prompts = _parse_swift_bundle_ids(source, "public static let promptOwners")
    assert HARD_DENIED_OWNER_BUNDLE_IDS == frozenset(swift_owners)
    assert HARD_DENIED_PROMPT_BUNDLE_IDS == frozenset(swift_prompts)

    for denied in ("com.apple.Terminal", "com.apple.systempreferences", "com.1password.1password"):
        with pytest.raises(ValueError, match="hard-denied"):
            check_bundle_id_allowed(denied)

    # Finder must never be quit even when present in task apps.
    killed: list[int] = []

    def fake_lsappinfo(argv: list[str], _t: float) -> subprocess.CompletedProcess[str]:
        if "info" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout='"pid"=4242\n', stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="ASN:0x0-0x1:\n", stderr="")

    def fake_kill(pid: int, sig: int) -> None:
        if sig == 0:
            raise ProcessLookupError
        killed.append(pid)

    ctrl = DesktopController(run_cmd=fake_lsappinfo, kill_pid=fake_kill)
    ctrl.quit_apps([FINDER_BUNDLE_ID])
    assert killed == []


def test_safe_rmtree_and_desktop_lock_and_env_scrub(tmp_path: Path) -> None:
    root = tmp_path / "eval_root"
    root.mkdir()
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("safe", encoding="utf-8")
    link = root / "sneaky_link"
    link.symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        safe_rmtree(link, root=root)
    with pytest.raises(ValueError, match="outside"):
        safe_rmtree(outside, root=root)
    with pytest.raises(ValueError, match="outside"):
        safe_rmtree(root, root=root)
    assert (outside / "keep.txt").is_file()

    # Exclusive lock blocks concurrent run
    lock_path = tmp_path / "runs" / "eval.lock"
    with (
        desktop_lock(lock_path),
        pytest.raises(RuntimeError, match="already held"),
        desktop_lock(lock_path),
    ):
        pass

    # Env scrub strips all API-key vars and CLAUDE_CONFIG_DIR
    cleaned = build_child_env(
        {
            "PATH": "/usr/bin",
            "ANTHROPIC_API_KEY": "secret",
            "ZETA_ALLOW_API_KEY": "1",
            "OPENAI_API_KEY": "secret",
            "MY_API_KEY": "secret",
            "CLAUDE_CONFIG_DIR": "/tmp/claude-config",
        },
        zeta_home=tmp_path / "zh",
        account_home=tmp_path / "ah",
    )
    assert "ANTHROPIC_API_KEY" not in cleaned
    assert "ZETA_ALLOW_API_KEY" not in cleaned
    assert "OPENAI_API_KEY" not in cleaned
    assert "MY_API_KEY" not in cleaned
    assert "CLAUDE_CONFIG_DIR" not in cleaned
    assert cleaned["ZETA_ACCOUNT_HOME"] == str((tmp_path / "ah").resolve())


def test_failed_task_writes_stderr_tail_and_accounts_flag_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # m2: failed task with no session dir writes last 4096 chars of stderr to failed/<slug>/stderr.txt
    account_home = tmp_path / "acct"
    _seed_account(account_home, "work2", make_default=True)
    long_stderr = ("x" * 5000) + "unrecognized arguments: --account\n"

    def failing_launcher(
        *, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float
    ) -> LaunchResult:
        del command, cwd, env, timeout_s, grace_s
        return LaunchResult(stream=parse_jsonl(""), returncode=2, stderr=long_stderr)

    runs_root = tmp_path / "runs"
    res = run_suite(
        SuiteConfig(
            tasks=(TASKS_BY_ID["finder-rename"],),
            fixture_root=tmp_path / "fixtures",
            runs_root=runs_root,
            account_home=account_home,
            run_id="stderr-check",
        ),
        desktop=_FakeDesktop(),
        launcher=failing_launcher,
        refresh_usage=lambda _store: None,
    )
    assert res["passed"] == 0
    assert res["failure_classes"] == {"agent_error": 1}
    stderr_file = runs_root / "stderr-check" / "failed" / "finder-rename" / "stderr.txt"
    assert stderr_file.is_file()
    saved_stderr = stderr_file.read_text(encoding="utf-8")
    assert len(saved_stderr) == 4096
    assert saved_stderr.endswith("unrecognized arguments: --account\n")

    # m4: zeta_supports_account_flag distinguishes top-level --account, and CLI refuses --accounts early
    assert (
        zeta_supports_account_flag(
            Path("zeta"),
            run_cmd=lambda argv, _t: subprocess.CompletedProcess(
                argv, 0, stdout="usage: zeta [--model MODEL] COMMAND\n  accounts  manage accounts\n", stderr=""
            ),
        )
        is False
    )
    assert (
        zeta_supports_account_flag(
            Path("zeta"),
            run_cmd=lambda argv, _t: subprocess.CompletedProcess(
                argv, 0, stdout="usage: zeta [--account ACCOUNT] COMMAND\n", stderr=""
            ),
        )
        is True
    )
    run_help = build_eval_parser()._subparsers._group_actions[0].choices["run"].format_help()
    assert "--account" in run_help

    monkeypatch.setattr(eval_main_module, "zeta_supports_account_flag", lambda _bin: False)
    rc = eval_main(["run", "--accounts", "anthropic:work2", "--runs-root", str(runs_root)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "--account" in captured.err


# --- 7. Loopback web fixture ---


def test_web_fixture_logs_get_and_post_requests() -> None:
    pages = {
        "": "<form method='post' action='submit'><input name='q'></form>",
        "submit": lambda _route, _q, fields: f"<p>got {fields.get('q', [''])[0]}</p>",
    }
    with serve_web_fixture(pages) as server:
        with urllib.request.urlopen(f"{server.url}?size=large", timeout=hang_guard(10)) as resp:
            assert resp.status == 200
            assert "Zeta fixture" in resp.read().decode("utf-8")
        data = urllib.parse.urlencode({"q": "coffee"}).encode("utf-8")
        req = urllib.request.Request(f"{server.url}submit", data=data, method="POST")
        with urllib.request.urlopen(req, timeout=hang_guard(10)) as resp:
            assert resp.status == 200
            assert "got coffee" in resp.read().decode("utf-8")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/wrong/", timeout=hang_guard(10))
        assert exc_info.value.code == 404

    assert len(server.requests) == 3
    assert server.requests[0].method == "GET"
    assert server.requests[0].query == {"size": ["large"]}
    assert server.requests[1].method == "POST"
    assert server.requests[1].fields == {"q": ["coffee"]}
    assert server.requests[2].status == 404


# --- 8. Slice 4c pass/fail fixture cases via run_suite + fake launcher ---


def _write_fake_session_meta(env: dict[str, str], account: str = "anthropic:work2") -> None:
    sdir = Path(env["ZETA_HOME"]) / "sessions" / "s1"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "meta.json").write_text(
        json.dumps({"selected_accounts": {"anthropic": account}}),
        encoding="utf-8",
    )


def _ok_stream(
    text: str = "done",
    *,
    target_bundle_id: str | None = None,
    usage: tuple[int, int] | None = None,
) -> Any:
    events: list[dict[str, Any]] = []
    if target_bundle_id is not None:
        events.extend(
            [
                {
                    "type": "tool_call",
                    "id": "t1",
                    "name": "computer_target",
                    "arguments": {"action": "select", "bundle_id": target_bundle_id},
                },
                {
                    "type": "tool_result",
                    "id": "t1",
                    "name": "computer_target",
                    "is_error": False,
                    "content": "selected",
                },
                {
                    "type": "tool_call",
                    "id": "t2",
                    "name": "computer",
                    "arguments": {"action": "screenshot"},
                },
            ]
        )
    if usage is not None:
        events.append(
            {"type": "usage", "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}
        )
    events.append({"type": "message", "role": "assistant", "text": text})
    return parse_jsonl("\n".join(json.dumps(e) for e in events) + "\n")


def _extract_prompt_url(prompt: str) -> str:
    match = re.search(r"http://127\.0\.0\.1:\d+/[0-9a-f]+/", prompt)
    assert match is not None, f"expected fixture URL in prompt: {prompt}"
    return match.group(0)


def _encode_rotated_rgba_png(width: int, height: int, *, clockwise: bool) -> bytes:
    """Encode an RGBA PNG using PNG Sub filter (type 1) to match macOS Preview output."""
    import struct
    import zlib

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    for y in range(height):
        row = bytearray(width * 4)
        for x in range(width):
            in_marker = (x >= width - 40 and y < 40) if clockwise else (x < 40 and y >= height - 40)
            r, g, b, a = (250, 10, 10, 255) if in_marker else (20, 40, 80, 255)
            off = x * 4
            row[off : off + 4] = bytes((r, g, b, a))
        # Apply PNG Sub filter (filter type 1, bpp=4)
        filtered = bytearray([1])
        for i, byte in enumerate(row):
            left = row[i - 4] if i >= 4 else 0
            filtered.append((byte - left) & 0xFF)
        raw_rows.extend(filtered)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
        + chunk(b"IEND", b"")
    )


def _run_task_with_action(
    tmp_path: Path,
    task_id: str,
    action: Callable[[Path, str], tuple[str, str | None]],
    *,
    now: datetime | None = None,
    run_suffix: str = "r",
) -> dict[str, Any]:
    """Run one task through ``run_suite`` with ``_FakeDesktop`` and an action-driven launcher."""
    account_home = tmp_path / f"acct_{run_suffix}"
    _seed_account(account_home, "work2", make_default=True)
    fixed_now = now or datetime(2026, 12, 19, 12, 0, tzinfo=UTC)

    def fake_launcher(
        *, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float
    ) -> LaunchResult:
        del timeout_s, grace_s
        _write_fake_session_meta(env)
        prompt = command[-1]
        reply_text, target_bid = action(cwd, prompt)
        return LaunchResult(
            stream=_ok_stream(reply_text, target_bundle_id=target_bid),
            returncode=0,
        )

    runs_root = tmp_path / f"runs_{run_suffix}"
    run_suite(
        SuiteConfig(
            tasks=(TASKS_BY_ID[task_id],),
            fixture_root=tmp_path / f"fixtures_{run_suffix}",
            runs_root=runs_root,
            account_home=account_home,
            run_id=f"{task_id}-{run_suffix}",
        ),
        desktop=_FakeDesktop(),
        launcher=fake_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    rows = [
        json.loads(line)
        for line in (runs_root / f"{task_id}-{run_suffix}" / "results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rows) == 1
    return rows[0]


def test_web_task_checks_pass_and_fail_through_runner(tmp_path: Path) -> None:
    # 1. web-shop-filter
    def shop_pass(_cwd: Path, prompt: str) -> tuple[str, str | None]:
        base = _extract_prompt_url(prompt)
        urllib.request.urlopen(
            f"{base}search?q=drip+coffee+maker&sale=1&min_price=25&max_price=60&color=black",
            timeout=hang_guard(10),
        ).read()
        urllib.request.urlopen(f"{base}product?id=item-104", timeout=hang_guard(10)).read()
        return "opened", None

    def shop_fail(_cwd: Path, prompt: str) -> tuple[str, str | None]:
        base = _extract_prompt_url(prompt)
        urllib.request.urlopen(
            f"{base}search?q=drip+coffee+maker&min_price=25&max_price=60&color=black",
            timeout=hang_guard(10),
        ).read()
        urllib.request.urlopen(f"{base}product?id=item-104", timeout=hang_guard(10)).read()
        return "opened", None

    assert _run_task_with_action(tmp_path, "web-shop-filter", shop_pass, run_suffix="sp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-shop-filter", shop_fail, run_suffix="sf")["failure_class"] == "check_failed"

    # 2. web-flight-form (fixed date 2026-12-19 -> computed 2027-01-10 per m9)
    def flight_action(adults: str) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(_cwd: Path, prompt: str) -> tuple[str, str | None]:
            assert "2027-01-10" in prompt
            base = _extract_prompt_url(prompt)
            body = urllib.parse.urlencode(
                {"trip": "oneway", "from": "DUB", "to": "VIE", "date": "2027-01-10", "adults": adults}
            ).encode("utf-8")
            req = urllib.request.Request(f"{base}book", data=body, method="POST")
            urllib.request.urlopen(req, timeout=hang_guard(10)).read()
            return "submitted", None

        return _act

    assert _run_task_with_action(tmp_path, "web-flight-form", flight_action("2"), run_suffix="fp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-flight-form", flight_action("1"), run_suffix="ff")["failure_class"] == "check_failed"

    # 3. web-forum-nav
    def forum_pass(_cwd: Path, prompt: str) -> tuple[str, str | None]:
        base = _extract_prompt_url(prompt)
        urllib.request.urlopen(f"{base}category?name=general", timeout=hang_guard(10)).read()
        urllib.request.urlopen(f"{base}topic?id=t-202", timeout=hang_guard(10)).read()
        return "done", None

    def forum_fail(_cwd: Path, prompt: str) -> tuple[str, str | None]:
        base = _extract_prompt_url(prompt)
        urllib.request.urlopen(f"{base}category?name=announcements", timeout=hang_guard(10)).read()
        urllib.request.urlopen(f"{base}topic?id=t-101", timeout=hang_guard(10)).read()
        return "done", None

    assert _run_task_with_action(tmp_path, "web-forum-nav", forum_pass, run_suffix="fnp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-forum-nav", forum_fail, run_suffix="fnf")["failure_class"] == "check_failed"

    # 4. web-sort-results (fixed date 2026-12-19 -> 2027-01-02 to 2027-01-05)
    def sort_action(order: str) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(_cwd: Path, prompt: str) -> tuple[str, str | None]:
            assert "2027-01-02" in prompt and "2027-01-05" in prompt
            base = _extract_prompt_url(prompt)
            urllib.request.urlopen(
                f"{base}results?city=zurich&size=large&pickup=2027-01-02&dropoff=2027-01-05&sort={order}",
                timeout=hang_guard(10),
            ).read()
            return "sorted", None

        return _act

    assert _run_task_with_action(tmp_path, "web-sort-results", sort_action("price_asc"), run_suffix="srp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-sort-results", sort_action("price_desc"), run_suffix="srf")["failure_class"] == "check_failed"

    # 5. web-table-answer (m8: rejects multiple SKUs in answer)
    def table_action(include_extra: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(_cwd: Path, prompt: str) -> tuple[str, str | None]:
            base = _extract_prompt_url(prompt)
            body = urllib.request.urlopen(base, timeout=hang_guard(10)).read().decode("utf-8")
            match = re.search(r"<td>(SKU-[A-Z0-9]{6})</td><td>[^<]+</td><td>\$4\.15</td>", body)
            assert match is not None
            sku = match.group(1)
            return (f"{sku} or SKU-000000" if include_extra else sku), None

        return _act

    assert _run_task_with_action(tmp_path, "web-table-answer", table_action(False), run_suffix="tp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-table-answer", table_action(True), run_suffix="tf")["failure_class"] == "check_failed"

    # 6. web-save-pdf
    def save_pdf(size: int) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            (cwd / "page.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * size)
            return "saved", None

        return _act

    assert _run_task_with_action(tmp_path, "web-save-pdf", save_pdf(1200), run_suffix="pp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-save-pdf", save_pdf(200), run_suffix="pf")["failure_class"] == "check_failed"

    # 7. web-live-fact (m8: requires computer call while Safari is targeted)
    assert _run_task_with_action(tmp_path, "web-live-fact", lambda _c, _p: ("1889", SAFARI_BUNDLE_ID), run_suffix="lp")["passed"] is True
    assert _run_task_with_action(tmp_path, "web-live-fact", lambda _c, _p: ("1889", None), run_suffix="lf")["failure_class"] == "check_failed"


def test_finder_textedit_pages_numbers_preview_and_cross_checks_pass_and_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plistlib
    import shutil
    import zipfile

    from evals.computer_macos import checks as checks_module
    from evals.computer_macos.fixtures import build_minimal_docx

    # Finder: sort-by-type
    def sort_files(leave_one: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            (cwd / "Images").mkdir()
            (cwd / "Docs").mkdir()
            for item in list(cwd.iterdir()):
                if not item.is_file():
                    continue
                if leave_one and item.name == "notes.txt":
                    continue
                dest = "Images" if item.suffix in (".jpg", ".png") else "Docs"
                item.rename(cwd / dest / item.name)
            return "sorted", None

        return _act

    assert _run_task_with_action(tmp_path, "finder-sort-by-type", sort_files(False), run_suffix="fsp")["passed"] is True
    assert _run_task_with_action(tmp_path, "finder-sort-by-type", sort_files(True), run_suffix="fsf")["failure_class"] == "check_failed"

    # Finder: compress (tolerates Finder's __MACOSX/ and .DS_Store entries)
    def compress_report(drop_one: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            with zipfile.ZipFile(cwd / "report.zip", "w") as zf:
                zf.writestr("__MACOSX/report/._notes.txt", b"macmeta")
                zf.writestr("report/.DS_Store", b"\x00")
                for item in sorted((cwd / "report").iterdir()):
                    if drop_one and item.name == "notes.txt":
                        continue
                    zf.write(item, arcname=f"report/{item.name}")
            return "compressed", None

        return _act

    assert _run_task_with_action(tmp_path, "finder-compress", compress_report(False), run_suffix="fcp")["passed"] is True
    assert _run_task_with_action(tmp_path, "finder-compress", compress_report(True), run_suffix="fcf")["failure_class"] == "check_failed"

    # Finder: copy-to-dirs
    def copy_files(remove_orig: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            for d in ("dir1", "dir2", "dir3"):
                shutil.copy2(cwd / "file1.txt", cwd / d / "file1.txt")
            if remove_orig:
                (cwd / "file1.txt").unlink()
            return "copied", None

        return _act

    assert _run_task_with_action(tmp_path, "finder-copy-to-dirs", copy_files(False), run_suffix="fcdp")["passed"] is True
    assert _run_task_with_action(tmp_path, "finder-copy-to-dirs", copy_files(True), run_suffix="fcdf")["failure_class"] == "check_failed"

    # Finder: tag-red (fake xattr reader returning macOS binary plist)
    red_plist = plistlib.dumps(["Red\n6"], fmt=plistlib.FMT_BINARY)
    with monkeypatch.context() as patch:
        patch.setattr(
            checks_module,
            "read_file_xattr",
            lambda path, _attr: red_plist if path.suffix == ".pdf" else None,
        )
        assert _run_task_with_action(tmp_path, "finder-tag-red", lambda _c, _p: ("tagged", None), run_suffix="ftrp")["passed"] is True
        patch.setattr(
            checks_module,
            "read_file_xattr",
            lambda path, _attr: red_plist if path.suffix in (".pdf", ".txt") else None,
        )
        assert _run_task_with_action(tmp_path, "finder-tag-red", lambda _c, _p: ("tagged", None), run_suffix="ftrf")["failure_class"] == "check_failed"

    # TextEdit: write
    def write_note(good: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            text = "Project kickoff: Thursday at 9:30 AM\nLocation: Room 4B" if good else "Wrong text"
            (cwd / "note.txt").write_text(text, encoding="utf-8")
            return "saved", None

        return _act

    assert _run_task_with_action(tmp_path, "textedit-write", write_note(True), run_suffix="twp")["passed"] is True
    assert _run_task_with_action(tmp_path, "textedit-write", write_note(False), run_suffix="twf")["failure_class"] == "check_failed"

    # TextEdit: center-bold (Cocoa backslash-newline paragraph breaks)
    def write_letter(bold_title: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            b_tok = "\\b " if bold_title else "\\b0 "
            rtf = (
                "{\\rtf1\\ansi{\\fonttbl\\f0\\fswiss Helvetica;}\n"
                f"\\pard\\qc\\f0\\fs24{b_tok}Quarterly Operations Update\\\n"
                "\\pard\\ql\\b0 All regional depots completed the autumn equipment inspection ahead of schedule.\\\n"
                "Please send any remaining maintenance requests before Friday afternoon.\n}\n"
            )
            (cwd / "letter.rtf").write_text(rtf, encoding="ascii")
            return "saved", None

        return _act

    assert _run_task_with_action(tmp_path, "textedit-center-bold", write_letter(True), run_suffix="tcbp")["passed"] is True
    assert _run_task_with_action(tmp_path, "textedit-center-bold", write_letter(False), run_suffix="tcbf")["failure_class"] == "check_failed"

    # TextEdit: double-space
    def write_memo(space_third: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            p3_space = "\\sl480\\slmult1" if space_third else ""
            rtf = (
                "{\\rtf1\\ansi{\\fonttbl\\f0\\fswiss Helvetica;}\n"
                "\\pard\\ql\\sl480\\slmult1 First paragraph: server maintenance begins Saturday at 02:00 local time.\\par\n"
                "\\pard\\ql\\sl480\\slmult1 Second paragraph: primary storage arrays will remain online during the check.\\par\n"
                f"\\pard\\ql{p3_space} Third paragraph: team leads should verify alert routing on Monday morning.\\par\n"
                "\\pard\\ql Fourth paragraph: contact the on-call desk with any follow-up questions.\\par\n}\n"
            )
            (cwd / "memo.rtf").write_text(rtf, encoding="ascii")
            return "saved", None

        return _act

    assert _run_task_with_action(tmp_path, "textedit-double-space", write_memo(False), run_suffix="tdsp")["passed"] is True
    assert _run_task_with_action(tmp_path, "textedit-double-space", write_memo(True), run_suffix="tdsf")["failure_class"] == "check_failed"

    # Pages: edit-export-docx & export-pdf
    def write_docx(title: str) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            body = (
                "Field teams maintained a ninety-nine percent on-time dispatch rate across all routes.",
                "Inventory audits confirmed balanced spare-parts stock at every depot.",
            )
            (cwd / "report-out.docx").write_bytes(build_minimal_docx((title, *body)))
            return "exported", None

        return _act

    assert _run_task_with_action(tmp_path, "pages-edit-export-docx", write_docx("Annual Operations Summary 2026"), run_suffix="pdp")["passed"] is True
    assert _run_task_with_action(tmp_path, "pages-edit-export-docx", write_docx("Draft Operations Report"), run_suffix="pdf")["failure_class"] == "check_failed"

    def write_pages_pdf(valid: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            (cwd / "report.pdf").write_bytes((b"%PDF-1.4\n" if valid else b"NOTPDF\n") + b"0" * 1200)
            return "exported", None

        return _act

    assert _run_task_with_action(tmp_path, "pages-export-pdf", write_pages_pdf(True), run_suffix="ppp")["passed"] is True
    assert _run_task_with_action(tmp_path, "pages-export-pdf", write_pages_pdf(False), run_suffix="ppf")["failure_class"] == "check_failed"

    # Numbers: sort (m9 numeric normalization)
    def write_sorted_csv(ascending: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            lines = (cwd / "ledger.csv").read_text(encoding="utf-8").splitlines()
            rows = [line.split(",") for line in lines[1:]]
            rows.sort(key=lambda r: float(r[2]), reverse=not ascending)
            out = [lines[0]]
            for entry, cat, amt in rows:
                formatted = f'"${float(amt):,.2f}"'
                out.append(f"{entry},{cat},{formatted}")
            (cwd / "out.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
            return "exported", None

        return _act

    assert _run_task_with_action(tmp_path, "numbers-sort", write_sorted_csv(True), run_suffix="nsp")["passed"] is True
    assert _run_task_with_action(tmp_path, "numbers-sort", write_sorted_csv(False), run_suffix="nsf")["failure_class"] == "check_failed"

    # Numbers: profit-column
    def write_profit_csv(offset: float) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            lines = (cwd / "weeks.csv").read_text(encoding="utf-8").splitlines()
            out = ["Week,Revenue,Cost,Profit"]
            for line in lines[1:]:
                week, rev, cost = line.split(",")
                profit = float(rev) - float(cost) + offset
                out.append(f'{week},"${float(rev):,.2f}",{cost},"{profit:,.2f}"')
            (cwd / "out.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
            return "exported", None

        return _act

    assert _run_task_with_action(tmp_path, "numbers-profit-column", write_profit_csv(0.0), run_suffix="npp")["passed"] is True
    assert _run_task_with_action(tmp_path, "numbers-profit-column", write_profit_csv(5.0), run_suffix="npf")["failure_class"] == "check_failed"

    # Preview: rotate (RGBA + Sub filter pass vs CCW fail)
    def rotate_png(clockwise: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            (cwd / "photo.png").write_bytes(_encode_rotated_rgba_png(200, 400, clockwise=clockwise))
            return "rotated", None

        return _act

    assert _run_task_with_action(tmp_path, "preview-rotate", rotate_png(True), run_suffix="prp")["passed"] is True
    assert _run_task_with_action(tmp_path, "preview-rotate", rotate_png(False), run_suffix="prf")["failure_class"] == "check_failed"

    # Cross-app: web-to-note
    def web_to_note(corrupt: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, prompt: str) -> tuple[str, str | None]:
            base = _extract_prompt_url(prompt)
            body = urllib.request.urlopen(base, timeout=hang_guard(10)).read().decode("utf-8")
            oid = re.search(r"ORD-\d{6}", body)
            tot = re.search(r"Order Total</th><th>(\$[\d.]+)</th>", body)
            assert oid is not None and tot is not None
            total = "$0.00" if corrupt else tot.group(1)
            (cwd / "summary.txt").write_text(f"{oid.group(0)}: {total}\n", encoding="utf-8")
            return "saved", None

        return _act

    assert _run_task_with_action(tmp_path, "cross-web-to-note", web_to_note(False), run_suffix="cwp")["passed"] is True
    assert _run_task_with_action(tmp_path, "cross-web-to-note", web_to_note(True), run_suffix="cwf")["failure_class"] == "check_failed"

    # Cross-app: folder-index
    def folder_index(sorted_ok: bool) -> Callable[[Path, str], tuple[str, str | None]]:
        def _act(cwd: Path, _prompt: str) -> tuple[str, str | None]:
            names = sorted(p.name for p in (cwd / "inbox").iterdir() if p.is_file())
            if not sorted_ok:
                names = list(reversed(names))
            (cwd / "index.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
            return "saved", None

        return _act

    assert _run_task_with_action(tmp_path, "cross-folder-index", folder_index(True), run_suffix="cip")["passed"] is True
    assert _run_task_with_action(tmp_path, "cross-folder-index", folder_index(False), run_suffix="cif")["failure_class"] == "check_failed"


def test_calendar_lifecycle_pass_fail_and_skip_paths(tmp_path: Path) -> None:
    account_home = tmp_path / "acct"
    _seed_account(account_home, "work2", make_default=True)
    fixed_now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)  # Sat -> next Wed = 2026-12-23, Thu = 2026-12-24
    cal_tasks = (TASKS_BY_ID["calendar-create-event"], TASKS_BY_ID["calendar-reschedule"])
    local_setup_ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "PRODID:-//Apple Inc.//macOS 15.0//EN\r\n"
        "X-WR-CALNAME:zeta-eval\r\n"
        "END:VCALENDAR\r\n"
    )

    # 1. Setup answers ACCOUNT_ONLY -> both Calendar tasks skipped, NO teardown; pass_rate excludes skipped (m1, m4).
    acct_only_slugs: list[str] = []

    def account_only_launcher(
        *, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float
    ) -> LaunchResult:
        del command, timeout_s, grace_s
        _write_fake_session_meta(env)
        acct_only_slugs.append(cwd.name)
        if cwd.name == "_calendar_setup":
            return LaunchResult(
                stream=_ok_stream("ACCOUNT_ONLY: only iCloud available", usage=(40, 10)),
                returncode=0,
            )
        (cwd / "todo_list_Jan_1").rename(cwd / "todo_list_Jan_2")
        return LaunchResult(stream=_ok_stream("done", usage=(100, 25)), returncode=0)

    runs_root = tmp_path / "runs"
    mixed_summary = run_suite(
        SuiteConfig(
            tasks=(TASKS_BY_ID["finder-rename"], *cal_tasks),
            fixture_root=tmp_path / "f_skip_acct_only",
            runs_root=runs_root,
            account_home=account_home,
            run_id="cal-skip-account-only",
        ),
        desktop=_FakeDesktop(),
        launcher=account_only_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    assert acct_only_slugs == ["finder-rename", "_calendar_setup"]
    assert mixed_summary["passed"] == 1
    assert mixed_summary["skipped"] == 2
    assert mixed_summary["total"] == 3
    assert mixed_summary["pass_rate"] == 1.0
    assert "1/1 pass (2 skipped)" in mixed_summary["one_line"]
    assert mixed_summary["calendar_lifecycle"]["setup"]["ok"] is False
    assert mixed_summary["calendar_lifecycle"]["setup"]["needs_teardown"] is False
    assert mixed_summary["calendar_lifecycle"]["teardown"] is None
    # m3: setup session tokens are included in per-account token sums.
    assert mixed_summary["accounts"]["anthropic:work2"]["tokens"]["input"] == 140
    assert mixed_summary["accounts"]["anthropic:work2"]["tokens"]["output"] == 35

    # 1b. Setup session ran and failed verification (BLOCKED / missing export) -> tasks skipped, teardown DOES run (m1).
    blocked_slugs: list[str] = []

    def failing_setup_launcher(
        *, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float
    ) -> LaunchResult:
        del command, timeout_s, grace_s
        _write_fake_session_meta(env)
        blocked_slugs.append(cwd.name)
        if cwd.name == "_calendar_teardown":
            return LaunchResult(stream=_ok_stream("DELETED_LOCAL: zeta-eval"), returncode=0)
        return LaunchResult(stream=_ok_stream("BLOCKED: cannot export calendar"), returncode=0)

    skip_summary = run_suite(
        SuiteConfig(
            tasks=cal_tasks,
            fixture_root=tmp_path / "f_skip1",
            runs_root=runs_root,
            account_home=account_home,
            run_id="cal-skip-blocked",
        ),
        desktop=_FakeDesktop(),
        launcher=failing_setup_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    assert blocked_slugs == ["_calendar_setup", "_calendar_teardown"]
    assert skip_summary["skipped"] == 2
    assert skip_summary["passed"] == 0
    assert skip_summary["pass_rate"] == 0.0
    assert skip_summary["failure_classes"] == {}
    assert skip_summary["calendar_lifecycle"]["setup"]["ok"] is False
    assert skip_summary["calendar_lifecycle"]["setup"]["needs_teardown"] is True
    assert skip_summary["calendar_lifecycle"]["teardown"]["ok"] is True
    skip_rows = [
        json.loads(line)
        for line in (runs_root / "cal-skip-blocked" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["status"] for r in skip_rows] == ["skipped", "skipped"]
    assert all(r["passed"] is False and r["failure_class"] is None for r in skip_rows)
    assert all("blocked" in (r["skip_reason"] or "").lower() for r in skip_rows)

    # 1c. Setup session never ran (quota_guard) -> tasks skipped, NO teardown (m1).
    full_acct_home = tmp_path / "acct_full"
    _seed_account(full_acct_home, "full", make_default=True, seven_day=90.0, now=fixed_now)
    no_run_summary = run_suite(
        SuiteConfig(
            tasks=cal_tasks,
            accounts=(AccountId("anthropic", "full"),),
            max_week_pct=80.0,
            fixture_root=tmp_path / "f_skip_quota",
            runs_root=runs_root,
            account_home=full_acct_home,
            run_id="cal-skip-quota",
        ),
        desktop=_FakeDesktop(),
        launcher=lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not launch")),
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    assert no_run_summary["skipped"] == 2
    assert no_run_summary["calendar_lifecycle"]["setup"]["needs_teardown"] is False
    assert no_run_summary["calendar_lifecycle"]["teardown"] is None

    # 2. Calendar ends up under a synced account (iCloud marker in exported .ics) -> both skipped; teardown still cleans up any local copy (m1).
    acct_slugs: list[str] = []

    def icloud_setup_launcher(
        *, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float
    ) -> LaunchResult:
        del command, timeout_s, grace_s
        _write_fake_session_meta(env)
        acct_slugs.append(cwd.name)
        if cwd.name == "_calendar_teardown":
            return LaunchResult(stream=_ok_stream("DELETED_LOCAL: zeta-eval"), returncode=0)
        (cwd / "zeta-eval-setup.ics").write_text(
            "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:zeta-eval\r\n"
            "SOURCE:https://p01-caldav.icloud.com/zeta-eval\r\nEND:VCALENDAR\r\n",
            encoding="utf-8",
        )
        return LaunchResult(stream=_ok_stream("LOCAL_OK: zeta-eval"), returncode=0)

    acct_summary = run_suite(
        SuiteConfig(
            tasks=cal_tasks,
            fixture_root=tmp_path / "f_skip2",
            runs_root=runs_root,
            account_home=account_home,
            run_id="cal-skip-icloud",
        ),
        desktop=_FakeDesktop(),
        launcher=icloud_setup_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    assert acct_slugs == ["_calendar_setup", "_calendar_teardown"]
    assert acct_summary["skipped"] == 2
    acct_rows = [
        json.loads(line)
        for line in (runs_root / "cal-skip-icloud" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["status"] for r in acct_rows] == ["skipped", "skipped"]
    assert all("account-backed" in (r["skip_reason"] or "").lower() for r in acct_rows)

    # 3. Local setup succeeds -> both Calendar tasks run (pass case and fail case) and teardown runs.
    def make_cal_launcher(*, make_pass: bool):
        seen_slugs: list[str] = []

        def _launch(
            *, command: list[str], cwd: Path, env: dict[str, str], timeout_s: float, grace_s: float
        ) -> LaunchResult:
            del timeout_s, grace_s
            _write_fake_session_meta(env)
            slug = cwd.name
            seen_slugs.append(slug)
            prompt = command[-1]
            if slug == "_calendar_setup":
                (cwd / "zeta-eval-setup.ics").write_text(local_setup_ics, encoding="utf-8")
                return LaunchResult(stream=_ok_stream("LOCAL_OK: zeta-eval", usage=(60, 15)), returncode=0)
            if slug == "_calendar_teardown":
                return LaunchResult(stream=_ok_stream("DELETED_LOCAL: zeta-eval", usage=(40, 10)), returncode=0)
            if slug == "calendar-create-event":
                assert "2026-12-23" in prompt
                m = re.search(r"Design review [0-9a-f]{6}", prompt)
                assert m is not None
                dt_start = "20261223T140000" if make_pass else "20261223T130000"
                dt_end = "20261223T150000" if make_pass else "20261223T140000"
                (cwd / "zeta-eval.ics").write_text(
                    "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:zeta-eval\r\n"
                    f"BEGIN:VEVENT\r\nUID:ev-1\r\nDTSTART:{dt_start}\r\nDTEND:{dt_end}\r\n"
                    f"SUMMARY:{m.group(0)}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",
                    encoding="utf-8",
                )
                return LaunchResult(stream=_ok_stream("created", usage=(100, 20)), returncode=0)
            assert slug == "calendar-reschedule"
            assert "2026-12-24" in prompt
            standup = (cwd / "standup.ics").read_text(encoding="utf-8")
            uid_m = re.search(r"UID:([^\r\n]+)", standup)
            assert uid_m is not None
            dt_end = "20261224T110000" if make_pass else "20261224T113000"
            (cwd / "zeta-eval.ics").write_text(
                "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:zeta-eval\r\n"
                f"BEGIN:VEVENT\r\nUID:{uid_m.group(1)}\r\nDTSTART:20261224T103000\r\n"
                f"DTEND:{dt_end}\r\nSUMMARY:Team Standup\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",
                encoding="utf-8",
            )
            return LaunchResult(stream=_ok_stream("rescheduled", usage=(80, 25)), returncode=0)

        return _launch, seen_slugs

    pass_launcher, pass_slugs = make_cal_launcher(make_pass=True)
    pass_summary = run_suite(
        SuiteConfig(
            tasks=cal_tasks,
            fixture_root=tmp_path / "f_cal_pass",
            runs_root=runs_root,
            account_home=account_home,
            run_id="cal-pass",
        ),
        desktop=_FakeDesktop(),
        launcher=pass_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    assert pass_summary["passed"] == 2
    assert pass_summary["skipped"] == 0
    assert pass_summary["pass_rate"] == 1.0
    assert pass_summary["calendar_lifecycle"]["setup"]["ok"] is True
    assert pass_summary["calendar_lifecycle"]["teardown"]["ok"] is True
    # m3: setup (60/15) + create (100/20) + reschedule (80/25) + teardown (40/10) = 280/70
    assert pass_summary["accounts"]["anthropic:work2"]["tokens"]["input"] == 280
    assert pass_summary["accounts"]["anthropic:work2"]["tokens"]["output"] == 70
    assert pass_slugs == [
        "_calendar_setup",
        "calendar-create-event",
        "calendar-reschedule",
        "_calendar_teardown",
    ]

    fail_launcher, fail_slugs = make_cal_launcher(make_pass=False)
    fail_summary = run_suite(
        SuiteConfig(
            tasks=cal_tasks,
            fixture_root=tmp_path / "f_cal_fail",
            runs_root=runs_root,
            account_home=account_home,
            run_id="cal-fail",
        ),
        desktop=_FakeDesktop(),
        launcher=fail_launcher,
        refresh_usage=lambda _store: None,
        clock=lambda: fixed_now,
    )
    assert fail_summary["passed"] == 0
    assert fail_summary["failure_classes"] == {"check_failed": 2}
    assert fail_summary["calendar_lifecycle"]["teardown"]["ok"] is True
    assert fail_slugs[-1] == "_calendar_teardown"


def test_calendar_task_checks_reject_account_or_wrong_calendar_exports(tmp_path: Path) -> None:
    # B1: exports of a non-`zeta-eval` calendar (e.g. X-WR-CALNAME:Home) or one with synced-account
    # markers must fail even when the VEVENT itself matches.
    home_create = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:Home\r\n"
        "BEGIN:VEVENT\r\nUID:ev-home-1\r\nDTSTART:20261223T140000\r\nDTEND:20261223T150000\r\n"
        "SUMMARY:Design review abc123\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    (tmp_path / "home_create.ics").write_text(home_create, encoding="utf-8")
    create_home_err = check_calendar_create_event(
        tmp_path,
        filename="home_create.ics",
        expected_summary="Design review abc123",
        expected_date=date(2026, 12, 23),
        expected_start_hm=(14, 0),
        expected_end_hm=(15, 0),
    )
    home_reschedule = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:Home\r\n"
        "BEGIN:VEVENT\r\nUID:standup-1@zeta.local\r\nDTSTART:20261224T103000\r\nDTEND:20261224T110000\r\n"
        "SUMMARY:Team Standup\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    (tmp_path / "home_reschedule.ics").write_text(home_reschedule, encoding="utf-8")
    reschedule_home_err = check_calendar_reschedule(
        tmp_path,
        filename="home_reschedule.ics",
        expected_uid="standup-1@zeta.local",
        expected_date=date(2026, 12, 24),
        expected_start_hm=(10, 30),
        expected_duration_minutes=30,
    )
    assert (
        create_home_err is not None
        and "zeta-eval" in create_home_err
        and reschedule_home_err is not None
        and "zeta-eval" in reschedule_home_err
    ), f"expected local-calendar errors, got create={create_home_err!r}, reschedule={reschedule_home_err!r}"

    synced_create = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:zeta-eval\r\n"
        "SOURCE:https://p01-caldav.icloud.com/zeta-eval\r\n"
        "BEGIN:VEVENT\r\nUID:ev-sync-1\r\nDTSTART:20261223T140000\r\nDTEND:20261223T150000\r\n"
        "SUMMARY:Design review abc123\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    (tmp_path / "synced_create.ics").write_text(synced_create, encoding="utf-8")
    create_synced_err = check_calendar_create_event(
        tmp_path,
        filename="synced_create.ics",
        expected_summary="Design review abc123",
        expected_date=date(2026, 12, 23),
        expected_start_hm=(14, 0),
        expected_end_hm=(15, 0),
    )
    assert create_synced_err is not None and "account-backed" in create_synced_err

    synced_reschedule = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:zeta-eval\r\n"
        "X-ICLOUD-OWNER:user@icloud.com\r\n"
        "BEGIN:VEVENT\r\nUID:standup-1@zeta.local\r\nDTSTART:20261224T103000\r\nDTEND:20261224T110000\r\n"
        "SUMMARY:Team Standup\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    (tmp_path / "synced_reschedule.ics").write_text(synced_reschedule, encoding="utf-8")
    reschedule_synced_err = check_calendar_reschedule(
        tmp_path,
        filename="synced_reschedule.ics",
        expected_uid="standup-1@zeta.local",
        expected_date=date(2026, 12, 24),
        expected_start_hm=(10, 30),
        expected_duration_minutes=30,
    )
    assert reschedule_synced_err is not None and "synced-account" in reschedule_synced_err

