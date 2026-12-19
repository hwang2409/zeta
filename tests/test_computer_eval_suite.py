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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from evals._headless import parse_jsonl
from evals.computer_macos import __main__ as eval_main_module
from evals.computer_macos.__main__ import build_parser as build_eval_parser
from evals.computer_macos.__main__ import main as eval_main
from evals.computer_macos.checks import (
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
