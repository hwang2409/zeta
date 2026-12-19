from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

import zeta.tui.app as tui_app
from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.accounts import AccountId, AccountStore
from zeta.cli.main import _restart_argv, build_parser, main
from zeta.protocol.types import TextContent
from zeta.tui.bootstrap import create_app


def _setup_homes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    available: tuple[AccountId, ...] | None = None,
) -> tuple[Path, Path, AccountStore]:
    zeta_home = tmp_path / "zeta-home"
    acct_home = tmp_path / "account-home"
    zeta_home.mkdir(mode=0o700)
    acct_home.mkdir(mode=0o700)
    work = AccountId("anthropic", "work")
    work2 = AccountId("anthropic", "work2")
    codex_work = AccountId("codex", "work")
    all_accounts = (work, work2, codex_work)
    store = build_account_home(
        acct_home,
        all_accounts,
        available=all_accounts if available is None else available,
        defaults=(work, codex_work),
    )
    settings_path = zeta_home / "settings.toml"
    settings_path.write_text('provider = "claude"\n', encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(acct_home))
    monkeypatch.delenv("ZETA_ALLOW_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    return zeta_home, acct_home, store


def _patch_backend(
    monkeypatch: pytest.MonkeyPatch,
    seen_accounts: list[AccountId | None],
) -> None:
    def _build(
        provider: str,
        model: str | None,
        **kwargs: Any,
    ) -> tuple[FakeBackend, str]:
        del provider
        seen_accounts.append(kwargs.get("account"))
        return FakeBackend([ScriptedTurn([TextContent("ok")])]), model or "claude-sonnet-4-6"

    monkeypatch.setattr(tui_app, "build_backend", _build)


def _session_dirs(zeta_home: Path) -> list[Path]:
    sessions = zeta_home / "sessions"
    if not sessions.exists():
        return []
    return [path for path in sessions.iterdir() if path.is_dir()]


def test_headless_account_flag_pins_session_without_changing_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    zeta_home, acct_home, _store = _setup_homes(tmp_path, monkeypatch)
    accounts_before = (acct_home / "accounts.json").read_bytes()
    settings_before = (zeta_home / "settings.toml").read_bytes()
    seen_accounts: list[AccountId | None] = []
    _patch_backend(monkeypatch, seen_accounts)

    exit_code = main(
        ["--provider", "claude", "--account", "anthropic:work2", "-p", "hello"]
    )

    assert exit_code == 0
    assert "ok" in capsys.readouterr().out
    assert seen_accounts == [AccountId("anthropic", "work2")]

    session_dirs = _session_dirs(zeta_home)
    assert len(session_dirs) == 1
    meta = json.loads((session_dirs[0] / "meta.json").read_text(encoding="utf-8"))
    assert meta["selected_accounts"]["anthropic"] == "anthropic:work2"

    assert (acct_home / "accounts.json").read_bytes() == accounts_before
    assert (zeta_home / "settings.toml").read_bytes() == settings_before


def test_headless_account_flag_accepts_display_label_and_stores_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zeta_home, acct_home, store = _setup_homes(tmp_path, monkeypatch)
    store.rename(AccountId("anthropic", "work2"), "eval2")
    accounts_before = (acct_home / "accounts.json").read_bytes()
    seen_accounts: list[AccountId | None] = []
    _patch_backend(monkeypatch, seen_accounts)

    exit_code = main(
        ["--provider", "claude", "--account", "anthropic:eval2", "-p", "hello"]
    )

    assert exit_code == 0
    assert seen_accounts == [AccountId("anthropic", "work2")]
    session_dirs = _session_dirs(zeta_home)
    assert len(session_dirs) == 1
    meta = json.loads((session_dirs[0] / "meta.json").read_text(encoding="utf-8"))
    assert meta["selected_accounts"]["anthropic"] == "anthropic:work2"
    assert (acct_home / "accounts.json").read_bytes() == accounts_before


def test_headless_account_flag_works_with_no_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zeta_home, acct_home, _store = _setup_homes(tmp_path, monkeypatch)
    accounts_before = (acct_home / "accounts.json").read_bytes()
    settings_before = (zeta_home / "settings.toml").read_bytes()
    seen_accounts: list[AccountId | None] = []
    _patch_backend(monkeypatch, seen_accounts)

    exit_code = main(
        [
            "--provider",
            "claude",
            "--account",
            "anthropic:work2",
            "--no-session",
            "-p",
            "hello",
        ]
    )

    assert exit_code == 0
    assert seen_accounts == [AccountId("anthropic", "work2")]
    assert _session_dirs(zeta_home) == []
    assert (acct_home / "accounts.json").read_bytes() == accounts_before
    assert (zeta_home / "settings.toml").read_bytes() == settings_before


@pytest.mark.parametrize(
    ("argv", "expected_fragment"),
    [
        (
            ["--provider", "claude", "--account", "anthropic:missing", "-p", "hi"],
            "does not exist",
        ),
        (
            ["--provider", "claude", "--account", "not-a-ref", "-p", "hi"],
            "provider:label",
        ),
        (
            ["--provider", "codex", "--account", "anthropic:work2", "-p", "hi"],
            "does not match provider",
        ),
        (
            ["--provider", "ollama", "--account", "anthropic:work2", "-p", "hi"],
            "does not use named accounts",
        ),
        (
            ["--resume", "abcd1234", "--account", "anthropic:work2", "-p", "hi"],
            "--account cannot be used with --continue or --resume",
        ),
        (
            ["--continue", "--account", "anthropic:work2", "-p", "hi"],
            "--account cannot be used with --continue or --resume",
        ),
    ],
)
def test_account_flag_rejects_invalid_combinations_before_request_or_session_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected_fragment: str,
) -> None:
    zeta_home, _acct_home, _store = _setup_homes(tmp_path, monkeypatch)
    seen_accounts: list[AccountId | None] = []
    _patch_backend(monkeypatch, seen_accounts)

    exit_code = main(argv)

    assert exit_code != 0
    assert expected_fragment in capsys.readouterr().err
    assert seen_accounts == []
    assert _session_dirs(zeta_home) == []


def test_account_flag_rejects_unavailable_account_without_leaving_session_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    zeta_home, _acct_home, _store = _setup_homes(
        tmp_path,
        monkeypatch,
        available=(AccountId("anthropic", "work"),),
    )
    seen_accounts: list[AccountId | None] = []
    _patch_backend(monkeypatch, seen_accounts)

    exit_code = main(
        ["--provider", "claude", "--account", "anthropic:work2", "-p", "hi"]
    )

    assert exit_code != 0
    assert "unavailable" in capsys.readouterr().err
    assert seen_accounts == []
    assert _session_dirs(zeta_home) == []


def test_account_flag_uses_distinct_dest_and_strips_on_restart() -> None:
    parser = build_parser()
    launch_args = parser.parse_args(["--account", "anthropic:work2"])
    assert launch_args.launch_account == "anthropic:work2"
    assert not hasattr(launch_args, "account")

    login_args = parser.parse_args(["login", "anthropic", "--account", "work2"])
    assert login_args.account == "work2"
    assert login_args.launch_account is None

    restarted = _restart_argv(
        "zeta",
        ["--provider", "claude", "--account", "anthropic:work2", "--verbose"],
        "sess1234",
    )
    assert restarted == ["zeta", "--provider", "claude", "--verbose", "--resume", "sess1234"]

    restarted_eq = _restart_argv(
        "zeta",
        ["--account=anthropic:work2", "--provider", "claude"],
        "sess1234",
    )
    assert restarted_eq == ["zeta", "--provider", "claude", "--resume", "sess1234"]


def test_tui_shows_pinned_account_through_real_render_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _zeta_home, _acct_home, _store = _setup_homes(tmp_path, monkeypatch)
    seen_accounts: list[AccountId | None] = []
    _patch_backend(monkeypatch, seen_accounts)

    args = build_parser().parse_args(["--provider", "claude", "--account", "anthropic:work2"])
    app = create_app(args)

    async def _render() -> str:
        try:
            await app.slash_accounts("")
            assert app._accounts_picker is not None
            output = io.StringIO()
            Console(file=output, width=100, force_terminal=False).print(
                app._accounts_picker.render()
            )
            return output.getvalue()
        finally:
            await app.close()

    assert seen_accounts == [AccountId("anthropic", "work2")]
    rendered = asyncio.run(_render())
    work_line = next(line for line in rendered.splitlines() if "anthropic:work  " in line)
    work2_line = next(line for line in rendered.splitlines() if "anthropic:work2" in line)
    assert "★ default" in work_line
    assert "● current" not in work_line
    assert "● current" in work2_line
    assert "★ default" not in work2_line
