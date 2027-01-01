from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.account_homes import build_account_home
from tests.support.owned import hang_guard
from tests.support.server_client import request
from tests.support.sockets import short_socket_path
from zeta.accounts import AccountId, AccountStore
from zeta.oauth import OAuthTokens

pytest_plugins = ("tests.support.socket_fixtures",)

_PROCESS_TIMEOUT = hang_guard(30)


def _entrypoint() -> Path:
    path = Path(sys.executable).with_name("zeta")
    assert path.is_file(), (
        f"installed zeta entrypoint not found beside {sys.executable}"
    )
    return path


def _environment(home: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(home)
    environment.pop("ZETA_ACCOUNT_HOME", None)
    for name in tuple(environment):
        if name.startswith("ZETA_TEST_"):
            environment.pop(name)
    return environment


async def _wait_until_ready(
    process: asyncio.subprocess.Process, output: bytearray
) -> None:
    assert process.stderr is not None
    while True:
        line = await process.stderr.readline()
        output.extend(line)
        assert line, output.decode(errors="replace")
        if b"ready" in line:
            return


async def _stop_process(
    process: asyncio.subprocess.Process, output: bytearray, step: str
) -> None:
    if process.returncode is None:
        process.send_signal(signal.SIGTERM)
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), _PROCESS_TIMEOUT)
    except TimeoutError as exc:
        process.kill()
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), _PROCESS_TIMEOUT
            )
        except TimeoutError as kill_exc:
            raise AssertionError(
                f"timed out waiting for {step} after killing the process"
            ) from kill_exc
        raise AssertionError(
            f"timed out waiting for {step}: "
            f"{(output + stdout + stderr).decode(errors='replace')}"
        ) from exc
    assert process.returncode == 0, (output + stdout + stderr).decode(errors="replace")


@pytest.mark.parametrize(
    "arguments",
    [
        ("--provider", "codex"),
        ("--provider", "codex", "-p", "/status"),
    ],
    ids=("tui", "headless"),
)
def test_console_surfaces_refuse_only_the_active_missing_account(
    tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    account = AccountId("codex", "work")
    build_account_home(tmp_path, (account,), defaults=(account,))

    result = subprocess.run(
        (_entrypoint(), *arguments),
        cwd=Path.cwd(),
        env=_environment(tmp_path),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=_PROCESS_TIMEOUT,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert "codex:work (unavailable)" in result.stderr
    assert "zeta login codex --account work --replace" in result.stderr
    assert "zeta accounts default codex:work" in result.stderr


def test_console_lists_non_active_missing_accounts(
    tmp_path: Path,
) -> None:
    current = AccountId("anthropic", "current")
    missing = AccountId("codex", "missing")
    build_account_home(
        tmp_path,
        (current, missing),
        available=(current,),
        defaults=(current,),
    )
    environment = _environment(tmp_path)

    listed = subprocess.run(
        (_entrypoint(), "accounts"),
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=_PROCESS_TIMEOUT,
    )
    assert listed.returncode == 0, listed.stderr
    assert "anthropic:current" in listed.stdout
    assert "codex:missing  unavailable: credentials missing" in listed.stdout


@pytest.mark.asyncio
async def test_console_serve_refuses_a_session_with_missing_active_account(
    tmp_path: Path,
) -> None:
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        build_account_home, tmp_path, (account,), defaults=(account,)
    )
    socket_path = short_socket_path(tmp_path, "missing-active-account")
    process = await asyncio.create_subprocess_exec(
        _entrypoint(),
        "serve",
        "--provider",
        "codex",
        "--socket",
        socket_path,
        "--ws",
        "0",
        "--no-auto-memory",
        cwd=Path.cwd(),
        env=_environment(tmp_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output = bytearray()
    writer: asyncio.StreamWriter | None = None
    try:
        try:
            await asyncio.wait_for(_wait_until_ready(process, output), _PROCESS_TIMEOUT)
        except TimeoutError as exc:
            raise AssertionError(
                "timed out waiting for serve readiness: "
                f"{output.decode(errors='replace')}"
            ) from exc
        reader, writer = await asyncio.open_unix_connection(socket_path)
        await request(reader, writer, "hello", "hello", {"protocol_version": "1.1"})
        response = (
            await request(
                reader,
                writer,
                "new",
                "new_session",
                {"provider": "codex"},
            )
        )[-1]
        error = response["error"]
        assert error["code"] == -32005
        assert error["data"]["reason"] == "account_unavailable"
        assert error["data"]["accounts"][0]["account"] == "codex:work"
        assert not error["data"]["accounts"][0]["available"]
    finally:
        try:
            if writer is not None:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), _PROCESS_TIMEOUT)
        finally:
            await _stop_process(process, output, "serve shutdown")


@pytest.mark.asyncio
async def test_console_serve_starts_when_only_non_active_accounts_are_missing(
    tmp_path: Path,
) -> None:
    current = AccountId("anthropic", "current")
    missing = AccountId("codex", "missing")
    await asyncio.to_thread(
        build_account_home,
        tmp_path,
        (current, missing),
        available=(current,),
        defaults=(current,),
    )
    socket_path = short_socket_path(tmp_path, "missing-inactive-account")
    process = await asyncio.create_subprocess_exec(
        _entrypoint(),
        "serve",
        "--provider",
        "claude",
        "--socket",
        socket_path,
        "--ws",
        "0",
        "--no-auto-memory",
        cwd=Path.cwd(),
        env=_environment(tmp_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output = bytearray()
    try:
        try:
            await asyncio.wait_for(_wait_until_ready(process, output), _PROCESS_TIMEOUT)
        except TimeoutError as exc:
            raise AssertionError(
                "timed out waiting for serve readiness: "
                f"{output.decode(errors='replace')}"
            ) from exc
        assert process.returncode is None
    finally:
        await _stop_process(process, output, "serve shutdown")


def _account_files(home: Path) -> dict[str, bytes]:
    root = home / "accounts"
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _headless_start(home: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        (_entrypoint(), "--provider", "codex", "-p", "/status"),
        cwd=Path.cwd(),
        env=_environment(home),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=_PROCESS_TIMEOUT,
    )


@pytest.mark.parametrize(
    ("registry", "warning"),
    [
        (None, "accounts.json is missing but account directories exist"),
        (b"{not json\n", "accounts.json is unreadable, malformed, or conflicting"),
    ],
    ids=("missing", "broken"),
)
def test_start_without_a_loaded_registry_keeps_every_account_file(
    tmp_path: Path, registry: bytes | None, warning: str
) -> None:
    accounts = (AccountId("codex", "work"), AccountId("anthropic", "personal"))
    build_account_home(tmp_path, accounts, available=accounts, defaults=accounts)
    for account in accounts:
        usage = tmp_path / "accounts" / account.provider / account.name / "usage.json"
        usage.write_text('{"version": 1}\n')
    if registry is None:
        (tmp_path / "accounts.json").unlink()
    else:
        (tmp_path / "accounts.json").write_bytes(registry)
    before = _account_files(tmp_path)

    result = _headless_start(tmp_path)

    assert _account_files(tmp_path) == before, result.stderr
    assert result.returncode == 1
    assert warning in result.stderr
    assert result.stderr.count("accounts.json is") == 1, result.stderr
    if registry is None:
        assert not (tmp_path / "accounts.json").exists()
    else:
        assert (tmp_path / "accounts.json").read_bytes() == registry


def test_start_with_a_loaded_registry_still_sweeps_an_orphan_directory(
    tmp_path: Path,
) -> None:
    account = AccountId("codex", "work")
    build_account_home(tmp_path, (account,), available=(account,), defaults=(account,))
    orphan = tmp_path / "accounts" / "codex" / "deleted"
    orphan.mkdir(mode=0o700)
    (orphan / "oauth.json").write_text("secret")
    kept = _account_files(tmp_path)
    del kept["codex/deleted/oauth.json"]

    result = _headless_start(tmp_path)

    assert not orphan.exists(), result.stderr
    # the started session's listing refresher may record its (failed) fetch beside the login, and its turn's
    # refused login records a pool fact (pool.json); neither is a swept account file
    after = {
        name: data for name, data in _account_files(tmp_path).items()
        if not name.endswith("/models.json") and name not in ("pool.json", "pool.lock")
    }
    assert after == kept


_OLD = {"access_token": "old-access", "refresh_token": "old-refresh"}
_NEW = {"access_token": "new-access", "refresh_token": "new-refresh"}
# expiries stay in the future, so no start tries a network token refresh
_TOKEN_CHOICES = {
    # name: (legacy file, account file or None, which file migration keeps)
    "account-missing": (_NEW | {"expires_at": 9.5e9}, None, "legacy"),
    "legacy-expires-later": (_NEW | {"expires_at": 9.5e9}, _OLD | {"expires_at": 9e9}, "legacy"),
    "account-expires-later": (_OLD | {"expires_at": 9e9}, _NEW | {"expires_at": 9.5e9}, "account"),
    "tie": (_NEW | {"expires_at": 9.5e9}, _OLD | {"expires_at": 9.5e9}, "both"),
    "legacy-expiry-unreadable": (_NEW | {"expires_at": "later"}, _OLD | {"expires_at": 9e9}, "both"),
    # a missing expires_at reads as 0; on the legacy side, so no start refreshes it
    "legacy-expiry-missing": (_NEW, _OLD | {"expires_at": 9e9}, "both"),
    "account-unparseable": (_NEW | {"expires_at": 9.5e9}, "{not json", "both"),
    "both-unparseable": ("{also not json", "{not json", "both"),
    "same-tokens": (_NEW | {"expires_at": 9.5e9}, _NEW | {"expires_at": 9.5e9}, "account"),
}


@pytest.mark.parametrize("registry", [False, True], ids=("registry-missing", "registry-loaded"))
@pytest.mark.parametrize("legacy_mtime_newer", [False, True], ids=("account-mtime-newer", "legacy-mtime-newer"))
@pytest.mark.parametrize("choice", list(_TOKEN_CHOICES))
def test_migration_keeps_the_login_that_expires_later_and_never_trusts_mtime(
    tmp_path: Path, choice: str, legacy_mtime_newer: bool, registry: bool
) -> None:
    legacy_value, account_value, kept = _TOKEN_CHOICES[choice]
    account = AccountId("codex", "default")
    store = build_account_home(
        tmp_path, (account,), available=(account,) if account_value else (), defaults=(account,)
    )
    registry_bytes = store.registry.read_bytes()
    if not registry:
        store.registry.unlink()
    destination = store.credential_path(account)
    legacy = tmp_path / "codex-oauth.json"
    legacy.write_text(legacy_value if isinstance(legacy_value, str) else json.dumps(legacy_value))
    if isinstance(account_value, dict):
        destination.write_text(json.dumps(account_value))
    elif account_value is not None:
        destination.write_text(account_value)
    base = 1_700_000_000_000_000_000
    newer, older = base + 10**9, base
    os.utime(legacy, ns=(newer, newer) if legacy_mtime_newer else (older, older))
    if account_value is not None:
        os.utime(destination, ns=(older, older) if legacy_mtime_newer else (newer, newer))
    account_bytes = destination.read_bytes() if account_value is not None else None
    legacy_bytes = legacy.read_bytes()

    warnings = store.migrate()

    warning = (
        f"kept {destination} and {legacy}: could not tell which login is newer; "
        "delete the one you do not want, then restart zeta"
    )
    if kept == "legacy":
        imported = OAuthTokens.from_mapping(legacy_value, error_type=RuntimeError)
        assert json.loads(destination.read_text()) == imported.to_dict(), warnings
    else:
        assert destination.read_bytes() == account_bytes, warnings
    assert legacy.exists() is (kept == "both"), warnings
    assert warnings.count(warning) == (kept == "both"), warnings
    if kept == "both":
        assert legacy.read_bytes() == legacy_bytes
        if registry:
            assert store.registry.read_bytes() == registry_bytes
        else:
            assert not store.registry.exists()
    else:
        assert AccountStore(tmp_path).default("codex") == account
