"""Test readiness and its separate durable commits using only temporary homes."""

from __future__ import annotations

import errno
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from tests.support.credentials import named_account_credentials
from tests.support.owned import hang_guard
from zeta import _unix_permissions
from zeta._unix_permissions import Absent, UnsafeDirectory, private_dir
from zeta.accounts import AccountError, AccountId, AccountStore
from zeta.accounts.inspection import inspect
from zeta.accounts.selection import select_account
from zeta.config import home_settings
from zeta.config.settings import SettingsError
from zeta.core.session_files import SessionError
from zeta.first_run import LaunchInput, NeedsSetup, Ready, Resume, check, presentation
from zeta.oauth import OAuthTokens
from zeta.storage_format import open_writer

TOKENS = OAuthTokens("fixture-access", "fixture-refresh", 4_000_000_000)


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LaunchInput:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta"))
    for name in ("ZETA_ACCOUNT_HOME", "CLAUDE_CONFIG_DIR", "CODEX_HOME", "ZETA_ALLOW_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    cwd = tmp_path / "repo"
    cwd.mkdir()
    return LaunchInput(home=tmp_path / "zeta", account_home=tmp_path / "auth", cwd=cwd, user_home=tmp_path)


def _publish(home: Path, provider: str, label: str = "work") -> AccountId:
    credential = named_account_credentials(home, provider, label)
    credential.save(TOKENS)
    return AccountId(provider, label)


def _registry(home: Path, *, accounts: tuple[AccountId, ...], default: AccountId | None = None) -> None:
    home.mkdir(mode=0o700, exist_ok=True)
    (home / "accounts.json").write_text(json.dumps({
        "version": 1,
        "accounts": {str(a): {"provider": a.provider, "name": a.name} for a in accounts},
        "defaults": {default.provider: str(default)} if default else {},
        "labels": {},
    }))


def _files(home: Path) -> dict[str, bytes]:
    return {str(path.relative_to(home)): path.read_bytes() for path in home.rglob("*") if path.is_file()}


def test_absent_homes_and_provider_recovery_are_read_only(launch: LaunchInput) -> None:
    assert isinstance(private_dir(launch.home, create=False), Absent)
    result = check(launch)
    assert isinstance(result, NeedsSetup)
    assert result.reason == "provider_missing"
    assert [sequence[0].command for sequence in result.recoveries] == [
        "zeta login anthropic --account default", "zeta login codex --account default", "zeta --provider ollama",
    ]
    assert not launch.home.exists()
    assert not launch.account_home.exists()


@pytest.mark.parametrize("role", ["zeta", "account"])
@pytest.mark.parametrize("kind", ["symlink", "not_directory", "unsafe_mode", "missing_parent", "parent_unsafe"])
def test_unsafe_home_is_never_adopted(launch: LaunchInput, role: str, kind: str) -> None:
    home = launch.home if role == "zeta" else launch.account_home
    target = home.with_name("would-be target 'private'")
    target.mkdir(mode=0o700)
    if kind == "symlink":
        home.symlink_to(target, target_is_directory=True)
    elif kind == "not_directory":
        home.write_bytes(b"keep")
    elif kind == "unsafe_mode":
        home.mkdir()
        home.chmod(0o755)
    else:
        target = home.with_name("parent")
        if kind == "parent_unsafe":
            target.mkdir()
            target.chmod(0o777)
        home = target / "home"
        launch = replace(launch, **{"home" if role == "zeta" else "account_home": home})
    result = check(launch)
    assert isinstance(result, NeedsSetup) and result.reason == "home_unsafe"
    assert result.home is not None and result.home.kind == kind and result.home.home_role == role
    reported = target if kind in {"missing_parent", "parent_unsafe"} else home
    assert shlex.split(result.home.command or "") == ["ls", "-ldn", "--", str(reported)]
    before = home.lstat() if home.exists() else None
    for writer in (lambda: open_writer(home), lambda: AccountStore(home).migrate(),
                   lambda: home_settings.update(home, "sha256:" + "0" * 64, [{"key": "provider", "value": "codex"}])):
        with pytest.raises(UnsafeDirectory) as caught:
            writer()
        assert caught.value.kind == kind
    if before is not None:
        assert home.lstat().st_mode == before.st_mode
    if kind == "not_directory":
        assert home.read_bytes() == b"keep"
    assert not _files(target)


def _root_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) and info.st_uid == 0


def _home_link_case(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> tuple[Path, Path | None, str, str]:
    """Return the home to check, the refused component (None when accepted), its kind, and its reason."""
    if case in ("silverblue_home", "trusted_link_in_shared_dir", "trusted_leaf_link"):
        # test-contract: seam creating a root-owned link needs root, so the test trusts its own uid as the link owner.
        monkeypatch.setattr(_unix_permissions, "_TRUSTED_LINK_OWNER", os.geteuid(), raising=False)
    if case == "silverblue_home":
        root = tmp_path / "sysroot"
        (root / "var" / "home" / "u").mkdir(parents=True, mode=0o700)
        (root / "home").symlink_to("var/home", target_is_directory=True)
        return root / "home" / "u" / ".zeta", None, "", ""
    if case == "trusted_link_in_shared_dir":
        real = tmp_path / "real"
        real.mkdir(mode=0o700)
        shared = tmp_path / "shared"
        shared.mkdir()
        shared.chmod(0o775)  # group writable, not sticky: another user could swap the link
        (shared / "link").symlink_to(real, target_is_directory=True)
        return shared / "link" / ".zeta", shared, "parent_unsafe", "is group or other writable (mode 0775)"
    if case in ("darwin_tmp", "darwin_var"):
        link = Path("/tmp" if case == "darwin_tmp" else "/var")
        if not _root_link(link):
            pytest.skip(f"{link} is not a root-owned symlink on this host")
        parent = (link if case == "darwin_tmp" else link / "tmp") / f"zeta-524-{os.getpid()}-{case}"
        parent.mkdir(mode=0o700)
        request.addfinalizer(lambda: shutil.rmtree(parent, ignore_errors=True))
        return parent / ".zeta", None, "", ""
    if case == "user_link":
        real = tmp_path / "real"
        real.mkdir(mode=0o700)
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        return link / ".zeta", link, "symlink", f"symlink owned by uid {os.geteuid()}, not root"
    assert case in ("leaf_link", "trusted_leaf_link")
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    home = tmp_path / "linked-home"
    home.symlink_to(target, target_is_directory=True)
    return home, home, "symlink", "is a symlink; zeta never follows the home itself"


@pytest.mark.platform
@pytest.mark.parametrize("case", [
    "silverblue_home", "darwin_tmp", "darwin_var", "user_link", "leaf_link", "trusted_link_in_shared_dir", "trusted_leaf_link",
])
def test_home_ancestor_link_followed_only_when_root_owned(
    launch: LaunchInput, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, case: str,
) -> None:
    home, refused, kind, reason = _home_link_case(case, tmp_path, monkeypatch, request)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("TMUX_TMPDIR", raising=False)
    result = check(replace(launch, home=home))
    if refused is None:
        assert isinstance(result, NeedsSetup) and result.reason == "provider_missing", presentation.message(result)
        # The tmux socket directory follows the same rule instead of falling back to a temp dir.
        assert stat.S_IMODE((home / "run" / "tmux").lstat().st_mode) == 0o700
        with private_dir(home, create=True) as directory:
            assert os.fstat(directory.fd).st_ino == home.stat().st_ino
        return
    assert isinstance(result, NeedsSetup) and result.reason == "home_unsafe" and result.home is not None
    assert result.home.kind == kind
    assert f"{refused}: {reason}" in presentation.message(result)
    assert presentation.data(result, serve=True)["evidence"] == {
        "home_role": "zeta", "component_index": len(refused.parts) - 1, "reason": reason,
    }
    with pytest.raises(UnsafeDirectory) as caught:
        private_dir(home, create=True)
    assert f"{refused}: {reason}" in str(caught.value)


def test_fresh_machine_first_launch_creates_only_private_home_dirs(launch: LaunchInput, monkeypatch: pytest.MonkeyPatch) -> None:
    # A fresh machine: no home, the default umask, and no TMUX_TMPDIR, so project
    # discovery's git environment creates the per-home tmux socket directory.
    monkeypatch.delenv("TMUX_TMPDIR", raising=False)
    previous = os.umask(0o022)
    try:
        result = check(launch)
    finally:
        os.umask(previous)
    assert isinstance(result, NeedsSetup) and result.reason == "provider_missing", result
    for created in (launch.home, launch.home / "run", launch.home / "run" / "tmux"):
        assert stat.S_IMODE(created.stat().st_mode) == 0o700, created


def test_private_dir_creation_eexist_never_chmods_existing_leaf(launch: LaunchInput, monkeypatch: pytest.MonkeyPatch) -> None:
    mkdir = os.mkdir

    def competing_mkdir(path: str, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        mkdir(path, mode, dir_fd=dir_fd)
        os.chmod(launch.home, 0o755)
        raise FileExistsError(errno.EEXIST, "already exists")

    monkeypatch.setattr(os, "mkdir", competing_mkdir)
    with pytest.raises(UnsafeDirectory) as caught:
        private_dir(launch.home, create=True)
    assert caught.value.kind == "unsafe_mode"
    assert stat.S_IMODE(launch.home.stat().st_mode) == 0o755


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin extended ACLs")
@pytest.mark.platform
def test_darwin_grant_refused_without_removing_acl(launch: LaunchInput) -> None:
    launch.home.mkdir(mode=0o700)
    subprocess.run(["chmod", "+a", "everyone allow list", str(launch.home)], check=True)
    result = check(launch)
    assert isinstance(result, NeedsSetup) and result.home is not None
    assert result.home.kind == "darwin_acl"
    assert shlex.split(result.home.command or "") == ["ls", "-lde", "--", str(launch.home)]
    assert "everyone allow list" in subprocess.check_output(["ls", "-lde", str(launch.home)], text=True)


def test_wrong_owner_and_bounded_evidence(launch: LaunchInput, monkeypatch: pytest.MonkeyPatch) -> None:
    home = launch.home.parent / ("x" * 250) / ("y" * 250)
    home.parent.mkdir()
    home.mkdir(mode=0o700)
    info = home.stat()
    fstat = os.fstat

    def alternate_owner(fd: int) -> os.stat_result:
        original = fstat(fd)
        if (original.st_dev, original.st_ino) != (info.st_dev, info.st_ino):
            return original
        values = list(original)
        values[4] = os.geteuid() + 1
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", alternate_owner)
    result = check(replace(launch, home=home))
    assert isinstance(result, NeedsSetup) and result.home is not None
    assert result.home.kind == "wrong_owner" and result.home.command is None
    assert not list(home.iterdir())


@pytest.mark.parametrize("corrupt", [None, b"{", b'{"version":1,"accounts":{},"defaults":{"codex":"codex:missing"}}'])
def test_registry_integrity_returns_only_bounded_evidence(launch: LaunchInput, corrupt: bytes | None) -> None:
    for i in range(7):
        (launch.account_home / "accounts" / "codex" / f"account-{i}").mkdir(parents=True)
    launch.account_home.chmod(0o700)
    (launch.account_home / "accounts" / "codex" / "UNVALIDATED SECRET").mkdir()
    if corrupt is not None:
        (launch.account_home / "accounts.json").write_bytes(corrupt)
    before = _files(launch.account_home)
    result = check(replace(launch, cli_provider="codex"))
    assert isinstance(result, NeedsSetup) and not result.accounts and not result.recoveries
    assert result.reason == ("account_registry_conflict" if corrupt is None else "account_registry_corrupt")
    assert result.registry is not None and result.registry.evidence_truncated
    assert result.registry.directories == tuple(f"codex:account-{i}" for i in range(5))
    assert _files(launch.account_home) == before
    assert not launch.home.exists()


def test_catalog_order_bounds_and_default_beyond_display_limit(launch: LaunchInput) -> None:
    claude = _publish(launch.account_home, "anthropic")
    codex = _publish(launch.account_home, "codex")
    unavailable = tuple(AccountId("codex", f"row-{i}") for i in range(21))
    _registry(launch.account_home, accounts=(*unavailable, codex, claude), default=codex)
    before = _files(launch.account_home)
    inventory = inspect(launch.account_home, None)
    assert inventory.registry_state == "loaded"
    assert inventory.accounts_truncated and len(inventory.accounts) == 20
    assert inventory.accounts[0].account == str(claude) and inventory.accounts[0].available
    assert inventory.accounts[1].account == "codex:row-0" and not inventory.accounts[1].available
    assert isinstance(check(replace(launch, cli_provider="codex")), Ready)
    assert _files(launch.account_home) == before


def test_account_default_never_falls_back_to_registered_literal_default(launch: LaunchInput) -> None:
    account = _publish(launch.account_home, "codex", "default")
    ghost = AccountId("codex", "ghost")
    _registry(launch.account_home, accounts=(account, ghost))
    store = AccountStore(launch.account_home)
    with pytest.raises(AccountError, match="no default account for codex"):
        store.resolve_account("codex")
    assert store.resolve_account("codex", account) == account
    launch = replace(launch, cli_provider="codex")
    result = check(launch)
    assert isinstance(result, NeedsSetup) and result.reason == "account_default_missing"
    assert [step.command for step in result.recoveries[1]] == [
        "zeta login codex --account ghost --replace", "zeta accounts default codex:ghost", "zeta --provider codex",
    ]
    store.set_default(ghost)
    result = check(launch)
    assert isinstance(result, NeedsSetup) and result.reason == "account_unavailable"
    store.set_default(account)
    assert isinstance(check(launch), Ready)
    assert store.resolve_account("anthropic") == AccountId("anthropic", "default")


def test_legacy_bootstrap_and_api_key_are_read_only(launch: LaunchInput, monkeypatch: pytest.MonkeyPatch) -> None:
    launch.account_home.mkdir(mode=0o700)
    legacy = launch.account_home / "codex-oauth.json"
    legacy.write_text('{"version":1,"access_token":"fake-access","refresh_token":"fake-refresh","expires_at":4000000000}')
    before = _files(launch.account_home)
    assert inspect(launch.account_home, "codex").providers[0].legacy_available
    assert isinstance(check(replace(launch, cli_provider="codex")), Ready)
    monkeypatch.setattr("zeta.accounts.inspection.AnthropicCredentialDriver.bootstrap", lambda self: TOKENS)
    assert inspect(launch.account_home, "claude").providers[0].bootstrap_available
    assert isinstance(check(replace(launch, cli_provider="claude")), Ready)
    (launch.account_home / "accounts.json").write_bytes(b"invalid registry")
    monkeypatch.setenv("ZETA_ALLOW_API_KEY", "1")
    assert isinstance(check(replace(launch, cli_provider="claude")), Ready)
    assert isinstance(check(replace(launch, cli_provider="ollama")), Ready)
    assert _files(launch.account_home) == {**before, "accounts.json": b"invalid registry"}


def test_config_precedence_and_resume_geometry(launch: LaunchInput) -> None:
    _publish(launch.account_home, "codex")
    _publish(launch.account_home, "anthropic")
    global_path = launch.home / "settings.toml"
    launch.home.mkdir(mode=0o700)
    global_path.write_text('provider = "codex"\nmodel = "global-model"\n')
    result = check(replace(launch, cli_model="claude-sonnet-4-6"))
    assert isinstance(result, Ready) and (result.config.provider, result.config.model) == ("codex", "claude-sonnet-4-6")
    project = launch.cwd / ".zeta"
    project.mkdir()
    (project / "settings.toml").write_text('provider = "claude"\nmodel = "project-model"\n')
    result = check(launch)
    assert isinstance(result, Ready) and (result.config.provider, result.config.model) == ("claude", "project-model")
    result = check(replace(launch, cli_provider="codex", cli_model="verbatim"))
    assert isinstance(result, Ready) and (result.config.provider, result.config.model) == ("codex", "verbatim")
    other = launch.cwd.with_name("other-project")
    other.mkdir()
    resume = Resume(cwd=other, provider="codex", model="original", explicit=True, selected_accounts={"codex": "codex:pinned"})
    result = check(replace(launch, resume=resume))
    assert isinstance(result, Ready) and (result.config.provider, result.config.model) == ("codex", "original")
    assert result.config.configured_model == "project-model" and not result.provider_model_override
    with pytest.raises(SessionError, match="session override rejected: provider.*model"):
        check(replace(launch, resume=resume, cli_provider="claude", cli_model="other"))
    result = check(replace(launch, resume=resume, cli_provider="codex", cli_model="original"))
    assert isinstance(result, Ready) and result.discovery.cwd == other and not result.provider_model_override
    result = check(replace(launch, resume=resume, force_provider=True, cli_model="switch"))
    assert isinstance(result, Ready) and (result.config.provider, result.config.model) == ("codex", "switch")
    assert result.provider_model_override


def test_unknown_model_is_not_setup_and_settings_fail_closed(launch: LaunchInput) -> None:
    _publish(launch.account_home, "anthropic")
    result = check(replace(launch, cli_model="claude-sonnet-4-6"))
    assert isinstance(result, Ready) and result.config.provider == "claude"
    with pytest.raises(SettingsError, match="cannot derive a provider"):
        check(replace(launch, cli_model="unknown-model"))
    launch.home.mkdir(mode=0o700)
    path = launch.home / "settings.toml"
    path.write_text("not = [valid TOML")
    result = check(launch)
    assert isinstance(result, NeedsSetup) and result.reason == "settings_malformed"
    path.unlink()
    path.symlink_to(launch.cwd / "missing")
    result = check(launch)
    assert isinstance(result, NeedsSetup) and result.reason == "settings_unsafe"


@pytest.mark.parametrize("second_provider", ["anthropic", "codex"])
def test_account_selection_cas_retry_keeps_the_winner(launch: LaunchInput, monkeypatch: pytest.MonkeyPatch, second_provider: str) -> None:
    a = _publish(launch.account_home, "anthropic", "a")
    b = _publish(launch.account_home, second_provider, "b")
    store = AccountStore(launch.account_home)
    both_read = threading.Barrier(2)
    winner_default = threading.Event()
    winner_committed = threading.Event()
    set_default = store.set_default

    def ordered_default(account, *, timeout=None):
        if account == b:
            assert winner_default.wait(timeout=hang_guard())
        set_default(account, timeout=timeout)
        if account == a:
            winner_default.set()

    monkeypatch.setattr(store, "set_default", ordered_default)
    update = home_settings.update
    first_revision = home_settings.get(launch.home)["revision"]
    seen: set[int] = set()

    def race(home, revision, changes):
        thread = threading.get_ident()
        if revision == first_revision and thread not in seen:
            seen.add(thread)
            both_read.wait(timeout=hang_guard())
            if threading.current_thread().name.startswith("loser"):
                assert winner_committed.wait(timeout=hang_guard())
            else:
                try:
                    return update(home, revision, changes)
                finally:
                    winner_committed.set()
        return update(home, revision, changes)

    monkeypatch.setattr(home_settings, "update", race)
    with ThreadPoolExecutor(1, thread_name_prefix="winner") as first, ThreadPoolExecutor(1, thread_name_prefix="loser") as second:
        winner = first.submit(select_account, store, launch.home, a)
        loser = second.submit(select_account, store, launch.home, b)
        assert winner.result(timeout=hang_guard()).notice is None
        result = loser.result(timeout=hang_guard())
    assert result.notice == (None if second_provider == "anthropic" else "global provider is claude; this launch uses codex")
    assert home_settings.read_settings(launch.home).provider == "claude"
    assert store.default(second_provider) == b
    assert not (launch.home / "sessions").exists()


def test_cancellation_and_publication_durable_boundaries(launch: LaunchInput, monkeypatch: pytest.MonkeyPatch) -> None:
    store = AccountStore(launch.account_home)
    with pytest.raises(KeyboardInterrupt), store.provider_login_lock("codex"):
        raise KeyboardInterrupt
    assert set(_files(launch.account_home)) == {"storage-format.json", ".storage-format.lock", "account-locks/codex/login.lock"}
    assert stat.S_IMODE(launch.account_home.stat().st_mode) == 0o700
    assert not launch.home.exists()
    original = _publish(launch.account_home, "codex", "original")
    chosen = _publish(launch.account_home, "codex", "chosen")
    assert store.default("codex") == original

    def cancelled(*_args, **_kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(home_settings, "update", cancelled)
        with pytest.raises(KeyboardInterrupt):
            select_account(store, launch.home, chosen)
    assert store.default("codex") == chosen
    assert not launch.home.exists()

    write = home_settings.write_session_file

    def published_then_cancelled(*args, **kwargs):
        write(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(home_settings, "write_session_file", published_then_cancelled)
        with pytest.raises(KeyboardInterrupt):
            select_account(store, launch.home, chosen)
    assert (launch.home / "settings.toml").read_bytes() == b'provider = "codex"\n'
    assert isinstance(check(launch), Ready)
    assert not (launch.home / "sessions").exists()
