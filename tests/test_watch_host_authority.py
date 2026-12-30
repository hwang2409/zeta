"""Host watch authority: gate terms, exact grants, and no key bytes in any output.

Every key is a throwaway generated in a tmp dir; no real secret is read.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from io import StringIO
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from rich.console import Console
from rich.text import Text

from zeta.cli.main import build_parser
from zeta.config.settings import SettingsError, load_settings
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.session_incarnation import current_owner
from zeta.tui import bootstrap
from zeta.tui.app import create_app
from zeta.watch.authority import GitHubGrant, WatchAccessRefused
from zeta.watch.github import PullRequestChecks, RunAttempt
from zeta.watch.host_authority import (
    ISSUER,
    DeploymentGate,
    host_watch_effects,
    host_watch_notice,
)
from zeta.watch.references import WatchOwner

PR = PullRequestChecks("acme/widget", 17, "a" * 40)
RUN = RunAttempt("acme/widget", 7, 2)
PR_SET = ("administration", "checks", "contents", "metadata", "pull_requests", "statuses")
RUN_SET = ("actions", "metadata")


def _pem(key: rsa.RSAPrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    )


def _secret_lines(key: rsa.RSAPrivateKey) -> list[str]:
    return [line for line in _pem(key).decode().splitlines() if "PRIVATE KEY" not in line]


def write_watch_home(tmp_path: Path, *, key: rsa.RSAPrivateKey | None = None) -> tuple[Path, Path]:
    """A 0700 home whose settings approve app 41 / installation 73 / repo 101."""
    home = tmp_path / "home"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    key_path = tmp_path / "app.pem"
    if key is not None:
        key_path.write_bytes(_pem(key))
        os.chmod(key_path, 0o600)
    (home / "settings.toml").write_text(
        "[memory]\nenabled = false\n"
        "[watch.github_app]\napp_id = 41\ninstallation_id = 73\n"
        f'private_key_path = "{key_path}"\n'
        'repositories = [{ id = 101, name = "acme/widget" }]\n'
    )
    return home, key_path


def root_owner(home: Path, cwd: Path) -> tuple[WatchOwner, Path]:
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=cwd)
    sid, path = opened.metadata.session_id, opened.store.session_dir
    opened.store.close()
    root = current_owner(home, sid)
    assert root is not None
    return WatchOwner(root), path


@pytest.fixture(scope="module")
def key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.mark.parametrize("change, reason", [
    ("mode", "home is not mode 0700"),
    ("owner", "home is not owned by this user"),
    ("tcp", "serve has a TCP listener"),
    ("tty", "not an interactive terminal"),
    ("missing_key", "private key is missing"),
    ("loose_key", "private key is not owner-only (0600)"),
])
def test_each_gate_term_turns_watches_off_with_one_notice(tmp_path, key, monkeypatch, change, reason):
    home, key_path = write_watch_home(tmp_path, key=key)
    settings = load_settings(home=home).settings
    gate = DeploymentGate.serve(home, unix_only=True)
    assert host_watch_notice(settings, gate) is None
    assert host_watch_effects(settings, gate) is not None
    if change == "mode":
        os.chmod(home, 0o755)
    elif change == "owner":
        monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)
    elif change == "tcp":
        gate = DeploymentGate.serve(home, unix_only=False)
    elif change == "tty":
        gate = DeploymentGate.tui(home, interactive=False)
    elif change == "missing_key":
        key_path.unlink()
    else:
        os.chmod(key_path, 0o644)
    assert host_watch_notice(settings, gate) == f"github watches off: {reason}"
    assert host_watch_effects(settings, gate) is None


def test_unconfigured_home_has_no_effects_and_no_notice(tmp_path):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings = load_settings(home=home).settings
    gate = DeploymentGate.tui(home, interactive=False)
    assert host_watch_effects(settings, gate) is None and host_watch_notice(settings, gate) is None


def test_watch_settings_are_home_only_and_exact(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "settings.toml").write_text("[watch.github_app]\napp_id = 1\n")
    with pytest.raises(SettingsError, match="global-only"):
        load_settings(home=tmp_path / "missing", project_dir=project)
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text(
        '[watch.github_app]\napp_id = 41\ninstallation_id = 73\nprivate_key_path = "relative.pem"\n'
        'repositories = [{ id = 101, name = "acme/widget" }]\n'
    )
    with pytest.raises(SettingsError, match="watch.github_app"):
        load_settings(home=home)


def test_one_issuer_per_exact_grant_tuple(tmp_path, key):
    home, _ = write_watch_home(tmp_path, key=key)
    owner, _ = root_owner(home, tmp_path)
    effects = host_watch_effects(load_settings(home=home).settings, DeploymentGate.tui(home, interactive=True))
    assert effects is not None
    pr = effects.resolve(owner, PR)
    run = effects.resolve(owner, RUN)
    assert pr is not None and run is not None and pr is not run
    assert pr._grant == GitHubGrant(41, 73, 101, "acme/widget", PR_SET, ISSUER)
    assert run._grant == GitHubGrant(41, 73, 101, "acme/widget", RUN_SET, ISSUER)
    assert pr._grant.binding()["issuer"] == "zeta-home-github-app"
    assert effects.resolve(owner, PullRequestChecks("ACME/Widget", 17, "a" * 40)) is pr
    assert effects.resolve(owner, PullRequestChecks("acme/other", 17, "a" * 40)) is None
    assert effects.resolve_reference is not None


def test_external_harness_child_and_unknown_root_are_refused_per_root(tmp_path, key):
    home, _ = write_watch_home(tmp_path, key=key)
    owner, path = root_owner(home, tmp_path)
    sid = owner.root.source_session_id
    for number, harness, model in ((1, None, "offline"), (2, "agy", "gemini-4-neon-low")):
        with ConversationStore(path / "agents", session_id=str(number)) as child:
            child.start_agent_lifecycle(
                model=model, handle=f"{sid}:{number}", started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="watch owner", harness=harness,
            )
    gate = DeploymentGate.tui(home, interactive=True)
    effects = host_watch_effects(load_settings(home=home).settings, gate)
    assert effects is not None
    native, external = WatchOwner(owner.root, f"{sid}:1"), WatchOwner(owner.root, f"{sid}:2")
    assert effects.resolve(native, PR) is effects.resolve(owner, PR) is not None
    assert gate.route_refusal(external) == "external harness"
    assert effects.resolve(external, PR) is None
    missing = WatchOwner(type(owner.root)("0" * 32, owner.root.source_incarnation_id))
    assert gate.route_refusal(missing) == "root route is unavailable"
    assert effects.resolve(missing, PR) is None


def test_gate_loss_fences_every_issuer_until_the_term_holds_again(tmp_path, key):
    home, _ = write_watch_home(tmp_path, key=key)
    owner, _ = root_owner(home, tmp_path)
    effects = host_watch_effects(load_settings(home=home).settings, DeploymentGate.tui(home, interactive=True))
    assert effects is not None
    issuer = effects.resolve(owner, PR)
    assert issuer is not None and issuer._is_current()
    os.chmod(home, 0o750)
    assert not issuer._is_current()
    assert effects.resolve(owner, PR) is None
    with pytest.raises(WatchAccessRefused), effects.open(owner, PR):
        pytest.fail("a lost gate term must not open a proof")
    os.chmod(home, 0o700)
    assert effects.resolve(owner, PR) is issuer and issuer._is_current()


def _b64(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def test_signer_reads_the_key_at_sign_time_and_never_shows_it(tmp_path, key, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    home, key_path = write_watch_home(tmp_path, key=key)
    owner, _ = root_owner(home, tmp_path)
    effects = host_watch_effects(load_settings(home=home).settings, DeploymentGate.tui(home, interactive=True))
    assert effects is not None
    issuer = effects.resolve(owner, PR)
    assert issuer is not None
    token = issuer._app_jwt(0.0)
    header, claims, signature = token.split(".")
    key.public_key().verify(_b64(signature), f"{header}.{claims}".encode(), padding.PKCS1v15(), hashes.SHA256())
    assert json.loads(_b64(header)) == {"alg": "RS256", "typ": "JWT"}
    payload = json.loads(_b64(claims))
    assert payload["iss"] == "41" and 0 < payload["exp"] - payload["iat"] <= 600
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path.write_bytes(_pem(other))
    signed, rotated = issuer._app_jwt(0.0).rsplit(".", 1)
    other.public_key().verify(_b64(rotated), signed.encode(), padding.PKCS1v15(), hashes.SHA256())
    key_path.write_bytes(b"-----BEGIN PRIVATE KEY-----\n" + _pem(key).splitlines()[1] + b"\n-----END PRIVATE KEY-----\n")
    raised = None
    try:
        issuer._app_jwt(0.0)
    except Exception as exc:  # noqa: BLE001 - the failure text is the subject
        raised = exc
    assert raised is not None and raised.__cause__ is None and str(raised) == ""
    with pytest.raises(WatchAccessRefused) as refused, effects.open(owner, PR):
        pytest.fail("an unreadable key must not open a proof")
    shown = "\n".join((
        repr(effects), repr(issuer), repr(issuer._app_jwt), repr(raised), str(refused.value),
        repr(refused.value), caplog.text, *capsys.readouterr(),
    ))
    for line in (*_secret_lines(key), *_secret_lines(other)):
        assert line not in shown


def _render_startup(app: object) -> str:
    output = StringIO()
    console = Console(file=output, force_terminal=False, width=500)
    app.console = console
    app._presenter.console = console
    app._present_startup_output()
    return Text.from_ansi(output.getvalue()).plain


@pytest.mark.parametrize("interactive, reason", [
    (False, "not an interactive terminal"),
    (True, "private key is missing"),
])
def test_tui_startup_shows_the_gated_off_notice(tmp_path, monkeypatch, interactive, reason):
    home, _ = write_watch_home(tmp_path)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    # test-contract: seam pytest has no terminal; this replaces only the tty probe.
    monkeypatch.setattr(bootstrap, "_interactive", lambda: interactive)
    app = create_app(build_parser().parse_args(["--provider", "codex"]))
    try:
        shown = _render_startup(app)
        assert app.loop._background_owner.watch_effects is None
    finally:
        asyncio.run(app.close())
    assert [line.strip() for line in shown.splitlines() if "github watches" in line] == [
        f"github watches off: {reason}",
    ]
