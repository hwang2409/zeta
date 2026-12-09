"""Protect secret persistence and replacement at the enrollment boundary."""
import errno
import io
import os
import secrets
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_relay import ORIGIN, FakeRelay
from zeta.cli.main import main
from zeta.relay import client, credential
from zeta.relay.credential import (
    Credential,
    CredentialError,
    credential_path,
    load_credential,
    save_credential,
)


def _credential() -> Credential:
    return Credential(ORIGIN, secrets.token_hex(16), "runner", secrets.token_urlsafe(32))


@pytest.mark.parametrize("server", [
    "http://example.test", "https://example.test/", "https://example.test/path", "https://example.test?",
    "https://example.test#", "https://user@example.test", "https://[::1]suffix", "https://example.test\n",
])
def test_server_requires_bare_https_origin(server):
    with pytest.raises(CredentialError, match="https origin"):
        credential.validate_origin(server)


@pytest.mark.parametrize(("fault", "reason"), [
    ("dir-mode", "0700"), ("file-mode", "0600"), ("dir-symlink", "symlink"),
    ("file-symlink", "symlink"), ("hard-link", "single-link"), ("fifo", "regular file"),
    ("dir-owner", "owned"), ("file-owner", "owned"),
])
def test_unsafe_paths_refused_for_read_and_replace(tmp_path, monkeypatch, fault, reason):
    original = _credential()
    path = save_credential(tmp_path, original)
    if fault == "dir-mode":
        path.parent.chmod(0o755)
    elif fault == "file-mode":
        path.chmod(0o640)
    elif fault == "dir-symlink":
        target = path.parent.rename(tmp_path / "elsewhere")
        path.parent.symlink_to(target)
    elif fault == "file-symlink":
        path.symlink_to(path.rename(tmp_path / "elsewhere"))
    elif fault == "hard-link":
        os.link(path, tmp_path / "elsewhere")
    elif fault == "fifo":
        path.unlink()
        os.mkfifo(path, 0o600)
    else:
        _fake_owner(monkeypatch, stat.S_ISDIR if fault == "dir-owner" else stat.S_ISREG)
    with pytest.raises(CredentialError, match=reason):
        load_credential(tmp_path)
    with pytest.raises(CredentialError, match=reason):
        save_credential(tmp_path, _credential(), replace=True)


def _fake_owner(monkeypatch, is_type):
    real_fstat = os.fstat

    def fstat(fd):
        info = real_fstat(fd)
        if is_type(info.st_mode):
            return SimpleNamespace(st_mode=info.st_mode, st_uid=os.getuid() + 1, st_nlink=info.st_nlink)
        return info

    monkeypatch.setattr(credential.os, "fstat", fstat)


def test_roundtrip_and_atomic_publication(tmp_path, monkeypatch):
    calls = []
    fsync, replace = os.fsync, os.replace

    def record_fsync(fd):
        calls.append("directory-sync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file-sync")
        return fsync(fd)

    def record_replace(*args, **kwargs):
        calls.append("rename")
        return replace(*args, **kwargs)

    monkeypatch.setattr(credential.os, "fsync", record_fsync)
    monkeypatch.setattr(credential.os, "replace", record_replace)
    assert load_credential(tmp_path) is None
    original, updated = _credential(), _credential()
    path = save_credential(tmp_path, original)
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with path.open("rb") as old_file:
        save_credential(tmp_path, updated, replace=True)
        assert original.bearer.encode() in old_file.read()
    assert load_credential(tmp_path) == updated
    assert updated.bearer not in repr(updated) and updated.bearer not in str(updated)
    assert calls == ["file-sync", "rename", "directory-sync"] * 2
    assert list(path.parent.iterdir()) == [path]


def test_failure_before_rename_keeps_original_and_removes_temporary(tmp_path, monkeypatch):
    original, updated = _credential(), _credential()
    path = save_credential(tmp_path, original)

    def fail(_fd):
        raise OSError(errno.EIO, updated.bearer)

    monkeypatch.setattr(credential.os, "fsync", fail)
    with pytest.raises(CredentialError, match="cannot write") as error:
        save_credential(tmp_path, updated, replace=True)
    assert updated.bearer not in repr(error.value)
    assert error.value.__context__ is None
    assert load_credential(tmp_path) == original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("content", [b"{corrupt", b'{"server": "https://relay.invalid"}'])
def test_replace_overwrites_corrupt_credential(tmp_path, content):
    path = save_credential(tmp_path, _credential())
    path.write_bytes(content)
    with pytest.raises(CredentialError, match="zeta relay enroll --replace"):
        load_credential(tmp_path)
    with pytest.raises(CredentialError, match="use --replace"):
        save_credential(tmp_path, _credential())
    updated = _credential()
    assert save_credential(tmp_path, updated, replace=True) == path
    assert load_credential(tmp_path) == updated
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_enroll_stdin_and_replace(tmp_path, monkeypatch, capsys):
    fake = FakeRelay()
    exchange = client.exchange_enrollment

    async def local_exchange(server, slug, token):
        return await exchange(server, slug, token, transport=fake.transport)

    monkeypatch.setattr(client, "exchange_enrollment", local_exchange)
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    command = ["relay", "enroll", "--server", ORIGIN, "--machine", "runner"]
    token, replacement_token = fake.issue_token(), fake.issue_token()

    def run(value, *flags):
        monkeypatch.setattr("sys.stdin", io.StringIO(f"  {value}  \nignored second line\n"))
        argv = [*command, *flags]
        assert not any(value in arg for arg in argv)
        exit_code = main(argv)
        result = capsys.readouterr()
        output = result.out + result.err
        assert value not in output
        return exit_code, output

    try:
        status, output = run(token)
    except SystemExit as exc:
        pytest.fail(f"enrollment with a token on stdin only did not parse (exit {exc.code})")
    original = load_credential(tmp_path)
    assert status == 0 and original is not None
    assert original.bearer not in output
    for text in (original.slug, original.machine_id, str(Path(tmp_path) / "secrets" / "relay.json")):
        assert text in output
    status, output = run(replacement_token)
    assert status == 1 and "use --replace" in output
    status, output = run(replacement_token, "--replace")
    assert status == 1 and "revoke it on /relay first" in output
    assert load_credential(tmp_path) == original
    fake.revoke(original.machine_id)
    status, output = run(token, "--replace")
    assert status == 1 and "token invalid, expired, or used" in output
    assert load_credential(tmp_path) == original
    status, output = run(replacement_token, "--replace")
    updated = load_credential(tmp_path)
    assert status == 0 and updated is not None and updated.machine_id != original.machine_id
    assert original.bearer not in output and updated.bearer not in output
    credential_path(tmp_path).write_bytes(b"{corrupt")
    status, output = run(fake.issue_token())
    assert status == 1 and "zeta relay enroll --replace" in output
    fake.revoke(updated.machine_id)
    status, output = run(fake.issue_token(), "--replace")
    assert status == 0, output
    current = load_credential(tmp_path)
    assert current is not None
    credential_path(tmp_path).chmod(0o640)
    unused_token = fake.issue_token()
    status, output = run(unused_token, "--replace")
    assert status == 1 and "0600" in output
    credential_path(tmp_path).chmod(0o600)
    fake.revoke(current.machine_id)
    status, output = run(unused_token, "--replace")
    assert status == 0, "an unsafe credential must be refused before the token is used: " + output

    with pytest.raises(SystemExit) as rejected:
        main([*command, "--token", "-"])
    assert rejected.value.code == 2
    assert "unrecognized arguments: --token -" in capsys.readouterr().err
