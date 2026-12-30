"""``zeta.config.home_settings``: the one home ``settings.toml`` writer and its restart discovery."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from zeta.config import home_settings
from zeta.config.home_settings import HomeSettingsError
from zeta.config.settings import SettingsError
from zeta.server import resource_protocol

BUILTIN = "http://127.0.0.1:4323/v1/traces"
ON = [{"key": "telemetry.enabled", "value": True}]
OFF = [{"key": "telemetry.enabled", "value": False}]


@pytest.fixture(autouse=True)
def _telemetry_can_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover the file edit; the start preflight's refusal is tested through serve."""
    monkeypatch.setattr("zeta.telemetry.runtime.preflight", lambda: None)


def _revision(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _home(tmp_path: Path, body: bytes | None = None) -> Path:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    if body is not None:
        (home / "settings.toml").write_bytes(body)
    return home


def _refused(code: str, call) -> HomeSettingsError:
    with pytest.raises(HomeSettingsError) as caught:
        call()
    assert caught.value.code == code
    return caught.value


@contextmanager
def _held(path: Path) -> Iterator[None]:
    """Hold an exclusive flock on ``path`` through its own open file description."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@contextmanager
def _signal_contention(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """Set the event when a home-settings writer first finds the settings lock held."""
    contended = threading.Event()
    real = fcntl.flock

    def flock(fd: int, operation: int) -> None:
        try:
            real(fd, operation)
        except BlockingIOError:
            contended.set()
            raise

    monkeypatch.setattr(fcntl, "flock", flock)
    monkeypatch.setattr(home_settings, "LOCK_SECONDS", 10.0)
    yield contended


def test_missing_file_projects_defaults_and_update_creates_it(tmp_path: Path) -> None:
    home = _home(tmp_path)

    got = home_settings.get(home)
    updated = home_settings.update(home, got["revision"], ON)

    assert got == {
        "revision": _revision(b""),
        "settings": {"telemetry": {"enabled": False, "source": "off", "editable": True}, "approval": {"default": "ask"}, "vim": {"default": True}},
        "settings_malformed": False,
        "home_yolo": None,
    }
    written = (home / "settings.toml").read_bytes()
    assert written == f'otel.endpoint = "{BUILTIN}"\n'.encode()
    assert updated["revision"] == _revision(written)
    assert updated["settings"] == {"telemetry": {"enabled": True, "source": "builtin", "editable": True}, "approval": {"default": "ask"}, "vim": {"default": True}}


@pytest.mark.parametrize("body", [b"model = [\n", b"model = \"\xff\"\n", b"[otel]\nendpoint = 5\n"])
def test_malformed_file_reads_as_unknown_and_is_never_written(tmp_path: Path, body: bytes) -> None:
    home = _home(tmp_path, body)

    got = home_settings.get(home)
    _refused("settings_malformed", lambda: home_settings.update(home, got["revision"], ON))

    assert got == {
        "revision": _revision(body),
        "settings": {"telemetry": {"source": "unknown", "editable": False}, "approval": {"default": "unknown"}, "vim": {"default": "unknown"}},
        "settings_malformed": True,
    }
    assert (home / "settings.toml").read_bytes() == body


@pytest.mark.parametrize("kind", ["symlink", "fifo", "hardlink"])
def test_unsafe_file_is_refused_and_never_followed_or_replaced(tmp_path: Path, kind: str) -> None:
    home = _home(tmp_path)
    target = tmp_path / "elsewhere.toml"
    target.write_bytes(b"# not zeta's\n")
    settings = home / "settings.toml"
    if kind == "symlink":
        settings.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(settings)
    else:
        os.link(target, settings)

    _refused("settings_unsafe", lambda: home_settings.get(home))
    _refused("settings_unsafe", lambda: home_settings.update(home, _revision(b"# not zeta's\n"), ON))

    assert target.read_bytes() == b"# not zeta's\n"
    assert settings.is_symlink() is (kind == "symlink")


def test_stale_revision_names_the_current_revision_and_writes_nothing(tmp_path: Path) -> None:
    home = _home(tmp_path, b'model = "a"\n')
    old = home_settings.get(home)["revision"]
    (home / "settings.toml").write_bytes(b'model = "b"\n')

    refused = _refused("stale_revision", lambda: home_settings.update(home, old, ON))

    assert refused.data == {"current_revision": _revision(b'model = "b"\n')}
    assert (home / "settings.toml").read_bytes() == b'model = "b"\n'


def test_a_held_lock_is_busy_after_its_deadline_and_writes_nothing(tmp_path: Path) -> None:
    home = _home(tmp_path)

    with _held(home / "settings.toml.lock"):
        refused = _refused("settings_busy", lambda: home_settings.update(home, _revision(b""), ON))

    assert refused.data == {"retryable": True}
    assert not (home / "settings.toml").exists()


_GENERAL = (
    b'# lead\nmodel = "gpt-5.6-luna"  # keep\nunknown = [1, 2, 3]\ninline = { a = 1, b = "two" }\n'
    b'text = """line one\nline two"""\n\n'
)
_TABLE = b"[future]\nz = true # tail"
_ENTRY = f'endpoint = "{BUILTIN}"'.encode()
_DOTTED = b"otel." + _ENTRY


def _crlf(raw: bytes) -> bytes:
    return raw.replace(b"\n", b"\r\n")


def _off(original: bytes, on: bytes) -> tuple[bytes, bytes, bytes]:
    """A file that starts off: on writes ``on``; off restores ``original`` exactly."""
    return (original, original, on)


def _bytes(home: Path) -> bytes | None:
    path = home / "settings.toml"
    return path.read_bytes() if path.exists() else None


# (original, off bytes, on bytes); a file that starts off has off == original.
_LAYOUTS = {
    "missing-file": (None, b"", _DOTTED + b"\n"),
    "empty": _off(b"", _DOTTED + b"\n"),
    "no-tables": _off(b'model = "a"\n', b'model = "a"\n' + _DOTTED + b"\n"),
    "no-tables-no-trailing-newline": _off(b'model = "a"', b'model = "a"\n' + _DOTTED),
    "lf": _off(_GENERAL + _TABLE + b"\n", _GENERAL + _DOTTED + b"\n" + _TABLE + b"\n"),
    "lf-no-trailing-newline": _off(_GENERAL + _TABLE, _GENERAL + _DOTTED + b"\n" + _TABLE),
    "crlf": _off(_crlf(_GENERAL + _TABLE + b"\n"), _crlf(_GENERAL + _DOTTED + b"\n" + _TABLE + b"\n")),
    "crlf-no-trailing-newline": _off(_crlf(_GENERAL + _TABLE), _crlf(_GENERAL + _DOTTED + b"\n" + _TABLE)),
    "mixed-eol": _off(b'model = "a"\r\n[future]\nz = 1\n', b'model = "a"\r\n' + _DOTTED + b"\r\n[future]\nz = 1\n"),
    "multiline-string-decoy": _off(
        b'text = """\n' + _DOTTED + b'\n"""\n', b'text = """\n' + _DOTTED + b'\n"""\n' + _DOTTED + b"\n"
    ),
    "bare-otel-at-eof": _off(b'model = "gpt-5.6-luna"\n[otel]\n', b'model = "gpt-5.6-luna"\n[otel]\n' + _ENTRY + b"\n"),
    "bare-otel-no-trailing-newline": _off(b'model = "a"\n[otel]', b'model = "a"\n[otel]\n' + _ENTRY),
    "otel-with-comments": _off(
        b"# lead\n[otel]\n# collector\n\n[future]\nz = 1\n",
        b"# lead\n[otel]\n" + _ENTRY + b"\n# collector\n\n[future]\nz = 1\n",
    ),
    "otel-header-comment": _off(b"[otel] # c\n", b"[otel] # c\n" + _ENTRY + b"\n"),
    "spaced-otel-header": _off(b"[ otel ]\n[future]\n", b"[ otel ]\n" + _ENTRY + b"\n[future]\n"),
    "quoted-otel-header": _off(b'["otel"]\n', b'["otel"]\n' + _ENTRY + b"\n"),
    "crlf-otel": _off(_crlf(b"[future]\nz = 1\n[otel]\n"), _crlf(b"[future]\nz = 1\n[otel]\n" + _ENTRY + b"\n")),
    "on-otel-with-comments": (
        b"# lead\n[otel]\n# collector\n" + _ENTRY + b" # note\n\n[future]\nz = 1\n",
        b"# lead\n[otel]\n# collector\n\n[future]\nz = 1\n",
        b"# lead\n[otel]\n" + _ENTRY + b"\n# collector\n\n[future]\nz = 1\n",
    ),
    "on-otel-keeps-its-header": (
        _crlf(b"[otel]\n" + _ENTRY + b"\n[future]\nz = 1\n"),
        _crlf(b"[otel]\n[future]\nz = 1\n"),
        _crlf(b"[otel]\n" + _ENTRY + b"\n[future]\nz = 1\n"),
    ),
    "on-endpoint-single-quotes": (
        f"[otel]\nendpoint   =   '{BUILTIN}'\n".encode(), b"[otel]\n", b"[otel]\n" + _ENTRY + b"\n"
    ),
    "on-dotted": (
        _DOTTED + b'\nmodel = "a"\n[future]\n',
        b'model = "a"\n[future]\n',
        b'model = "a"\n' + _DOTTED + b"\n[future]\n",
    ),
    "on-quoted-dotted": (
        f"\"otel\" . 'endpoint' = '{BUILTIN}'  # mine\n".encode(), b"", _DOTTED + b"\n"
    ),
}

# (original, the update that would edit it, the refusal); the file stays byte-identical.
_REFUSED = {
    "inline-table": (f'otel = {{ endpoint = "{BUILTIN}" }}\n'.encode(), OFF, "custom_home_setting"),
    "empty-inline-table": (b"otel = {}\n", ON, "custom_home_setting"),
    "custom-dotted": (b'otel.endpoint = "http://127.0.0.1:9999/v1/traces"\n', OFF, "custom_home_setting"),
    "multiline-basic-header-decoy": (b'text = """\n[otel]\n"""\n', ON, "custom_home_setting"),
    "multiline-literal-header-decoy": (b"text = '''\n[otel]\n'''\n", ON, "custom_home_setting"),
    "sub-table-before": (b"[otel.sub]\n[otel]\n", ON, "settings_malformed"),
    "sub-table-after": (b"[otel]\n[otel.sub]\n", ON, "settings_malformed"),
    "bom": (b'\xef\xbb\xbfmodel = "a"\n', ON, "settings_malformed"),
}


def _set(home: Path, changes: list) -> bytes | None:
    home_settings.update(home, home_settings.get(home)["revision"], changes)
    return _bytes(home)


@pytest.mark.parametrize(("original", "off", "on"), list(_LAYOUTS.values()), ids=list(_LAYOUTS))
def test_toggles_change_only_the_endpoint_line(tmp_path: Path, original: bytes | None, off: bytes, on: bytes) -> None:
    home = _home(tmp_path, original)

    assert _set(home, OFF) == (None if original is None else off)  # off on a missing file writes nothing
    assert _set(home, ON) == on
    assert _set(home, ON) == on
    assert _set(home, OFF) == off
    assert home_settings.get(home)["settings"]["telemetry"] == {"enabled": False, "source": "off", "editable": True}


@pytest.mark.parametrize(("original", "changes", "code"), list(_REFUSED.values()), ids=list(_REFUSED))
def test_an_otel_layout_the_line_edit_cannot_change_is_refused(
    tmp_path: Path, original: bytes, changes: list, code: str
) -> None:
    home = _home(tmp_path, original)

    _refused(code, lambda: home_settings.update(home, _revision(original), changes))
    for other in (ON, OFF):
        try:
            home_settings.update(home, _revision(original), other)
        except HomeSettingsError:
            pass

    assert _bytes(home) == original


def test_custom_endpoint_is_read_only_and_byte_identical(tmp_path: Path) -> None:
    original = b'[otel]\nendpoint = "http://127.0.0.1:9999/v1/traces"   # my collector\n'
    home = _home(tmp_path, original)

    got = home_settings.get(home)
    refusals = []
    for changes in (ON, OFF):
        try:
            home_settings.update(home, got["revision"], changes)
        except HomeSettingsError as exc:
            refusals.append(exc.code)
        assert (home / "settings.toml").read_bytes() == original

    assert refusals == ["custom_home_setting", "custom_home_setting"]
    assert got["settings"] == {"telemetry": {"enabled": True, "source": "custom", "editable": False}, "approval": {"default": "ask"}, "vim": {"default": True}}


@pytest.mark.parametrize(
    ("revision", "changes"),
    [
        ("sha256:" + "0" * 63, ON),
        (None, ON),
        ("REV", [{"key": "telemetry.endpoint", "value": BUILTIN}]),
        ("REV", [{"key": "otel.endpoint", "value": BUILTIN}]),
        ("REV", [{"key": "yolo", "value": True}]),
        ("REV", [{"key": "telemetry.custom", "value": False}]),
        ("REV", [{"key": "telemetry.enabled", "value": 1}]),
        ("REV", [{"key": "telemetry.enabled", "value": "true"}]),
        ("REV", [{"key": "telemetry.enabled", "value": True, "path": "/tmp"}]),
        ("REV", ON + ON),
        ("REV", [{"key": "approval.default", "value": True}]),
        ("REV", [{"key": "approval.default", "value": "deny"}]),
        ("REV", [{"key": "approval.default", "value": "Allow"}]),
        ("REV", []),
        ("REV", {"telemetry.enabled": True}),
    ],
)
def test_unknown_or_malformed_changes_are_invalid_params(tmp_path: Path, revision, changes) -> None:
    home = _home(tmp_path)
    revision = _revision(b"") if revision == "REV" else revision

    _refused("invalid_params", lambda: home_settings.update(home, revision, changes))

    assert not (home / "settings.toml").exists()


def test_candidate_is_validated_before_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home(tmp_path, b'model = "a"\n')
    real = home_settings.validate_home_settings

    def validate(raw: bytes, home: Path):
        if BUILTIN.encode() in raw:
            raise SettingsError("candidate rejected")
        return real(raw, home)

    monkeypatch.setattr(home_settings, "validate_home_settings", validate)

    _refused("settings_malformed", lambda: home_settings.update(home, _revision(b'model = "a"\n'), ON))

    assert (home / "settings.toml").read_bytes() == b'model = "a"\n'
    assert sorted(os.listdir(home)) == ["settings.toml", "settings.toml.lock"]


def test_publication_is_private_and_synced_with_its_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home(tmp_path, b"")
    os.chmod(home / "settings.toml", 0o644)
    synced: list[str] = []
    real = os.fsync

    def fsync(fd: int) -> None:
        mode = os.fstat(fd).st_mode
        synced.append("directory" if stat.S_ISDIR(mode) else "file")
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)

    home_settings.update(home, _revision(b""), ON)

    assert stat.S_IMODE(os.stat(home / "settings.toml").st_mode) == 0o600
    assert synced == ["file", "directory"]
    assert sorted(os.listdir(home)) == ["settings.toml", "settings.toml.lock"]


def test_simultaneous_updates_from_one_revision_apply_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home(tmp_path)
    results: dict[str, object] = {}
    with _signal_contention(monkeypatch) as contended:
        first_inside = threading.Event()
        real_write = home_settings.write_session_file

        def write(*args, **kwargs) -> None:
            first_inside.set()
            assert contended.wait(10), "the second writer never waited for the settings lock"
            real_write(*args, **kwargs)

        monkeypatch.setattr(home_settings, "write_session_file", write)

        def run(name: str, changes: list) -> None:
            try:
                results[name] = home_settings.update(home, _revision(b""), changes)
            except HomeSettingsError as exc:
                results[name] = exc

        first = threading.Thread(target=run, args=("first", ON))
        first.start()
        assert first_inside.wait(10), "the first writer never reached publication"
        second = threading.Thread(target=run, args=("second", OFF))
        second.start()
        first.join(10)
        second.join(10)

    assert not first.is_alive() and not second.is_alive()
    assert type(results["first"]) is dict
    written = (home / "settings.toml").read_bytes()
    assert isinstance(results["second"], HomeSettingsError)
    assert results["second"].code == "stale_revision"
    assert results["second"].data == {"current_revision": _revision(written)}
    assert written == f'otel.endpoint = "{BUILTIN}"\n'.encode()


def test_hand_edit_before_the_locked_reread_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home(tmp_path, b'model = "a"\n')
    expected = _revision(b'model = "a"\n')
    outcome: list[object] = []
    with _signal_contention(monkeypatch) as contended:

        def run() -> None:
            try:
                outcome.append(home_settings.update(home, expected, ON))
            except HomeSettingsError as exc:
                outcome.append(exc)

        with _held(home / "settings.toml.lock"):
            writer = threading.Thread(target=run)
            writer.start()
            assert contended.wait(10), "the writer never waited for the settings lock"
            (home / "settings.toml").write_bytes(b'model = "hand"\n')
        writer.join(10)

    assert not writer.is_alive()
    assert isinstance(outcome[0], HomeSettingsError) and outcome[0].code == "stale_revision"
    assert (home / "settings.toml").read_bytes() == b'model = "hand"\n'


def _session(home: Path, name: str, lease: dict | None = None) -> Path:
    directory = home / "sessions" / name
    directory.mkdir(parents=True)
    if lease is not None:
        (directory / "runtime.lease").write_text(json.dumps(lease))
    return directory


def test_restart_lists_every_lease_owner_without_a_cap_or_pid_trust(tmp_path: Path) -> None:
    home = _home(tmp_path)
    owners = sorted(f"{index:032x}" for index in range(25))
    for name in owners:
        _session(home, name, {"pid": 1, "surface": "tui"})
    # pid reuse: the hint names a live process (this one), but nobody holds the lease lock
    _session(home, "f" * 32, {"pid": os.getpid(), "surface": "serve"})
    _session(home, "e" * 32)
    (home / "sessions" / "stray.txt").write_text("not a session")
    held = [os.open(home / "sessions" / name / "runtime.lease", os.O_RDWR) for name in owners]
    try:
        for fd in held:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = resource_protocol.restart_report(home, serve=True, changed=True)
    finally:
        for fd in held:
            os.close(fd)

    assert result == {"serve": True, "sessions": owners, "complete": True}


def test_restart_scan_past_its_deadline_is_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home(tmp_path)
    _session(home, "a" * 32)
    monkeypatch.setattr(resource_protocol, "RESTART_SCAN_SECONDS", 0.0)

    result = resource_protocol.restart_report(home, serve=True, changed=True)

    assert result == {"serve": True, "sessions": [], "complete": False}


def test_restart_scan_with_an_unreadable_lease_is_incomplete(tmp_path: Path) -> None:
    home = _home(tmp_path)
    os.mkfifo(_session(home, "a" * 32) / "runtime.lease")

    result = resource_protocol.restart_report(home, serve=True, changed=True)

    assert result == {"serve": True, "sessions": [], "complete": False}


@pytest.mark.parametrize(("raw", "written"), [
    (b'# keep\r\n[approval]\r\ndeny = ["todo"]', b'# keep\r\nyolo = true\r\n[approval]\r\ndeny = ["todo"]'),
    (b'  yolo\t= false # keep\n', b'  yolo\t= true # keep\n'),
])
def test_approval_cas_preserves_bytes(tmp_path, raw, written):
    home = _home(tmp_path, raw)
    path = home / "settings.toml"
    changes = [{"key": "approval.default", "value": "allow"}]
    try:
        applied = home_settings.update(home, _revision(raw), changes)
    except HomeSettingsError as exc:
        pytest.fail(f"valid approval CAS refused: {exc.code}")
    assert path.read_bytes() == written
    assert applied["settings"]["approval"] == {"default": "allow"}
    assert _refused("stale_revision", lambda: home_settings.update(home, _revision(raw), changes)).data == {
        "current_revision": _revision(written)
    }
    no_op = home_settings.update(home, applied["revision"], changes)
    assert no_op["revision"] == applied["revision"] and not no_op["changed"]


@pytest.mark.parametrize("raw", [
    b'"yolo" = false\n',
    b'model = """\nyolo = false\n"""\nyolo = false\n',
    b'yolo = false\nyolo = true\n',
])
def test_approval_cas_refuses_custom_layout(tmp_path, raw):
    home = _home(tmp_path, raw)
    _refused("custom_home_setting", lambda: home_settings.update(
        home, _revision(raw), [{"key": "approval.default", "value": "allow"}],
    ))
    assert (home / "settings.toml").read_bytes() == raw


@pytest.mark.parametrize(("raw", "written"), [
    (b'yolo = true\n[approval]\n', b'yolo = true\nvim_mode = false\n[approval]\n'),
    (b'  vim_mode\t= true # keep\n', b'  vim_mode\t= false # keep\n'),
])
def test_vim_default_cas_preserves_bytes_and_leaves_approval(tmp_path, raw, written):
    home = _home(tmp_path, raw)
    changes = [{"key": "vim.default", "value": False}]
    applied = home_settings.update(home, _revision(raw), changes)
    assert (home / "settings.toml").read_bytes() == written
    assert applied["settings"]["vim"] == {"default": False}
    assert applied["settings"]["approval"] == home_settings.get(home)["settings"]["approval"]
    no_op = home_settings.update(home, applied["revision"], changes)
    assert no_op["revision"] == applied["revision"] and not no_op["changed"]


@pytest.mark.parametrize(("raw", "code"), [
    (b'"vim_mode" = true\n', "custom_home_setting"),
    (b'vim_mode = "on"\n', "custom_home_setting"),
    (b'vim_mode = true\nvim_mode = false\n', "settings_malformed"),
])
def test_vim_default_cas_refuses_a_layout_it_cannot_edit(tmp_path, raw, code):
    home = _home(tmp_path, raw)
    _refused(code, lambda: home_settings.update(home, _revision(raw), [{"key": "vim.default", "value": False}]))
    assert (home / "settings.toml").read_bytes() == raw


def test_provider_cas_fills_once_and_preserves_the_file(tmp_path: Path) -> None:
    home = tmp_path / "home"
    initial = home_settings.get(home)
    assert not home.exists()
    assert initial["revision"] == _revision(b"")
    home.mkdir(mode=0o700)
    settings = home / "settings.toml"
    raw = b'# retain this comment\r\n[otel]\r\n'
    settings.write_bytes(raw)
    changes = [{"key": "provider", "value": "claude"}]
    _refused("stale_revision", lambda: home_settings.update(home, initial["revision"], changes))
    assert settings.read_bytes() == raw
    result = home_settings.update(home, _revision(raw), changes)
    assert result["changed"] is True and result["provider"] == "claude"
    candidate = b'provider = "claude"\r\n' + raw
    assert settings.read_bytes() == candidate
    for value in ("claude", "codex"):
        result = home_settings.update(home, _revision(candidate), [{"key": "provider", "value": value}])
        assert result["changed"] is False and result["provider"] == "claude"
        assert settings.read_bytes() == candidate
    _refused("invalid_params", lambda: home_settings.parse_changes(_revision(candidate), changes))
