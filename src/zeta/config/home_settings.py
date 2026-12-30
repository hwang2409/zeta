"""The one writer of the home ``settings.toml``: safe reads and compare-and-set updates.

A client sees an allowlisted projection plus ``revision``, the SHA-256 of the exact file bytes
(an absent file hashes as empty bytes). An update names that revision; it takes the sibling
``settings.toml.lock``, rereads the bytes under the lock, and refuses a stale revision, so an edit
finished before the reread is never lost. The lock serializes zeta writers only; an editor that
writes after the reread is not stopped. The edit touches only top-level ``provider``, ``yolo``, ``vim_mode``,
or the built-in telemetry endpoint,
checked against a ``tomlkit`` parse, and a
candidate is published only after ``load_settings``'s own validation accepts it. An update that
turns telemetry on first runs the telemetry start preflight, so it never writes a setting that
would stop the next start.

Every function blocks (file locks and fsync); call it off the event loop.
The serve adapter adds the restart report (``resource_protocol.restart_report``).
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.exceptions import ParseError, TOMLKitError

from .._unix_permissions import Absent, private_dir
from ..core.session_files import (
    SessionError,
    flock_with_deadline,
    open_session_file,
    read_session_file,
    require_off_loop_lock,
    write_session_file,
)
from ..telemetry import OTLP_URL
from .settings import (
    CODEX_PROXY_VERSION,
    SETTINGS_FILENAME,
    LoadedSettings,
    Settings,
    load_settings,
    validate_home_settings,
)

LOCK_NAME = f"{SETTINGS_FILENAME}.lock"
LOCK_SECONDS = 0.25
_REVISION = re.compile(r"sha256:[0-9a-f]{64}\Z")
_HEADER = re.compile(rb"[ \t]*\[")  # a table or array-of-tables header line
_OTEL_HEADER = re.compile(rb"""[ \t]*\[[ \t]*(?:otel|"otel"|'otel')[ \t]*\][ \t]*(?:#[^\r\n]*)?\r?\n?\Z""")
_KEY = rb"""[ \t]*(?:endpoint|"endpoint"|'endpoint')[ \t]*="""
_ENDPOINT = re.compile(_KEY)
_DOTTED = re.compile(rb"""[ \t]*(?:otel|"otel"|'otel')[ \t]*\.""" + _KEY)


_YOLO_KEY = re.compile(rb"""[ \t]*(?:yolo|"yolo"|'yolo')[ \t]*=""")


class HomeSettingsError(Exception):
    """A refused read or update; ``code`` is the wire ``data.code``, ``data`` its extra fields."""

    def __init__(self, code: str, **data: object) -> None:
        super().__init__(code)
        self.code = code
        self.data = data


def get(home: Path) -> dict[str, Any]:
    """The safe projection of ``home``'s settings and their revision."""
    raw = _read_home(home)
    try:
        settings, home_yolo = _project(raw, home)
    except HomeSettingsError:
        settings = {
            "telemetry": {"source": "unknown", "editable": False},
            "approval": {"default": "unknown"},
            "vim": {"default": "unknown"},
        }
        return {"revision": _revision(raw), "settings": settings, "settings_malformed": True}
    return {"revision": _revision(raw), "settings": settings, "settings_malformed": False, "home_yolo": home_yolo}


def update(home: Path, expected_revision: object, changes: object) -> dict[str, Any]:
    """Apply ``changes`` if the file still has ``expected_revision``."""
    key, value = _parse_changes(expected_revision, changes, allow_provider=True)
    if key == "telemetry.enabled" and value:
        _require_telemetry_can_start()
    require_off_loop_lock("home settings")
    directory = private_dir(home, create=True)
    assert not isinstance(directory, Absent)
    with directory:
        home_fd = directory.fd
        with _unsafe_file_errors():
            lock_fd = open_session_file(home_fd, LOCK_NAME, os.O_RDWR | os.O_CREAT)
        try:
            if not flock_with_deadline(lock_fd, LOCK_SECONDS):
                raise HomeSettingsError("settings_busy", retryable=True)
            raw = _read(home_fd)
            if _revision(raw) != expected_revision:
                raise HomeSettingsError("stale_revision", current_revision=_revision(raw))
            try:
                current, home_yolo = _project(raw, home)
            except HomeSettingsError:
                if key == "approval.default" and _duplicate_yolo(raw):
                    raise HomeSettingsError("custom_home_setting") from None
                raise
            if key == "approval.default":
                candidate = raw if current["approval"]["default"] == value else _with_bool(raw, "yolo", value == "allow")
            elif key == "vim.default":
                assert type(value) is bool
                candidate = raw if current["vim"]["default"] == value else _with_bool(raw, "vim_mode", value)
            elif key == "provider":
                assert isinstance(value, str)
                candidate = _with_provider(raw, value)
            else:
                telemetry = current["telemetry"]
                if telemetry["source"] == "custom":
                    raise HomeSettingsError("custom_home_setting")
                candidate = raw if telemetry["enabled"] == value else _with_telemetry(raw, value is True)
            changed = candidate != raw
            if changed:
                current, home_yolo = _project(candidate, home)
                if key == "approval.default" and current["approval"]["default"] != value:
                    raise HomeSettingsError("custom_home_setting")
                write_session_file(home_fd, SETTINGS_FILENAME, candidate)
        finally:
            os.close(lock_fd)  # closing the descriptor releases the lock
        return {
            "revision": _revision(candidate), "settings": current, "home_yolo": home_yolo,
            "applied_key": key, "changed": changed,
            **({"provider": _known_provider(candidate, home)} if key == "provider" else {}),
        }


def _require_telemetry_can_start() -> None:
    """Refuse an on that would stop zeta's next start: the start runs the same preflight."""
    from ..telemetry import TelemetryError
    from ..telemetry.runtime import preflight

    try:
        preflight()
    except TelemetryError as exc:
        raise HomeSettingsError("telemetry_unavailable", detail=str(exc)) from None


def parse_changes(expected_revision: object, changes: object) -> tuple[str, bool | str]:
    """Validate the home-settings v1 wire allowlist (not onboarding's CAS)."""
    return _parse_changes(expected_revision, changes, allow_provider=False)


def _parse_changes(expected_revision: object, changes: object, *, allow_provider: bool) -> tuple[str, bool | str]:
    if type(expected_revision) is not str or _REVISION.fullmatch(expected_revision) is None:
        raise HomeSettingsError("invalid_params")
    if type(changes) is not list or len(changes) != 1:
        raise HomeSettingsError("invalid_params")
    change = changes[0]
    if type(change) is not dict or change.keys() != {"key", "value"}:
        raise HomeSettingsError("invalid_params")
    key, value = change["key"], change["value"]
    if key in ("telemetry.enabled", "vim.default") and type(value) is bool:
        return key, value
    if key == "approval.default" and type(value) is str and value in ("ask", "allow"):
        return key, value
    if allow_provider and key == "provider" and type(value) is str and value in ("claude", "codex", "ollama"):
        return key, value
    raise HomeSettingsError("invalid_params")


def _revision(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@contextmanager
def _unsafe_file_errors() -> Iterator[None]:
    """Report a link, FIFO, or shared file as ``settings_unsafe``; keep a missing file."""
    try:
        yield
    except FileNotFoundError:
        raise
    except SessionError:
        raise HomeSettingsError("settings_unsafe") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise HomeSettingsError("settings_unsafe") from None
        raise


def _read(home_fd: int) -> bytes:
    try:
        with _unsafe_file_errors():
            return read_session_file(home_fd, SETTINGS_FILENAME)
    except FileNotFoundError:
        return b""


def _read_home(home: Path) -> bytes:
    directory = private_dir(home, create=False)
    if isinstance(directory, Absent):
        return b""
    with directory:
        return _read(directory.fd)


def read_settings(home: Path) -> Settings:
    """Read validated home settings without taking a write lock."""
    return validate_home_settings(_read_home(home), home)


def load_launch_settings(home: Path, project_dir: Path) -> LoadedSettings:
    """Layer settings using the exact bytes from the checked global-file open."""
    return load_settings(home=home, project_dir=project_dir, home_bytes=_read_home(home))


def _project(raw: bytes, home: Path) -> tuple[dict[str, Any], bool | None]:
    try:
        settings = validate_home_settings(raw, home)
    except (ValueError, TypeError):
        raise HomeSettingsError("settings_malformed") from None
    return {
        "telemetry": telemetry_projection(settings),
        "approval": {"default": "allow" if settings.yolo else "ask"},
        "vim": {"default": settings.vim_mode is not False},
    }, settings.yolo


def _known_provider(raw: bytes, home: Path) -> str | None:
    return validate_home_settings(raw, home).provider


def _with_provider(raw: bytes, provider: str) -> bytes:
    # The global provider is a fill-once default, never a replacement. Check
    # key presence in the original document, even if settings ignored its value.
    if "provider" in _document(raw):
        return raw
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    return f'provider = "{provider}"'.encode() + newline + raw


def _duplicate_yolo(raw: bytes) -> bool:
    """Distinguish an ambiguous top-level assignment from other malformed TOML."""
    lines = raw.splitlines(keepends=True)
    try:
        tomlkit.parse(raw.decode("utf-8"))
    except ParseError as exc:
        i = exc.line - 1
        return (
            str(exc).startswith('Key "yolo" already exists.')
            and 0 <= i < _first_table(lines, 0)
            and _YOLO_KEY.match(lines[i]) is not None
        )
    except (TOMLKitError, UnicodeDecodeError):
        pass
    return False


def _with_bool(raw: bytes, name: str, enabled: bool) -> bytes:
    """Set one top-level boolean in place, or insert it before the first table."""
    expected = _document(raw)
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.splitlines(keepends=True)
    first_table = _first_table(lines, 0)
    assignment = re.compile(rb"[ \t]*" + name.encode() + rb"[ \t]*=[ \t]*(true|false)[ \t]*(?:#[^\r\n]*)?\r?\n?\Z")
    matches = [(i, m) for i, line in enumerate(lines[:first_table]) if (m := assignment.fullmatch(line))]
    value = b"true" if enabled else b"false"
    if name in expected:
        if len(matches) != 1 or type(expected[name]) is not bool:
            raise HomeSettingsError("custom_home_setting")
        i, match = matches[0]
        lines[i] = lines[i][: match.start(1)] + value + lines[i][match.end(1) :]
    else:
        if matches:
            raise HomeSettingsError("custom_home_setting")
        line = name.encode() + b" = " + value
        if first_table < len(lines) or raw.endswith(b"\n"):
            line += newline
        elif raw:
            line = newline + line
        lines.insert(first_table, line)
    candidate = b"".join(lines)
    expected[name] = enabled
    try:
        if _document(candidate) == expected:
            return candidate
    except HomeSettingsError:
        pass
    raise HomeSettingsError("custom_home_setting")


def codex_proxy_projection(settings: Settings) -> dict[str, Any]:
    return {
        "configured": settings.codex_proxy is not None,
        "executable_policy": "absolute_path",
        "integrity_policy": "sha256",
        "version_policy": f"exact:{CODEX_PROXY_VERSION}",
        "account_policy": "explicit_per_command",
        "restart_required": True,
    }


def telemetry_projection(settings: Settings) -> dict[str, Any]:
    endpoint = settings.otel_endpoint
    if endpoint is None:
        telemetry = {"enabled": False, "source": "off", "editable": True}
    elif endpoint == OTLP_URL:
        telemetry = {"enabled": True, "source": "builtin", "editable": True}
    else:
        telemetry = {"enabled": True, "source": "custom", "editable": False}
    return telemetry


def _with_telemetry(raw: bytes, enabled: bool) -> bytes:
    """Add or remove only the built-in endpoint line; every other byte stays as it was.

    With an ``[otel]`` table, on inserts ``endpoint`` under its header and off removes that line;
    the header is never added or removed. Without one, on inserts a top-level
    ``otel.endpoint`` line before the first table (or at the end) and off removes it, so
    on-then-off restores the exact bytes. Line endings and the trailing-newline state are kept.
    Each edit must parse to the same document as the requested change, else the layout (an
    inline table, a line inside a multiline string) is refused as a hand-configured setting.
    """
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    unterminated = bool(raw) and not raw.endswith(b"\n")
    lines = (raw + newline if unterminated else raw).splitlines(keepends=True)
    expected = _document(raw, enabled)
    for edited in _on_edits(lines, newline) if enabled else _off_edits(lines):
        candidate = b"".join(edited)
        if unterminated and candidate.endswith(newline):
            candidate = candidate[: -len(newline)]
        try:
            if _document(candidate) == expected:
                return candidate
        except HomeSettingsError:
            pass  # the edit does not parse here; try the next one
    raise HomeSettingsError("custom_home_setting")


def _on_edits(lines: list[bytes], newline: bytes) -> list[list[bytes]]:
    """Insert the endpoint under an ``[otel]`` header, or as a dotted line before the first table."""
    value = b' = "' + OTLP_URL.encode() + b'"' + newline
    headers = [i for i, line in enumerate(lines) if _OTEL_HEADER.match(line)]
    if headers:
        return [lines[: i + 1] + [b"endpoint" + value] + lines[i + 1 :] for i in headers]
    first = _first_table(lines, 0)
    return [lines[:first] + [b"otel.endpoint" + value] + lines[first:]]


def _off_edits(lines: list[bytes]) -> list[list[bytes]]:
    """Remove one endpoint line: a top-level dotted one, or one inside an ``[otel]`` table."""
    found = [i for i in range(_first_table(lines, 0)) if _DOTTED.match(lines[i])]
    for header in (i for i, line in enumerate(lines) if _OTEL_HEADER.match(line)):
        found += [i for i in range(header + 1, _first_table(lines, header + 1)) if _ENDPOINT.match(lines[i])]
    return [lines[:i] + lines[i + 1 :] for i in found]


def _first_table(lines: list[bytes], start: int) -> int:
    return next((i for i in range(start, len(lines)) if _HEADER.match(lines[i])), len(lines))


def _document(raw: bytes, enabled: bool | None = None) -> dict[str, Any]:
    """``raw`` as plain data, with the endpoint set (``enabled``) or removed, and no empty ``otel``."""
    try:
        document = tomlkit.parse(raw.decode("utf-8")).unwrap()
    except (TOMLKitError, UnicodeDecodeError):
        raise HomeSettingsError("settings_malformed") from None
    if enabled is not None and isinstance(document.get("otel", {}), dict):
        otel = document.setdefault("otel", {})
        if enabled:
            otel["endpoint"] = OTLP_URL
        else:
            otel.pop("endpoint", None)
    if document.get("otel") == {}:
        del document["otel"]
    return document

