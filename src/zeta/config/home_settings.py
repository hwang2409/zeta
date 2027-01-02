"""The one writer of the home ``settings.toml``: safe reads and compare-and-set updates.

A client sees an allowlisted projection plus ``revision``, the SHA-256 of the exact file bytes
(an absent file hashes as empty bytes). An update names that revision; it takes the sibling
``settings.toml.lock``, rereads the bytes under the lock, and refuses a stale revision, so an edit
finished before the reread is never lost. The lock serializes zeta writers only; an editor that
writes after the reread is not stopped. The edit touches only top-level ``provider``, ``yolo``, or the built-in telemetry endpoint,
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
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.exceptions import ParseError, TOMLKitError
from tomlkit.items import InlineTable

from .._unix_permissions import Absent, private_dir
from ..core.approval import parse_approval_rule
from ..core.session_files import (
    SessionError,
    flock_with_deadline,
    open_session_file,
    read_session_file,
    require_off_loop_lock,
    write_session_file,
)
from ..models.catalog import OpenAIModelName, known_model_names
from ..models.classes import PACKAGED_MODEL_CLASSES, is_valid_model_class_name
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
MAX_APPROVAL_RULES = 200
MAX_APPROVAL_RULE_CHARS = 512
APPROVAL_RULE_LISTS = ("allow", "ask", "deny")
_APPROVAL_RULE_KEYS = frozenset(f"approval.rules.{name}" for name in APPROVAL_RULE_LISTS)
_REVISION = re.compile(r"sha256:[0-9a-f]{64}\Z")
_HEADER = re.compile(rb"[ \t]*\[")  # a table or array-of-tables header line
_OTEL_HEADER = re.compile(rb"""[ \t]*\[[ \t]*(?:otel|"otel"|'otel')[ \t]*\][ \t]*(?:#[^\r\n]*)?\r?\n?\Z""")
_KEY = rb"""[ \t]*(?:endpoint|"endpoint"|'endpoint')[ \t]*="""
_ENDPOINT = re.compile(_KEY)
_DOTTED = re.compile(rb"""[ \t]*(?:otel|"otel"|'otel')[ \t]*\.""" + _KEY)


_YOLO_KEY = re.compile(rb"""[ \t]*(?:yolo|"yolo"|'yolo')[ \t]*=""")
_YOLO = re.compile(rb"[ \t]*yolo[ \t]*=[ \t]*(true|false)[ \t]*(?:#[^\r\n]*)?\r?\n?\Z")


class HomeSettingsError(Exception):
    """A refused read or update; ``code`` is the wire ``data.code``, ``data`` its extra fields."""

    def __init__(self, code: str, **data: object) -> None:
        super().__init__(code)
        self.code = code
        self.data = data


def get(home: Path, *, include_model: bool = False, include_rules: bool = False) -> dict[str, Any]:
    """The safe projection of ``home``'s settings and their revision."""
    raw = _read_home(home)
    try:
        settings, home_yolo, _ = _project(raw, home, include_model=include_model, include_rules=include_rules)
    except HomeSettingsError:
        approval: dict[str, Any] = {"default": "unknown"}
        if include_rules:
            approval["rules"] = {"allow": [], "ask": [], "deny": []}
        settings = {
            "telemetry": {"source": "unknown", "editable": False},
            "approval": approval,
        }
        if include_model:
            settings["model"] = {"default": None, "class": None, "classes": []}
        return {"revision": _revision(raw), "settings": settings, "settings_malformed": True}
    return {"revision": _revision(raw), "settings": settings, "settings_malformed": False, "home_yolo": home_yolo}


def update(
    home: Path,
    expected_revision: object,
    changes: object,
    *,
    allow_model: bool = True,
    allow_rules: bool = True,
    include_model: bool = False,
    include_rules: bool = False,
) -> dict[str, Any]:
    """Apply ``changes`` if the file still has ``expected_revision``."""
    key, value = _parse_changes(
        expected_revision, changes,
        allow_provider=True, allow_model=allow_model, allow_rules=allow_rules,
    )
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
                current, home_yolo, current_settings = _project(
                    raw, home, include_model=include_model, include_rules=include_rules,
                )
            except HomeSettingsError:
                if key == "approval.default" and _duplicate_yolo(raw):
                    raise HomeSettingsError("custom_home_setting") from None
                raise
            if key == "approval.default":
                candidate = raw if current["approval"]["default"] == value else _with_yolo(raw, value == "allow")
            elif key == "provider":
                assert isinstance(value, str)
                candidate = _with_provider(raw, value)
            elif key == "model.default":
                if value is not None:
                    assert isinstance(value, str)
                    _require_catalog_model(value, current_settings)
                candidate = _with_top_string(raw, "model", value)
            elif key == "model.class":
                if value is not None:
                    assert isinstance(value, str)
                    if value not in _known_model_classes(current_settings):
                        raise HomeSettingsError("invalid_params")
                candidate = _with_top_string(raw, "model_class", value)
            elif key in _APPROVAL_RULE_KEYS:
                assert isinstance(value, list)
                candidate = _with_approval_rules(raw, key.rsplit(".", 1)[1], value)
            else:
                telemetry = current["telemetry"]
                if telemetry["source"] == "custom":
                    raise HomeSettingsError("custom_home_setting")
                candidate = raw if telemetry["enabled"] == value else _with_telemetry(raw, value is True)
            changed = candidate != raw
            if changed:
                current, home_yolo, updated_settings = _project(
                    candidate, home, include_model=include_model, include_rules=include_rules,
                )
                if key == "approval.default" and current["approval"]["default"] != value:
                    raise HomeSettingsError("custom_home_setting")
                if key == "model.default" and updated_settings.model != value:
                    raise HomeSettingsError("custom_home_setting")
                if key == "model.class" and updated_settings.model_class != value:
                    raise HomeSettingsError("custom_home_setting")
                if key in _APPROVAL_RULE_KEYS:
                    list_name = key.rsplit(".", 1)[1]
                    if getattr(updated_settings, f"approval_{list_name}") != tuple(value):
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


def parse_changes(
    expected_revision: object,
    changes: object,
    *,
    allow_model: bool = False,
    allow_rules: bool = False,
) -> tuple[str, Any]:
    """Validate the home-settings wire allowlist (not onboarding's CAS)."""
    return _parse_changes(
        expected_revision, changes,
        allow_provider=False, allow_model=allow_model, allow_rules=allow_rules,
    )


def _parse_changes(
    expected_revision: object,
    changes: object,
    *,
    allow_provider: bool,
    allow_model: bool = False,
    allow_rules: bool = False,
) -> tuple[str, Any]:
    if type(expected_revision) is not str or _REVISION.fullmatch(expected_revision) is None:
        raise HomeSettingsError("invalid_params")
    if type(changes) is not list or len(changes) != 1:
        raise HomeSettingsError("invalid_params")
    change = changes[0]
    if type(change) is not dict or change.keys() != {"key", "value"}:
        raise HomeSettingsError("invalid_params")
    key, value = change["key"], change["value"]
    if key == "telemetry.enabled" and type(value) is bool:
        return key, value
    if key == "approval.default" and type(value) is str and value in ("ask", "allow"):
        return key, value
    if allow_provider and key == "provider" and type(value) is str and value in ("claude", "codex", "ollama"):
        return key, value
    if allow_model and key == "model.default":
        if value is None:
            return key, None
        if type(value) is str and _is_catalog_model_candidate(value):
            return key, value
    if allow_model and key == "model.class" and (
        value is None or (type(value) is str and is_valid_model_class_name(value))
    ):
        return key, value
    if allow_rules and key in _APPROVAL_RULE_KEYS:
        if type(value) is not list or len(value) > MAX_APPROVAL_RULES:
            raise HomeSettingsError("invalid_params")
        for index, item in enumerate(value):
            if type(item) is not str:
                raise HomeSettingsError("invalid_params")
            if len(item) > MAX_APPROVAL_RULE_CHARS:
                raise HomeSettingsError("invalid_params", reason="invalid_rule", index=index)
            try:
                parse_approval_rule(item)
            except ValueError:
                raise HomeSettingsError("invalid_params", reason="invalid_rule", index=index) from None
        return key, list(value)
    raise HomeSettingsError("invalid_params")


def _is_catalog_model_candidate(value: str) -> bool:
    if not value or len(value) > 600:
        return False
    if value.startswith("openai:"):
        try:
            OpenAIModelName.parse(value)
        except ValueError:
            return False
        return True
    return value in known_model_names(include_openai=False)


def _require_catalog_model(value: str, settings: Settings) -> None:
    if value.startswith("openai:"):
        try:
            parsed = OpenAIModelName.parse(value)
        except ValueError:
            raise HomeSettingsError("invalid_params") from None
        endpoint = settings.openai_endpoints.get(parsed.profile)
        if endpoint is None or (
            value not in known_model_names(include_openai=True)
            and parsed.remote_id not in endpoint.models
        ):
            raise HomeSettingsError("invalid_params")
        return
    if value not in known_model_names(include_openai=False):
        raise HomeSettingsError("invalid_params")


def _known_model_classes(settings: Settings) -> list[str]:
    return list(dict.fromkeys((*(settings.model_classes or {}), *PACKAGED_MODEL_CLASSES)))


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


def _project(
    raw: bytes, home: Path, *, include_model: bool = False, include_rules: bool = False,
) -> tuple[dict[str, Any], bool | None, Settings]:
    try:
        settings = validate_home_settings(raw, home)
    except (ValueError, TypeError):
        raise HomeSettingsError("settings_malformed") from None
    approval: dict[str, Any] = {"default": "allow" if settings.yolo else "ask"}
    if include_rules:
        approval["rules"] = {
            "allow": list(settings.approval_allow),
            "ask": list(settings.approval_ask),
            "deny": list(settings.approval_deny),
        }
    projected: dict[str, Any] = {
        "telemetry": telemetry_projection(settings),
        "approval": approval,
    }
    if include_model:
        projected["model"] = {
            "default": settings.model,
            "class": settings.model_class,
            "classes": _known_model_classes(settings),
        }
    return projected, settings.yolo, settings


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


def _with_yolo(raw: bytes, enabled: bool) -> bytes:
    expected = _document(raw)
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.splitlines(keepends=True)
    first_table = _first_table(lines, 0)
    matches = [(i, m) for i, line in enumerate(lines[:first_table]) if (m := _YOLO.fullmatch(line))]
    value = b"true" if enabled else b"false"
    if "yolo" in expected:
        if len(matches) != 1 or type(expected["yolo"]) is not bool:
            raise HomeSettingsError("custom_home_setting")
        i, match = matches[0]
        lines[i] = lines[i][: match.start(1)] + value + lines[i][match.end(1) :]
    else:
        if matches:
            raise HomeSettingsError("custom_home_setting")
        assignment = b"yolo = " + value
        if first_table < len(lines) or raw.endswith(b"\n"):
            assignment += newline
        elif raw:
            assignment = newline + assignment
        lines.insert(first_table, assignment)
    candidate = b"".join(lines)
    expected["yolo"] = enabled
    try:
        if _document(candidate) == expected:
            return candidate
    except HomeSettingsError:
        pass
    raise HomeSettingsError("custom_home_setting")


def _with_top_string(raw: bytes, key: str, value: str | None) -> bytes:
    """Set or remove one ordinary top-level string key; every other byte stays as it was."""
    expected = _document(raw)
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    unterminated = bool(raw) and not raw.endswith(b"\n")
    lines = (raw + newline if unterminated else raw).splitlines(keepends=True)
    first_table = _first_table(lines, 0)
    pattern = re.compile(
        rb"[ \t]*" + key.encode() + rb"""[ \t]*=[ \t]*("(?:[^"\\\r\n]|\\.)*"|'[^'\r\n]*')[ \t]*(?:#[^\r\n]*)?\r?\n?\Z"""
    )
    matches = [(i, m) for i, line in enumerate(lines[:first_table]) if (m := pattern.fullmatch(line))]
    if value is None:
        if key not in expected:
            return raw
        if len(matches) != 1 or type(expected[key]) is not str:
            raise HomeSettingsError("custom_home_setting")
        del lines[matches[0][0]]
        expected.pop(key)
    else:
        encoded = json.dumps(value, ensure_ascii=False).encode("utf-8")
        if key in expected:
            if expected[key] == value:
                return raw
            if len(matches) != 1 or type(expected[key]) is not str:
                raise HomeSettingsError("custom_home_setting")
            i, match = matches[0]
            lines[i] = lines[i][: match.start(1)] + encoded + lines[i][match.end(1) :]
        else:
            if matches:
                raise HomeSettingsError("custom_home_setting")
            lines.insert(first_table, key.encode() + b" = " + encoded + newline)
        expected[key] = value
    candidate = b"".join(lines)
    if unterminated and candidate.endswith(newline):
        candidate = candidate[: -len(newline)]
    try:
        if _document(candidate) == expected:
            return candidate
    except HomeSettingsError:
        pass
    raise HomeSettingsError("custom_home_setting")


def _with_approval_rules(raw: bytes, list_name: str, rules: list[str]) -> bytes:
    """Replace one ``[approval].<list_name>`` array while preserving unrelated bytes."""
    expected = _document(raw)
    existing_table = expected.get("approval")
    if existing_table is not None and not isinstance(existing_table, dict):
        raise HomeSettingsError("custom_home_setting")
    if not rules and (existing_table is None or list_name not in existing_table):
        return raw
    if isinstance(existing_table, dict) and existing_table.get(list_name) == rules:
        return raw
    newline = "\r\n" if b"\r\n" in raw else "\n"
    try:
        doc = tomlkit.parse(raw.decode("utf-8"))
    except (TOMLKitError, UnicodeDecodeError):
        raise HomeSettingsError("settings_malformed") from None
    arr = tomlkit.array()
    for rule in rules:
        arr.append(rule)
    if "approval" not in doc:
        snippet_doc = tomlkit.document()
        table = tomlkit.table()
        table[list_name] = arr
        snippet_doc["approval"] = table
        snippet = snippet_doc.as_string()
        if newline == "\r\n":
            snippet = snippet.replace("\r\n", "\n").replace("\n", "\r\n")
        if not raw:
            candidate = snippet.encode("utf-8")
        else:
            sep = "" if raw.endswith(b"\n") else newline
            candidate = raw + (sep + snippet).encode("utf-8")
            if not raw.endswith(b"\n") and candidate.endswith(newline.encode("utf-8")):
                candidate = candidate[: -len(newline.encode("utf-8"))]
    else:
        table = doc["approval"]
        if not isinstance(table, Mapping):
            raise HomeSettingsError("custom_home_setting")
        if not isinstance(table, InlineTable) and list_name not in table:
            arr.trivia.trail = newline
        try:
            table[list_name] = arr
            candidate = doc.as_string().encode("utf-8")
        except (TOMLKitError, TypeError):
            raise HomeSettingsError("custom_home_setting") from None
    expected.setdefault("approval", {})[list_name] = list(rules)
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

