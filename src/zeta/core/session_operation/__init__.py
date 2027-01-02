"""Private durable identity and generation proof for session creation."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from ...protocol import MAX_FRAME_BYTES
from ...storage_format import ACCEPTED_KEY_SETS
from ..session_files import SessionError, SessionInUseError, session_root
from ..session_tree_budget import (
    BudgetError,
    BudgetLimits,
    BudgetWindowPolicy,
    resident_config_allowed,
)

OPERATION_FILE = "new-session-operation.json"
NEW_SESSION_OPERATION_CANONICAL_OVERHEAD = 16_384
MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES = MAX_FRAME_BYTES + NEW_SESSION_OPERATION_CANONICAL_OVERHEAD
_SETTINGS_KEYS = frozenset({"provider", "model", "cwd", "approval_mode", "session_tree_budget"})
_WINDOW = "session_tree_budget_window"
_ARTIFACT_KEYS = {1: ACCEPTED_KEY_SETS["zeta.new_session_operation_v1"],
                  2: ACCEPTED_KEY_SETS["zeta.new_session_operation_v2"]}
_SETTINGS_V2 = ACCEPTED_KEY_SETS["zeta.new_session_operation_initial_settings_v2"]
_BUDGET_KEYS = frozenset({"request_limit", "token_limit", "provider_turn_limit"})


class SessionOperationConflictError(SessionError):
    pass


class SessionOperationCollisionError(SessionError):
    pass


class SessionOperationSettingsTooLargeError(SessionError):
    pass


class SessionGenerationChangedError(SessionInUseError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _parse_operation_window(
    raw_window: object, limits: BudgetLimits,
) -> tuple[BudgetWindowPolicy, int | None]:
    assignment_limit: int | None = None
    if type(raw_window) is dict and "assignment_limit" in raw_window:
        assignment_limit = raw_window["assignment_limit"]
        if assignment_limit is None:
            raise BudgetError("invalid resident session tree budget configuration")
        window_map: object = {k: v for k, v in raw_window.items() if k != "assignment_limit"}
    else:
        window_map = raw_window
    policy = BudgetWindowPolicy.from_mapping(window_map)
    if not resident_config_allowed(limits, policy, assignment_limit):
        raise BudgetError("invalid resident session tree budget configuration")
    return policy, assignment_limit


@dataclass(frozen=True, slots=True)
class OperationIdentity:
    operation_digest: str
    request_identity_digest: str
    version: int = 1

    @property
    def session_id(self) -> str:
        return self.operation_digest[:32]

    @classmethod
    def from_wire(cls, operation_id: str, params: Mapping[str, object]) -> OperationIdentity:
        try:
            raw = operation_id.encode("utf-8") if isinstance(operation_id, str) else b""
        except UnicodeError:
            raise ValueError("operation ID must be strict UTF-8") from None
        if not 1 <= len(raw) <= 128:
            raise ValueError("operation ID must be 1–128 UTF-8 bytes")
        version = 2 if _WINDOW in params else 1
        identity = {"version": version}
        if version == 2:
            try:
                limits = BudgetLimits.from_mapping(params.get("session_tree_budget"))
                policy, assignment_limit = _parse_operation_window(params[_WINDOW], limits)
            except BudgetError:
                raise ValueError("invalid session tree budget window configuration") from None
            window_wire = policy.to_wire()
            if assignment_limit is not None:
                window_wire = {**window_wire, "assignment_limit": assignment_limit}
            identity[_WINDOW] = {"present": True, "value": window_wire}
        for key in _SETTINGS_KEYS:
            if key not in params:
                identity[key] = {"present": False}
                continue
            value = params[key]
            if value is not None:
                if key == "session_tree_budget":
                    value = asdict(BudgetLimits.from_mapping(value))
                elif (not isinstance(value, str) or not value
                      or (key == "approval_mode" and value not in ("ask", "allow", "deny"))):
                    raise ValueError(f"invalid {key}")
            identity[key] = {"present": True, "value": value}
        for key in ("profile", "model_class"):
            if key not in params:
                continue
            value = params[key]
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"invalid {key}")
            identity[key] = {"present": True, "value": value}
        try:
            wire = _canonical(identity)
        except UnicodeError:
            raise ValueError("session request must be strict UTF-8") from None
        return cls(
            hashlib.sha256(b"zeta.new_session.operation_id.v1\0" + raw).hexdigest(),
            hashlib.sha256(f"zeta.new_session.request-identity.v{version}\0".encode() + wire).hexdigest(),
            version,
        )


@dataclass(frozen=True, slots=True)
class InitialSessionSettings:
    provider: str
    model: str
    cwd: str
    approval_mode: str
    session_tree_budget: BudgetLimits | None = None
    session_tree_budget_window: BudgetWindowPolicy | None = None
    assignment_limit: int | None = None


@dataclass(frozen=True, slots=True)
class OperationArtifact:
    identity: OperationIdentity
    settings: InitialSessionSettings
    state: str

    def encode(self) -> bytes:
        settings = asdict(self.settings)
        policy = self.settings.session_tree_budget_window
        assignment_limit = settings.pop("assignment_limit")
        if self.identity.version == 1 and policy is None and assignment_limit is None:
            del settings[_WINDOW]
        elif self.identity.version == 2 and policy is not None and self.settings.session_tree_budget is not None:
            window_wire = policy.to_wire()
            if assignment_limit is not None:
                if not resident_config_allowed(self.settings.session_tree_budget, policy, assignment_limit):
                    raise ValueError("invalid operation settings version")
                window_wire = {**window_wire, "assignment_limit": assignment_limit}
            settings[_WINDOW] = window_wire
        else:
            raise ValueError("invalid operation settings version")
        data = _canonical({**asdict(self.identity), "initial_settings": settings,
                           "initial_settings_state": self.state})
        if len(data) > MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES:
            raise SessionOperationSettingsTooLargeError("initial session settings exceed the artifact limit")
        return data


def _decode_operation(data):
    """Closed, canonical schema shared with the standalone SSH scripts."""
    row = json.loads(data)
    version = row.get("version") if type(row) is dict else None
    if (type(version) is not int or version not in (1, 2)
            or row.keys() != _ARTIFACT_KEYS[version]
            or row["initial_settings_state"] not in ("pending", "complete")):
        raise ValueError("invalid operation record")
    for key in ("operation_digest", "request_identity_digest"):
        digest = row[key]
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid operation digest")
    settings = row["initial_settings"]
    if (type(settings) is not dict or settings.keys() != (_SETTINGS_V2 if version == 2 else _SETTINGS_KEYS)
            or not all(type(settings[k]) is str and settings[k] for k in ("provider", "model", "cwd"))
            or not os.path.isabs(settings["cwd"])
            or settings["approval_mode"] not in ("ask", "allow", "deny")):
        raise ValueError("invalid operation settings")
    budget = settings["session_tree_budget"]
    if budget is not None and (type(budget) is not dict or budget.keys() != _BUDGET_KEYS
                               or not all(type(v) is int and 1 <= v < 2**63 for v in budget.values())):
        raise ValueError("invalid operation budget")
    if version == 2:
        if budget is None:  # non-null limits already passed the closed budget check above
            raise ValueError("invalid operation window configuration")
        try:
            _parse_operation_window(settings[_WINDOW], BudgetLimits.from_mapping(budget))
        except BudgetError:
            raise ValueError("invalid operation window configuration") from None
    if _canonical(row) != data:
        raise ValueError("noncanonical operation record")
    return row


def _read_operation(directory_fd):
    """Read the bounded record and capture the identity of the actual inode read."""
    try:
        fd = os.open(OPERATION_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     dir_fd=directory_fd)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_size > MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES):
            raise ValueError("unsafe session operation record")
        data = stream.read(MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES + 1)
        if len(data) > MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES:
            raise ValueError("oversized session operation record")
        return _decode_operation(data), info, data


@dataclass(frozen=True, slots=True)
class SessionGeneration:
    session_id: str
    directory: tuple[int, int]
    artifact: tuple[int, int, str, str] | None


def read_operation(session_id: str, fd: int) -> tuple[SessionGeneration, OperationArtifact | None]:
    directory = os.fstat(fd)
    token = SessionGeneration(session_id, (directory.st_dev, directory.st_ino), None)
    try:
        record = _read_operation(fd)
    except (OSError, ValueError, RecursionError):
        raise SessionError("invalid or unsafe session operation record") from None
    if record is None:
        return token, None
    row, info, data = record
    settings = row["initial_settings"]
    if settings["session_tree_budget"] is not None:
        settings["session_tree_budget"] = BudgetLimits.from_mapping(settings["session_tree_budget"])
    assignment_limit: int | None = None
    if row["version"] == 2:
        raw_window = settings[_WINDOW]
        if "assignment_limit" in raw_window:
            assignment_limit = raw_window["assignment_limit"]
            raw_window = {k: v for k, v in raw_window.items() if k != "assignment_limit"}
        settings[_WINDOW] = BudgetWindowPolicy.from_mapping(raw_window)
    settings["assignment_limit"] = assignment_limit
    state = row["initial_settings_state"]
    return (
        SessionGeneration(session_id, token.directory,
                          (info.st_dev, info.st_ino, hashlib.sha256(data).hexdigest(), state)),
        OperationArtifact(OperationIdentity(row["operation_digest"], row["request_identity_digest"], row["version"]),
                          InitialSessionSettings(**settings), state),
    )


def operation_artifact_token(session_id: str, directory_fd: int) -> tuple:
    """Identify the operation record, or the unreadable file in its place, for a delete recheck."""
    try:
        generation, _ = read_operation(session_id, directory_fd)
        return (generation.artifact,)
    except SessionError:
        try:
            info = os.stat(OPERATION_FILE, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            return (None,)
        return (info.st_dev, info.st_ino, info.st_ctime_ns)


def prove_directory(root: Path, session_id: str, fd: int) -> None:
    try:
        with session_root(root) as root_fd:
            entry = os.stat(session_id, dir_fd=root_fd, follow_symlinks=False)
            if os.path.samestat(entry, os.fstat(fd)):
                return
    except FileNotFoundError:
        pass
    raise SessionGenerationChangedError("session generation changed; retry")
