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
from ..session_tree_budget import BudgetLimits

OPERATION_FILE = "new-session-operation.json"
NEW_SESSION_OPERATION_CANONICAL_OVERHEAD = 16_384
MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES = MAX_FRAME_BYTES + NEW_SESSION_OPERATION_CANONICAL_OVERHEAD
_SETTINGS_KEYS = frozenset({"provider", "model", "cwd", "approval_mode", "session_tree_budget"})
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


@dataclass(frozen=True, slots=True)
class OperationIdentity:
    operation_digest: str
    request_identity_digest: str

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
        identity = {"version": 1}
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
        try:
            wire = _canonical(identity)
        except UnicodeError:
            raise ValueError("session request must be strict UTF-8") from None
        return cls(
            hashlib.sha256(b"zeta.new_session.operation_id.v1\0" + raw).hexdigest(),
            hashlib.sha256(b"zeta.new_session.request-identity.v1\0" + wire).hexdigest(),
        )


@dataclass(frozen=True, slots=True)
class InitialSessionSettings:
    provider: str
    model: str
    cwd: str
    approval_mode: str
    session_tree_budget: BudgetLimits | None = None


@dataclass(frozen=True, slots=True)
class OperationArtifact:
    identity: OperationIdentity
    settings: InitialSessionSettings
    state: str

    def encode(self) -> bytes:
        data = _canonical({
            "version": 1, **asdict(self.identity),
            "initial_settings": asdict(self.settings), "initial_settings_state": self.state,
        })
        if len(data) > MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES:
            raise SessionOperationSettingsTooLargeError("initial session settings exceed the artifact limit")
        return data


def _decode_operation(data):
    """Closed, canonical schema shared with the standalone SSH scripts."""
    row = json.loads(data)
    if (type(row) is not dict or row.keys() != _ARTIFACT_KEYS
            or type(row["version"]) is not int or row["version"] != 1
            or row["initial_settings_state"] not in ("pending", "complete")):
        raise ValueError("invalid operation record")
    for key in ("operation_digest", "request_identity_digest"):
        digest = row[key]
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid operation digest")
    settings = row["initial_settings"]
    if (type(settings) is not dict or settings.keys() != _SETTINGS_KEYS
            or not all(type(settings[k]) is str and settings[k] for k in ("provider", "model", "cwd"))
            or not os.path.isabs(settings["cwd"])
            or settings["approval_mode"] not in ("ask", "allow", "deny")):
        raise ValueError("invalid operation settings")
    budget = settings["session_tree_budget"]
    if budget is not None and (type(budget) is not dict or budget.keys() != _BUDGET_KEYS
                               or not all(type(v) is int and 1 <= v < 2**63 for v in budget.values())):
        raise ValueError("invalid operation budget")
    if _canonical(row) != data:
        raise ValueError("noncanonical operation record")
    return row


_ARTIFACT_KEYS = ACCEPTED_KEY_SETS["zeta.new_session_operation_v1"]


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
    state = row["initial_settings_state"]
    return (
        SessionGeneration(session_id, token.directory,
                          (info.st_dev, info.st_ino, hashlib.sha256(data).hexdigest(), state)),
        OperationArtifact(OperationIdentity(row["operation_digest"], row["request_identity_digest"]),
                          InitialSessionSettings(**settings), state),
    )


def prove_directory(root: Path, session_id: str, fd: int) -> None:
    try:
        with session_root(root) as root_fd:
            entry = os.stat(session_id, dir_fd=root_fd, follow_symlinks=False)
            if os.path.samestat(entry, os.fstat(fd)):
                return
    except FileNotFoundError:
        pass
    raise SessionGenerationChangedError("session generation changed; retry")
