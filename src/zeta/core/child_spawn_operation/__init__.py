"""Bounded durable child-spawn operation owner and aggregate store (ZETA-565)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Self

from ...locking import open_created
from ...locking._lease_release import release_later
from ...runtime.offload import await_joined_offload
from ...storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    reject_unknown_keys,
)
from ..session_files import (
    atomic_publish_file,
    child_directory,
    session_root,
)
from ._errors import ChildSpawnOperationBusyError as ChildSpawnOperationBusyError
from ._errors import (
    ChildSpawnOperationCapacityError as ChildSpawnOperationCapacityError,
)
from ._errors import (
    ChildSpawnOperationConflictError as ChildSpawnOperationConflictError,
)
from ._errors import ChildSpawnOperationEpochError as ChildSpawnOperationEpochError
from ._errors import ChildSpawnOperationError as ChildSpawnOperationError
from ._errors import (
    ChildSpawnOperationGenerationError as ChildSpawnOperationGenerationError,
)
from ._errors import ChildSpawnOperationInvalidError as ChildSpawnOperationInvalidError
from ._errors import (
    ChildSpawnOperationStateUnavailableError as ChildSpawnOperationStateUnavailableError,
)
from ._locks import ChildSpawnLockKind as ChildSpawnLockKind
from ._locks import ChildSpawnLockOrderError as ChildSpawnLockOrderError
from ._locks import assert_off_loop_child_spawn as assert_off_loop_child_spawn
from ._locks import observe_child_spawn_locks as observe_child_spawn_locks
from ._locks import track_child_spawn_lock as track_child_spawn_lock

OPERATIONS_DIR: Final = "child-run-operations"
OPERATIONS_FILE: Final = "operations.json"
OPERATIONS_LOCK_FILE: Final = "operations.lock"
OPERATION_LOCKS_DIR: Final = "locks"
OPERATION_LOCK_SHARDS: Final = 128
SCHEMA_VERSION: Final = 1

# Exact aggregate capacity accounting (N, P, F, E, A):
#   F = len(b'{"records":{},"version":1}\n') = 27
#   E = 66 (quoted 64-byte hex key) + 1 (':') + P + 1 (',') = 98,372
#   A = F + N * E = 27 + 128 * 98,372 = 12,591,643
MAX_OPERATION_RECORDS: Final = 128
MAX_RECORD_PAYLOAD_BYTES: Final = 98_304
AGGREGATE_FIXED_FRAMING_BYTES: Final = 27
AGGREGATE_ENTRY_BUDGET_BYTES: Final = 66 + 1 + MAX_RECORD_PAYLOAD_BYTES + 1
MAX_AGGREGATE_BYTES: Final = (
    AGGREGATE_FIXED_FRAMING_BYTES + MAX_OPERATION_RECORDS * AGGREGATE_ENTRY_BUDGET_BYTES
)

MAX_OPERATION_ID_BYTES: Final = 128
MAX_PATH_BYTES: Final = 4096
MAX_WORKTREE_NAME_BYTES: Final = 255
MAX_BRANCH_BYTES: Final = 1024
MAX_REPOSITORY_BYTES: Final = 4096
MAX_RUN_ID_BYTES: Final = 512
MAX_UINT64: Final = (1 << 64) - 1

OPERATION_ID_DOMAIN: Final = b"zeta.child_run_spawn.operation_id.v1\0"
REQUEST_IDENTITY_DOMAIN: Final = b"zeta.child_run_spawn.request-identity.v1\0"

WORKTREE_NAME_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_HEX_CHARS: Final = frozenset("0123456789abcdef")

OperationVariant = Literal["ordinary", "worktree"]
OperationState = Literal[
    "admitted",
    "reserved",
    "worktree_ready",
    "complete",
    "failed",
    "unavailable",
]
OperationFailureCode = Literal[
    "setup_failed",
    "request_canceled",
    "repository_unavailable",
    "worktree_mismatch",
    "receipt_mismatch",
    "child_state_mismatch",
]

ORDINARY_STATES: Final[frozenset[str]] = frozenset(
    {"admitted", "reserved", "complete", "failed", "unavailable"}
)
WORKTREE_STATES: Final[frozenset[str]] = frozenset(
    {"admitted", "reserved", "worktree_ready", "complete", "failed", "unavailable"}
)
TERMINAL_STATES: Final[frozenset[str]] = frozenset({"complete", "failed", "unavailable"})
FAILED_FAILURE_CODES: Final[frozenset[str]] = frozenset(
    {"setup_failed", "request_canceled"}
)
UNAVAILABLE_FAILURE_CODES: Final[frozenset[str]] = frozenset(
    {
        "repository_unavailable",
        "worktree_mismatch",
        "receipt_mismatch",
        "child_state_mismatch",
    }
)
ORDINARY_UNAVAILABLE_FAILURE_CODES: Final[frozenset[str]] = frozenset(
    {"child_state_mismatch"}
)
ALL_FAILURE_CODES: Final[frozenset[str]] = FAILED_FAILURE_CODES | UNAVAILABLE_FAILURE_CODES

_WIRE_IDENTITY_KEYS: Final[tuple[str, ...]] = (
    "session_id",
    "agent_type",
    "task",
    "cwd",
    "worktree",
    "background",
    "model",
)
_ROOT_KEYS: Final[frozenset[str]] = frozenset({"version", "records"})
_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "operation_digest",
        "request_identity_digest",
        "variant",
        "state",
        "run_id",
        "child_index",
        "repository",
        "worktree",
        "failure",
    }
)
_REPOSITORY_KEYS: Final[frozenset[str]] = frozenset(
    {"root", "common_dir", "device", "inode"}
)
_WORKTREE_KEYS: Final[frozenset[str]] = frozenset(
    {"name", "path", "branch", "base", "base_sha"}
)
_FAILURE_KEYS: Final[frozenset[str]] = frozenset({"code"})

_ORDINARY_TRANSITIONS: Final[dict[str, frozenset[str]]] = {
    "admitted": frozenset({"reserved"}),
    "reserved": frozenset({"complete", "failed", "unavailable"}),
    "complete": frozenset(),
    "failed": frozenset(),
    "unavailable": frozenset(),
}
_WORKTREE_TRANSITIONS: Final[dict[str, frozenset[str]]] = {
    "admitted": frozenset({"reserved"}),
    "reserved": frozenset({"worktree_ready", "failed", "unavailable"}),
    "worktree_ready": frozenset({"complete", "failed", "unavailable"}),
    "complete": frozenset(),
    "failed": frozenset(),
    "unavailable": frozenset(),
}


def child_spawn_operation_enabled(observed_epoch: int) -> bool:
    """Return whether the observed home epoch enables ZETA-565 stored shapes."""
    return feature_enabled(observed_epoch, StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN)


def require_child_spawn_operation_epoch(observed_epoch: int) -> None:
    """Fail closed before any operation-store or base_sha write on older homes."""
    if not child_spawn_operation_enabled(observed_epoch):
        raise ChildSpawnOperationEpochError(
            "idempotent child run spawn requires storage epoch 21"
        )


def encode_canonical_json(value: object) -> bytes:
    """Encode compact sorted ASCII JSON without NaN or trailing newline."""
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ChildSpawnOperationInvalidError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _is_lower_hex(value: object, lengths: tuple[int, ...]) -> bool:
    return (
        type(value) is str
        and len(value) in lengths
        and all(ch in _HEX_CHARS for ch in value)
    )


def _utf8_bytes(value: object, label: str) -> bytes:
    if type(value) is not str:
        raise ChildSpawnOperationInvalidError(f"{label} must be a string")
    try:
        return value.encode("utf-8")
    except UnicodeError:
        raise ChildSpawnOperationInvalidError(f"{label} must be strict UTF-8") from None


def _validate_normalized_abs_path(value: object, label: str) -> str:
    raw = _utf8_bytes(value, label)
    assert isinstance(value, str)
    if not raw or len(raw) > MAX_PATH_BYTES or "\x00" in value:
        raise ChildSpawnOperationInvalidError(f"{label} exceeds bounds or contains NUL")
    if not value.startswith("/") or os.path.normpath(value) != value:
        raise ChildSpawnOperationInvalidError(f"{label} must be a normalized absolute path")
    return value


def _validate_uint64(value: object, label: str, *, minimum: int) -> int:
    if type(value) is not int or not minimum <= value <= MAX_UINT64:
        raise ChildSpawnOperationInvalidError(f"{label} must be an integer in [{minimum}, {MAX_UINT64}]")
    return value


def _validate_worktree_name(value: object) -> str:
    raw = _utf8_bytes(value, "worktree.name")
    assert isinstance(value, str)
    if not 1 <= len(raw) <= MAX_WORKTREE_NAME_BYTES or not WORKTREE_NAME_RE.fullmatch(value):
        raise ChildSpawnOperationInvalidError("invalid worktree.name")
    return value


def _validate_branch(value: object) -> str:
    raw = _utf8_bytes(value, "worktree.branch")
    assert isinstance(value, str)
    if (
        not 1 <= len(raw) <= MAX_BRANCH_BYTES
        or not value.strip()
        or "\x00" in value
        or value != value.strip()
    ):
        raise ChildSpawnOperationInvalidError("invalid worktree.branch")
    return value


def _validate_base(value: object) -> str:
    raw = _utf8_bytes(value, "worktree.base")
    assert isinstance(value, str)
    if (
        not 1 <= len(raw) <= MAX_BRANCH_BYTES
        or not value.strip()
        or "\x00" in value
        or value != value.strip()
    ):
        raise ChildSpawnOperationInvalidError("invalid worktree.base")
    return value


def _validate_run_id(value: object) -> str:
    raw = _utf8_bytes(value, "run_id")
    assert isinstance(value, str)
    if not 1 <= len(raw) <= MAX_RUN_ID_BYTES or "\x00" in value:
        raise ChildSpawnOperationInvalidError("invalid run_id")
    return value


@dataclass(frozen=True, slots=True)
class ParentGeneration:
    """Stable identity of one parent session generation."""

    sessions_dir: Path
    session_id: str
    directory_identity: tuple[int, int]
    observed_storage_epoch: int

    @classmethod
    def from_store(cls, store: Any) -> ParentGeneration:
        """Capture generation identity from an already-open parent ConversationStore."""
        if store.directory_fd < 0:
            raise ChildSpawnOperationGenerationError("parent store is closed")
        info = os.fstat(store.directory_fd)
        return cls(
            sessions_dir=Path(store.root_dir),
            session_id=str(store.session_id),
            directory_identity=(info.st_dev, info.st_ino),
            observed_storage_epoch=int(store.observed_storage_epoch),
        )

    @classmethod
    def from_directory(
        cls,
        sessions_dir: Path,
        session_id: str,
        *,
        observed_storage_epoch: int,
    ) -> ParentGeneration:
        """Pin and stat an existing parent session directory off-loop."""
        assert_off_loop_child_spawn("parent generation inspection")
        try:
            with (
                session_root(sessions_dir) as root_fd,
                child_directory(root_fd, session_id) as parent_fd,
            ):
                info = os.fstat(parent_fd)
        except OSError as exc:
            raise ChildSpawnOperationGenerationError(
                f"parent session generation {session_id!r} is unavailable"
            ) from exc
        return cls(
            sessions_dir=Path(sessions_dir).absolute(),
            session_id=session_id,
            directory_identity=(info.st_dev, info.st_ino),
            observed_storage_epoch=observed_storage_epoch,
        )


@dataclass(frozen=True, slots=True)
class RepositoryIdentity:
    """Immutable resolved repository identity stored in worktree reservations."""

    root: str
    common_dir: str
    device: int
    inode: int

    def __post_init__(self) -> None:
        root = _validate_normalized_abs_path(self.root, "repository.root")
        common_dir = _validate_normalized_abs_path(self.common_dir, "repository.common_dir")
        if root == "/" or Path(common_dir).name != ".git" or str(Path(common_dir).parent) != root:
            raise ChildSpawnOperationInvalidError(
                "repository.common_dir must be <repository.root>/.git"
            )
        _validate_uint64(self.device, "repository.device", minimum=0)
        _validate_uint64(self.inode, "repository.inode", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "common_dir": self.common_dir,
            "device": self.device,
            "inode": self.inode,
        }

    @classmethod
    def from_mapping(cls, value: object) -> RepositoryIdentity:
        if type(value) is not dict or value.keys() != _REPOSITORY_KEYS:
            raise ChildSpawnOperationInvalidError("invalid repository object")
        return cls(
            root=value["root"],
            common_dir=value["common_dir"],
            device=value["device"],
            inode=value["inode"],
        )


@dataclass(frozen=True, slots=True)
class WorktreeReservation:
    """Immutable reserved worktree target stored in worktree operations."""

    name: str
    path: str
    branch: str
    base: str
    base_sha: str

    def __post_init__(self) -> None:
        _validate_worktree_name(self.name)
        _validate_normalized_abs_path(self.path, "worktree.path")
        _validate_branch(self.branch)
        _validate_base(self.base)
        if not _is_lower_hex(self.base_sha, (40, 64)):
            raise ChildSpawnOperationInvalidError(
                "worktree.base_sha must be 40 or 64 lowercase hex characters"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "branch": self.branch,
            "base": self.base,
            "base_sha": self.base_sha,
        }

    @classmethod
    def from_mapping(cls, value: object) -> WorktreeReservation:
        if type(value) is not dict:
            raise ChildSpawnOperationInvalidError("invalid worktree object")
        try:
            reject_unknown_keys(value, "zeta.child_run_spawn_operation_v1.worktree")
        except StorageFormatError as exc:
            raise ChildSpawnOperationInvalidError(str(exc)) from None
        if value.keys() != _WORKTREE_KEYS:
            raise ChildSpawnOperationInvalidError("invalid worktree object")
        return cls(
            name=value["name"],
            path=value["path"],
            branch=value["branch"],
            base=value["base"],
            base_sha=value["base_sha"],
        )


@dataclass(frozen=True, slots=True)
class WorktreeTarget:
    """Validated pair of repository identity and exact reserved worktree target."""

    repository: RepositoryIdentity
    worktree: WorktreeReservation

    def __post_init__(self) -> None:
        expected_path = f"{self.repository.root}/.worktrees/{self.worktree.name}"
        if self.worktree.path != expected_path:
            raise ChildSpawnOperationInvalidError(
                "worktree.path must equal <repository.root>/.worktrees/<worktree.name>"
            )

    @property
    def name(self) -> str:
        return self.worktree.name

    @property
    def path(self) -> str:
        return self.worktree.path

    @property
    def branch(self) -> str:
        return self.worktree.branch

    @property
    def base(self) -> str:
        return self.worktree.base

    @property
    def base_sha(self) -> str:
        return self.worktree.base_sha


@dataclass(frozen=True, slots=True)
class OperationFailure:
    """Bounded terminal failure/unavailable reason code (no raw error text)."""

    code: OperationFailureCode

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in ALL_FAILURE_CODES:
            raise ChildSpawnOperationInvalidError(f"invalid failure code: {self.code!r}")

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code}

    @classmethod
    def from_mapping(cls, value: object) -> OperationFailure:
        if type(value) is not dict or value.keys() != _FAILURE_KEYS:
            raise ChildSpawnOperationInvalidError("invalid failure object")
        return cls(code=value["code"])


@dataclass(frozen=True, slots=True)
class ChildSpawnOperationIdentity:
    """Domain-separated digests derived from the canonical wire request."""

    operation_digest: str
    request_identity_digest: str
    variant: OperationVariant

    @classmethod
    def from_wire(
        cls, operation_id: str, params: Mapping[str, object]
    ) -> ChildSpawnOperationIdentity:
        """Compute canonical operation and request digests without retaining raw secrets."""
        if type(operation_id) is not str:
            raise ValueError("operation_id must be a string")
        try:
            raw_op_id = operation_id.encode("utf-8")
        except UnicodeError:
            raise ValueError("operation_id must be strict UTF-8") from None
        if not 1 <= len(raw_op_id) <= MAX_OPERATION_ID_BYTES:
            raise ValueError(
                f"operation_id must be 1-{MAX_OPERATION_ID_BYTES} UTF-8 bytes"
            )

        if params.get("cwd") is not None and params.get("worktree") is not None:
            raise ValueError("cwd and worktree are mutually exclusive")

        identity: dict[str, Any] = {"version": SCHEMA_VERSION}
        variant: OperationVariant = "ordinary"

        for key in _WIRE_IDENTITY_KEYS:
            if key not in params:
                identity[key] = {"present": False}
                continue
            value = params[key]
            canonical_value: object
            if key == "worktree":
                if value is None:
                    canonical_value = None
                else:
                    canonical_value = canonical_wire_worktree(value)
                    variant = "worktree"
            elif key == "background":
                if value is not None and type(value) is not bool:
                    raise ValueError("background must be a boolean")
                canonical_value = value
            else:
                if value is not None:
                    if type(value) is not str:
                        raise ValueError(f"{key} must be a string")
                    try:
                        value.encode("utf-8")
                    except UnicodeError:
                        raise ValueError(f"{key} must be strict UTF-8") from None
                canonical_value = value
            identity[key] = {"present": True, "value": canonical_value}

        try:
            wire_bytes = encode_canonical_json(identity)
        except (TypeError, ValueError, UnicodeError) as exc:
            raise ValueError("child spawn request is not canonicalizable") from exc

        return cls(
            operation_digest=hashlib.sha256(OPERATION_ID_DOMAIN + raw_op_id).hexdigest(),
            request_identity_digest=hashlib.sha256(
                REQUEST_IDENTITY_DOMAIN + wire_bytes
            ).hexdigest(),
            variant=variant,
        )


def canonical_wire_worktree(value: object) -> dict[str, str]:
    """The wire worktree with branch defaulted; `repository` appears only when sent, so older digests hold."""
    shape = "worktree must be an object with name, base, and optional branch and repository"
    if type(value) is not dict:
        raise ValueError(shape)
    keys = value.keys()
    if not ({"name", "base"} <= keys <= {"name", "base", "branch", "repository"}):
        raise ValueError(shape)
    name = value["name"]
    base = value["base"]
    branch = value.get("branch", name)
    if not all(type(item) is str and item.strip() for item in (name, base, branch)):
        raise ValueError("worktree name, base, and branch must be nonempty strings")
    try:
        name_bytes = name.encode("utf-8")
        base_bytes = base.encode("utf-8")
        branch_bytes = branch.encode("utf-8")
    except UnicodeError:
        raise ValueError("worktree fields must be strict UTF-8") from None
    if len(name_bytes) > MAX_WORKTREE_NAME_BYTES or not WORKTREE_NAME_RE.fullmatch(name):
        raise ValueError(f"bad worktree name {name!r}")
    if len(base_bytes) > MAX_BRANCH_BYTES or "\x00" in base or base != base.strip():
        raise ValueError(f"bad worktree base {base!r}")
    if len(branch_bytes) > MAX_BRANCH_BYTES or "\x00" in branch or branch != branch.strip():
        raise ValueError(f"bad worktree branch {branch!r}")
    canonical = {"name": name, "base": base, "branch": branch}
    if "repository" in value:
        canonical["repository"] = _wire_repository(value["repository"])
    return canonical


def _wire_repository(value: object) -> str:
    """A normalized absolute path of 1-4096 UTF-8 bytes; the filesystem check happens off-loop later."""
    if type(value) is not str or not value or "\x00" in value:
        raise ValueError("worktree repository must be a nonempty string")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError("worktree repository must be strict UTF-8") from None
    if size > MAX_REPOSITORY_BYTES or not os.path.isabs(value) or os.path.normpath(value) != value:
        raise ValueError("worktree repository must be a normalized absolute path")
    return value


@dataclass(frozen=True, slots=True)
class ChildSpawnOperationRecord:
    """One closed-variant operation entry inside operations.json."""

    operation_digest: str
    request_identity_digest: str
    variant: OperationVariant
    state: OperationState
    run_id: str | None = None
    child_index: int | None = None
    repository: RepositoryIdentity | None = None
    worktree: WorktreeReservation | None = None
    failure: OperationFailure | None = None

    def __post_init__(self) -> None:
        if not _is_lower_hex(self.operation_digest, (64,)):
            raise ChildSpawnOperationInvalidError("invalid operation_digest")
        if not _is_lower_hex(self.request_identity_digest, (64,)):
            raise ChildSpawnOperationInvalidError("invalid request_identity_digest")
        if self.variant == "ordinary":
            if self.state not in ORDINARY_STATES:
                raise ChildSpawnOperationInvalidError(
                    f"state {self.state!r} is invalid for ordinary variant"
                )
            if self.repository is not None or self.worktree is not None:
                raise ChildSpawnOperationInvalidError(
                    "ordinary variant requires null repository and worktree"
                )
        elif self.variant == "worktree":
            if self.state not in WORKTREE_STATES:
                raise ChildSpawnOperationInvalidError(
                    f"state {self.state!r} is invalid for worktree variant"
                )
        else:
            raise ChildSpawnOperationInvalidError(f"invalid variant: {self.variant!r}")

        if self.state == "admitted":
            if any(
                field is not None
                for field in (
                    self.run_id,
                    self.child_index,
                    self.repository,
                    self.worktree,
                    self.failure,
                )
            ):
                raise ChildSpawnOperationInvalidError(
                    "admitted state requires null run_id, child_index, repository, worktree, and failure"
                )
        else:
            if self.run_id is None or self.child_index is None:
                raise ChildSpawnOperationInvalidError(
                    f"state {self.state!r} requires non-null run_id and child_index"
                )
            _validate_run_id(self.run_id)
            _validate_uint64(self.child_index, "child_index", minimum=1)
            if self.variant == "worktree":
                if self.repository is None or self.worktree is None:
                    raise ChildSpawnOperationInvalidError(
                        f"worktree state {self.state!r} requires non-null repository and worktree"
                    )
                WorktreeTarget(self.repository, self.worktree)

        if self.state == "failed":
            if self.failure is None or self.failure.code not in FAILED_FAILURE_CODES:
                raise ChildSpawnOperationInvalidError(
                    "failed state requires a valid failure code"
                )
        elif self.state == "unavailable":
            allowed_codes = (
                ORDINARY_UNAVAILABLE_FAILURE_CODES
                if self.variant == "ordinary"
                else UNAVAILABLE_FAILURE_CODES
            )
            if self.failure is None or self.failure.code not in allowed_codes:
                raise ChildSpawnOperationInvalidError(
                    "unavailable state requires a valid unavailable failure code"
                )
        elif self.failure is not None:
            raise ChildSpawnOperationInvalidError(
                f"state {self.state!r} requires null failure"
            )

    @property
    def target(self) -> WorktreeTarget | None:
        if self.repository is None or self.worktree is None:
            return None
        return WorktreeTarget(self.repository, self.worktree)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_digest": self.operation_digest,
            "request_identity_digest": self.request_identity_digest,
            "variant": self.variant,
            "state": self.state,
            "run_id": self.run_id,
            "child_index": self.child_index,
            "repository": None if self.repository is None else self.repository.to_dict(),
            "worktree": None if self.worktree is None else self.worktree.to_dict(),
            "failure": None if self.failure is None else self.failure.to_dict(),
        }

    def encode_payload(self) -> bytes:
        payload = encode_canonical_json(self.to_dict())
        if len(payload) > MAX_RECORD_PAYLOAD_BYTES:
            raise ChildSpawnOperationInvalidError(
                f"operation record payload exceeds {MAX_RECORD_PAYLOAD_BYTES} bytes"
            )
        return payload

    def validate_worst_case_terminal_budget(self) -> int:
        """Prove this record and its largest legal terminal state fit within P."""
        size = len(self.encode_payload())
        if self.state == "admitted":
            return size
        worst_code: OperationFailureCode = (
            "repository_unavailable"
            if self.variant == "worktree"
            else "child_state_mismatch"
        )
        worst = ChildSpawnOperationRecord(
            operation_digest=self.operation_digest,
            request_identity_digest=self.request_identity_digest,
            variant=self.variant,
            state="unavailable",
            run_id=self.run_id,
            child_index=self.child_index,
            repository=self.repository,
            worktree=self.worktree,
            failure=OperationFailure(worst_code),
        )
        return max(size, len(worst.encode_payload()))

    @classmethod
    def from_mapping(cls, map_key: object, value: object) -> ChildSpawnOperationRecord:
        if not _is_lower_hex(map_key, (64,)):
            raise ChildSpawnOperationInvalidError("invalid operation map key")
        if type(value) is not dict or value.keys() != _RECORD_KEYS:
            raise ChildSpawnOperationInvalidError("invalid operation record keys")
        if value["operation_digest"] != map_key:
            raise ChildSpawnOperationInvalidError(
                "operation map key must equal record operation_digest"
            )
        repo_raw = value["repository"]
        wt_raw = value["worktree"]
        fail_raw = value["failure"]
        record = cls(
            operation_digest=value["operation_digest"],
            request_identity_digest=value["request_identity_digest"],
            variant=value["variant"],
            state=value["state"],
            run_id=value["run_id"],
            child_index=value["child_index"],
            repository=None if repo_raw is None else RepositoryIdentity.from_mapping(repo_raw),
            worktree=None if wt_raw is None else WorktreeReservation.from_mapping(wt_raw),
            failure=None if fail_raw is None else OperationFailure.from_mapping(fail_raw),
        )
        record.encode_payload()
        return record


def validate_aggregate_mapping(
    payload: Mapping[str, object],
) -> dict[str, ChildSpawnOperationRecord]:
    """Validate an aggregate mapping against zeta.child_run_spawn_operation_v1."""
    if type(payload) is not dict:
        raise ChildSpawnOperationInvalidError("operation aggregate root must be an object")
    try:
        reject_unknown_keys(payload, "zeta.child_run_spawn_operation_v1")
    except StorageFormatError as exc:
        raise ChildSpawnOperationInvalidError(str(exc)) from None
    if payload.keys() != _ROOT_KEYS:
        raise ChildSpawnOperationInvalidError("operation aggregate missing required keys")
    if type(payload["version"]) is not int or payload["version"] != SCHEMA_VERSION:
        raise ChildSpawnOperationInvalidError("unsupported operation aggregate version")
    raw_records = payload["records"]
    if type(raw_records) is not dict:
        raise ChildSpawnOperationInvalidError("operation aggregate records must be an object")
    if len(raw_records) > MAX_OPERATION_RECORDS:
        raise ChildSpawnOperationInvalidError(
            f"operation aggregate exceeds {MAX_OPERATION_RECORDS} records"
        )
    records = {
        key: ChildSpawnOperationRecord.from_mapping(key, item)
        for key, item in raw_records.items()
    }
    return records


def encode_aggregate(records: Mapping[str, ChildSpawnOperationRecord]) -> bytes:
    """Serialize the canonical aggregate bytes and prove exact count and byte caps."""
    if len(records) > MAX_OPERATION_RECORDS:
        raise ChildSpawnOperationCapacityError(
            f"operation aggregate exceeds {MAX_OPERATION_RECORDS} records"
        )
    serialized: dict[str, dict[str, Any]] = {}
    for key, record in records.items():
        if key != record.operation_digest:
            raise ChildSpawnOperationInvalidError("operation map key mismatch")
        record.encode_payload()
        serialized[key] = record.to_dict()
    encoded = encode_canonical_json({"version": SCHEMA_VERSION, "records": serialized}) + b"\n"
    if len(encoded) > MAX_AGGREGATE_BYTES:
        raise ChildSpawnOperationInvalidError(
            f"operation aggregate exceeds {MAX_AGGREGATE_BYTES} bytes"
        )
    return encoded


def decode_aggregate_bytes(raw: bytes) -> dict[str, ChildSpawnOperationRecord]:
    """Decode and strictly verify canonical bounded aggregate bytes."""
    if len(raw) > MAX_AGGREGATE_BYTES:
        raise ChildSpawnOperationInvalidError(
            f"operation aggregate exceeds {MAX_AGGREGATE_BYTES} bytes"
        )
    try:
        text = raw.decode("ascii")
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except ChildSpawnOperationError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ChildSpawnOperationInvalidError("malformed operation aggregate JSON") from exc
    records = validate_aggregate_mapping(parsed)
    canonical = encode_aggregate(records)
    if canonical != raw:
        raise ChildSpawnOperationInvalidError("noncanonical operation aggregate bytes")
    return records


def _check_private_regular(fd: int, label: str, *, max_size: int | None = None) -> os.stat_result:
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.geteuid()
        or (info.st_mode & 0o077) != 0
    ):
        raise ChildSpawnOperationInvalidError(f"unsafe {label}")
    if max_size is not None and info.st_size > max_size:
        raise ChildSpawnOperationInvalidError(f"{label} exceeds {max_size} bytes")
    return info


def _check_private_directory(fd: int, label: str) -> os.stat_result:
    info = os.fstat(fd)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or (info.st_mode & 0o077) != 0
    ):
        raise ChildSpawnOperationInvalidError(f"unsafe {label}")
    return info


def _read_bounded_aggregate_fd(ops_dir_fd: int) -> dict[str, ChildSpawnOperationRecord]:
    try:
        fd = os.open(
            OPERATIONS_FILE,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0),
            dir_fd=ops_dir_fd,
        )
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ChildSpawnOperationInvalidError("operation aggregate is unsafe or unreadable") from exc
    try:
        os.set_inheritable(fd, False)
        _check_private_regular(fd, OPERATIONS_FILE, max_size=MAX_AGGREGATE_BYTES)
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            while total <= MAX_AGGREGATE_BYTES:
                chunk = stream.read(min(65536, MAX_AGGREGATE_BYTES + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > MAX_AGGREGATE_BYTES:
                raise ChildSpawnOperationInvalidError(
                    f"operation aggregate exceeds {MAX_AGGREGATE_BYTES} bytes"
                )
    finally:
        if fd >= 0:
            os.close(fd)
    return decode_aggregate_bytes(b"".join(chunks))


def _publish_aggregate_locked(
    ops_dir_fd: int, records: Mapping[str, ChildSpawnOperationRecord]
) -> None:
    encoded = encode_aggregate(records)
    atomic_publish_file(ops_dir_fd, OPERATIONS_FILE, encoded, sync_directory=True)


def _close_fds(*fds: int) -> None:
    for fd in fds:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def operation_lock_shard_index(operation_digest: str) -> int:
    """Map a validated 64-hex operation digest deterministically to a bounded lock shard."""
    if not _is_lower_hex(operation_digest, (64,)):
        raise ChildSpawnOperationInvalidError("invalid operation_digest")
    return int(operation_digest[:16], 16) % OPERATION_LOCK_SHARDS


def _operation_lock_name(operation_digest: str) -> str:
    return f"shard-{operation_lock_shard_index(operation_digest):03d}.lock"


def _can_admit_count(existing_count: int) -> bool:
    new_count = existing_count + 1
    return (
        new_count <= MAX_OPERATION_RECORDS
        and AGGREGATE_FIXED_FRAMING_BYTES + new_count * AGGREGATE_ENTRY_BUDGET_BYTES
        <= MAX_AGGREGATE_BYTES
    )


def _validate_transition(
    current: ChildSpawnOperationRecord,
    *,
    expected_state: OperationState,
    new_state: OperationState,
    run_id: str | None,
    child_index: int | None,
    target: WorktreeTarget | None,
    failure_code: OperationFailureCode | None,
) -> ChildSpawnOperationRecord:
    if current.state != expected_state:
        raise ChildSpawnOperationStateUnavailableError(
            f"operation state mismatch: expected {expected_state!r}, found {current.state!r}"
        )
    transitions = (
        _ORDINARY_TRANSITIONS if current.variant == "ordinary" else _WORKTREE_TRANSITIONS
    )
    if new_state not in transitions[current.state]:
        raise ChildSpawnOperationInvalidError(
            f"illegal {current.variant} transition {current.state!r} -> {new_state!r}"
        )

    if current.state == "admitted":
        assert new_state == "reserved"
        if run_id is None or child_index is None:
            raise ChildSpawnOperationInvalidError(
                "admitted -> reserved requires run_id and child_index"
            )
        if current.variant == "ordinary":
            if target is not None:
                raise ChildSpawnOperationInvalidError(
                    "ordinary reservation cannot carry a worktree target"
                )
            next_repo, next_wt = None, None
        else:
            if target is None:
                raise ChildSpawnOperationInvalidError(
                    "worktree reservation requires a WorktreeTarget"
                )
            next_repo, next_wt = target.repository, target.worktree
        next_run_id, next_child_index = run_id, child_index
    else:
        if run_id is not None and run_id != current.run_id:
            raise ChildSpawnOperationInvalidError("reserved run_id is immutable")
        if child_index is not None and child_index != current.child_index:
            raise ChildSpawnOperationInvalidError("reserved child_index is immutable")
        if target is not None and target != current.target:
            raise ChildSpawnOperationInvalidError("reserved worktree target is immutable")
        next_run_id = current.run_id
        next_child_index = current.child_index
        next_repo = current.repository
        next_wt = current.worktree

    failure = None if failure_code is None else OperationFailure(failure_code)
    updated = ChildSpawnOperationRecord(
        operation_digest=current.operation_digest,
        request_identity_digest=current.request_identity_digest,
        variant=current.variant,
        state=new_state,
        run_id=next_run_id,
        child_index=next_child_index,
        repository=next_repo,
        worktree=next_wt,
        failure=failure,
    )
    updated.validate_worst_case_terminal_budget()
    return updated


class ChildSpawnOperation:
    """Exclusive cross-process owner for one child-spawn operation under a parent generation."""

    def __init__(
        self,
        *,
        parent_generation: ParentGeneration,
        operation_digest: str,
        lock_name: str,
        parent_fd: int,
        ops_dir_fd: int,
        lock_fd: int,
    ) -> None:
        self.parent_generation = parent_generation
        self.operation_digest = operation_digest
        self._lock_name = lock_name
        self._parent_fd = parent_fd
        self._ops_dir_fd = ops_dir_fd
        self._lock_fd = lock_fd
        self._closed = False
        self._finalizer = weakref.finalize(
            self, release_later, _close_fds, lock_fd, ops_dir_fd, parent_fd
        )

    @property
    def is_open(self) -> bool:
        return not self._closed

    @classmethod
    def acquire(
        cls, parent_generation: ParentGeneration, operation_digest: str
    ) -> ChildSpawnOperation:
        """Pin parent generation and acquire the nonblocking sharded operation flock off-loop."""
        require_child_spawn_operation_epoch(parent_generation.observed_storage_epoch)
        lock_name = _operation_lock_name(operation_digest)

        with track_child_spawn_lock(ChildSpawnLockKind.OPERATION):
            parent_fd = -1
            ops_dir_fd = -1
            locks_dir_fd = -1
            lock_fd = -1
            try:
                with session_root(parent_generation.sessions_dir) as root_fd:
                    parent_fd = os.open(
                        parent_generation.session_id,
                        os.O_RDONLY
                        | os.O_DIRECTORY
                        | os.O_NOFOLLOW
                        | getattr(os, "O_CLOEXEC", 0),
                        dir_fd=root_fd,
                    )
                os.set_inheritable(parent_fd, False)
                try:
                    fcntl.flock(parent_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ChildSpawnOperationGenerationError(
                        "parent session generation is being deleted"
                    ) from exc
                parent_info = os.fstat(parent_fd)
                if (
                    parent_info.st_nlink == 0
                    or (parent_info.st_dev, parent_info.st_ino)
                    != parent_generation.directory_identity
                ):
                    raise ChildSpawnOperationGenerationError(
                        "parent session generation changed"
                    )

                try:
                    os.mkdir(OPERATIONS_DIR, mode=0o700, dir_fd=parent_fd)
                except FileExistsError:
                    pass
                ops_dir_fd = os.open(
                    OPERATIONS_DIR,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_NOFOLLOW
                    | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=parent_fd,
                )
                os.set_inheritable(ops_dir_fd, False)
                _check_private_directory(ops_dir_fd, OPERATIONS_DIR)

                try:
                    os.mkdir(OPERATION_LOCKS_DIR, mode=0o700, dir_fd=ops_dir_fd)
                except FileExistsError:
                    pass
                locks_dir_fd = os.open(
                    OPERATION_LOCKS_DIR,
                    os.O_RDONLY
                    | os.O_DIRECTORY
                    | os.O_NOFOLLOW
                    | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=ops_dir_fd,
                )
                os.set_inheritable(locks_dir_fd, False)
                _check_private_directory(locks_dir_fd, OPERATION_LOCKS_DIR)

                lock_fd = open_created(
                    lock_name,
                    os.O_RDWR
                    | os.O_CREAT
                    | os.O_NOFOLLOW
                    | os.O_NONBLOCK
                    | getattr(os, "O_CLOEXEC", 0),
                    0o600,
                    dir_fd=locks_dir_fd,
                )
                os.set_inheritable(lock_fd, False)
                _check_private_regular(lock_fd, lock_name)
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ChildSpawnOperationBusyError("operation_busy") from exc
                _check_private_regular(lock_fd, lock_name)
                os.close(locks_dir_fd)
                locks_dir_fd = -1
                return cls(
                    parent_generation=parent_generation,
                    operation_digest=operation_digest,
                    lock_name=lock_name,
                    parent_fd=parent_fd,
                    ops_dir_fd=ops_dir_fd,
                    lock_fd=lock_fd,
                )
            except ChildSpawnOperationError:
                _close_fds(lock_fd, locks_dir_fd, ops_dir_fd, parent_fd)
                raise
            except FileNotFoundError as exc:
                _close_fds(lock_fd, locks_dir_fd, ops_dir_fd, parent_fd)
                raise ChildSpawnOperationGenerationError(
                    "parent session generation was not found"
                ) from exc
            except OSError as exc:
                _close_fds(lock_fd, locks_dir_fd, ops_dir_fd, parent_fd)
                raise ChildSpawnOperationStateUnavailableError(
                    f"child spawn operation lock is unsafe or unavailable: {exc}"
                ) from exc

    @classmethod
    async def acquire_async(
        cls, parent_generation: ParentGeneration, operation_digest: str
    ) -> ChildSpawnOperation:
        """Acquire the per-operation owner off-loop without detaching on cancellation."""
        return await await_joined_offload(cls.acquire, parent_generation, operation_digest)

    def _assert_owner(self) -> None:
        if self._closed or self._lock_fd < 0 or self._parent_fd < 0 or self._ops_dir_fd < 0:
            raise ChildSpawnOperationStateUnavailableError(
                "child spawn operation owner is closed"
            )
        parent_info = os.fstat(self._parent_fd)
        if (
            parent_info.st_nlink == 0
            or (parent_info.st_dev, parent_info.st_ino)
            != self.parent_generation.directory_identity
        ):
            raise ChildSpawnOperationGenerationError("parent session generation changed")
        _check_private_regular(self._lock_fd, self._lock_name)

    @contextmanager
    def _aggregate_locked(
        self, *, allow_under_parent_append: bool = False
    ) -> Iterator[None]:
        self._assert_owner()
        with track_child_spawn_lock(
            ChildSpawnLockKind.AGGREGATE,
            allow_under_parent_append=allow_under_parent_append,
            enter_shape_rank=True,
        ):
            lock_fd = open_created(
                OPERATIONS_LOCK_FILE,
                os.O_RDWR
                | os.O_CREAT
                | os.O_NOFOLLOW
                | os.O_NONBLOCK
                | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=self._ops_dir_fd,
            )
            os.set_inheritable(lock_fd, False)
            try:
                _check_private_regular(lock_fd, OPERATIONS_LOCK_FILE)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                try:
                    self._assert_owner()
                    yield
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def read_record(self) -> ChildSpawnOperationRecord | None:
        """Read this operation's durable record under the aggregate flock off-loop."""
        with self._aggregate_locked():
            records = _read_bounded_aggregate_fd(self._ops_dir_fd)
            return records.get(self.operation_digest)

    async def read_record_async(self) -> ChildSpawnOperationRecord | None:
        return await await_joined_offload(self.read_record)

    def admit_or_read(
        self, identity: ChildSpawnOperationIdentity
    ) -> tuple[ChildSpawnOperationRecord, bool]:
        """Return an existing matching record or admit a new one with exact capacity charging."""
        require_child_spawn_operation_epoch(self.parent_generation.observed_storage_epoch)
        if identity.operation_digest != self.operation_digest:
            raise ChildSpawnOperationInvalidError(
                "identity operation_digest does not match this operation owner"
            )
        with self._aggregate_locked():
            records = _read_bounded_aggregate_fd(self._ops_dir_fd)
            existing = records.get(self.operation_digest)
            if existing is not None:
                if (
                    existing.request_identity_digest != identity.request_identity_digest
                    or existing.variant != identity.variant
                ):
                    raise ChildSpawnOperationConflictError(
                        "child_run_spawn_operation_conflict"
                    )
                return existing, False
            if not _can_admit_count(len(records)):
                raise ChildSpawnOperationCapacityError(
                    "child_run_spawn_operation_capacity"
                )
            admitted = ChildSpawnOperationRecord(
                operation_digest=identity.operation_digest,
                request_identity_digest=identity.request_identity_digest,
                variant=identity.variant,
                state="admitted",
            )
            admitted.encode_payload()
            updated = dict(records)
            updated[self.operation_digest] = admitted
            _publish_aggregate_locked(self._ops_dir_fd, updated)
            return admitted, True

    async def admit_or_read_async(
        self, identity: ChildSpawnOperationIdentity
    ) -> tuple[ChildSpawnOperationRecord, bool]:
        return await await_joined_offload(self.admit_or_read, identity)

    def transition(
        self,
        expected_state: OperationState,
        new_state: OperationState,
        *,
        run_id: str | None = None,
        child_index: int | None = None,
        target: WorktreeTarget | None = None,
        failure_code: OperationFailureCode | None = None,
        allow_under_parent_append: bool = False,
    ) -> ChildSpawnOperationRecord:
        """Compare-and-replace this owned operation record with strict variant/budget checks."""
        require_child_spawn_operation_epoch(self.parent_generation.observed_storage_epoch)
        if allow_under_parent_append and not (
            expected_state == "admitted" and new_state == "reserved"
        ):
            raise ChildSpawnLockOrderError(
                "nested append -> aggregate locking is permitted only for admitted -> reserved"
            )
        with self._aggregate_locked(allow_under_parent_append=allow_under_parent_append):
            records = _read_bounded_aggregate_fd(self._ops_dir_fd)
            current = records.get(self.operation_digest)
            if current is None:
                raise ChildSpawnOperationStateUnavailableError(
                    "operation record does not exist"
                )
            updated_record = _validate_transition(
                current,
                expected_state=expected_state,
                new_state=new_state,
                run_id=run_id,
                child_index=child_index,
                target=target,
                failure_code=failure_code,
            )
            updated_records = dict(records)
            updated_records[self.operation_digest] = updated_record
            _publish_aggregate_locked(self._ops_dir_fd, updated_records)
            return updated_record

    async def transition_async(
        self,
        expected_state: OperationState,
        new_state: OperationState,
        *,
        run_id: str | None = None,
        child_index: int | None = None,
        target: WorktreeTarget | None = None,
        failure_code: OperationFailureCode | None = None,
    ) -> ChildSpawnOperationRecord:
        return await await_joined_offload(
            self.transition,
            expected_state,
            new_state,
            run_id=run_id,
            child_index=child_index,
            target=target,
            failure_code=failure_code,
        )

    def reserve_with_parent_store(
        self,
        parent_store: Any,
        *,
        parent_identity: str,
        target: WorktreeTarget | None = None,
        before_mkdir: Callable[[ChildSpawnOperationRecord], None] | None = None,
    ) -> ChildSpawnOperationRecord:
        """Fix one child index/run ID via execution_mutation -> append -> aggregate before mkdir."""
        require_child_spawn_operation_epoch(self.parent_generation.observed_storage_epoch)
        self._assert_owner()
        if parent_store.directory_fd < 0:
            raise ChildSpawnOperationGenerationError("parent store is closed")
        store_info = os.fstat(parent_store.directory_fd)
        if (store_info.st_dev, store_info.st_ino) != self.parent_generation.directory_identity:
            raise ChildSpawnOperationGenerationError(
                "parent store does not match pinned parent generation"
            )

        with (
            track_child_spawn_lock(ChildSpawnLockKind.EXECUTION_MUTATION),
            parent_store.execution_lease.serialize_mutation(),
            track_child_spawn_lock(ChildSpawnLockKind.PARENT_APPEND),
            parent_store._append_lock(),
        ):
            parent_store._load_session_state_file()
            with child_directory(parent_store.directory_fd, "agents", create=True) as agents_fd:
                candidate = max(1, parent_store._agent_counter + 1)
                while True:
                    try:
                        os.stat(str(candidate), dir_fd=agents_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        break
                    candidate += 1
                run_id = f"{parent_identity}:{candidate}"
                reserved = self.transition(
                    "admitted",
                    "reserved",
                    run_id=run_id,
                    child_index=candidate,
                    target=target,
                    allow_under_parent_append=True,
                )
                if before_mkdir is not None:
                    before_mkdir(reserved)
                try:
                    os.mkdir(str(candidate), mode=0o700, dir_fd=agents_fd)
                except FileExistsError:
                    pass
                os.fsync(agents_fd)
            parent_store._agent_counter = max(parent_store._agent_counter, candidate)
            return reserved

    async def reserve_with_parent_store_async(
        self,
        parent_store: Any,
        *,
        parent_identity: str,
        target: WorktreeTarget | None = None,
        before_mkdir: Callable[[ChildSpawnOperationRecord], None] | None = None,
    ) -> ChildSpawnOperationRecord:
        if hasattr(parent_store, "_commit_storage_command"):
            from ..store._async_writes import _ReserveChildSpawnOperationCommand

            return await parent_store._commit_storage_command(
                _ReserveChildSpawnOperationCommand(
                    operation=self,
                    parent_identity=parent_identity,
                    target=target,
                    before_mkdir=before_mkdir,
                )
            )
        return await await_joined_offload(
            self.reserve_with_parent_store,
            parent_store,
            parent_identity=parent_identity,
            target=target,
            before_mkdir=before_mkdir,
        )

    def ensure_reserved_child_directory(
        self, parent_store: Any, record: ChildSpawnOperationRecord
    ) -> Path:
        """Ensure only the already-reserved numeric child directory exists on recovery."""
        self._assert_owner()
        if record.operation_digest != self.operation_digest or record.child_index is None:
            raise ChildSpawnOperationInvalidError(
                "cannot ensure child directory without a matching reserved record"
            )
        store_info = os.fstat(parent_store.directory_fd)
        if (store_info.st_dev, store_info.st_ino) != self.parent_generation.directory_identity:
            raise ChildSpawnOperationGenerationError(
                "parent store does not match pinned parent generation"
            )
        index = record.child_index
        with (
            track_child_spawn_lock(ChildSpawnLockKind.EXECUTION_MUTATION),
            parent_store.execution_lease.serialize_mutation(),
            track_child_spawn_lock(ChildSpawnLockKind.PARENT_APPEND),
            parent_store._append_lock(),
        ):
            parent_store._load_session_state_file()
            with child_directory(parent_store.directory_fd, "agents", create=True) as agents_fd:
                try:
                    os.mkdir(str(index), mode=0o700, dir_fd=agents_fd)
                except FileExistsError:
                    info = os.stat(str(index), dir_fd=agents_fd, follow_symlinks=False)
                    if not stat.S_ISDIR(info.st_mode):
                        raise ChildSpawnOperationStateUnavailableError(
                            f"reserved child path agents/{index} is not a directory"
                        ) from None
                os.fsync(agents_fd)
            parent_store._agent_counter = max(parent_store._agent_counter, index)
        return Path(parent_store.session_dir) / "agents" / str(index)

    async def ensure_reserved_child_directory_async(
        self, parent_store: Any, record: ChildSpawnOperationRecord
    ) -> Path:
        if hasattr(parent_store, "_commit_storage_command"):
            from ..store._async_writes import _EnsureReservedChildDirectoryCommand

            return await parent_store._commit_storage_command(
                _EnsureReservedChildDirectoryCommand(
                    operation=self,
                    record=record,
                )
            )
        return await await_joined_offload(
            self.ensure_reserved_child_directory, parent_store, record
        )

    def close(self) -> None:
        """Release the per-operation flock and pinned parent generation reference."""
        if self._closed:
            return
        self._closed = True
        detached = self._finalizer.detach()
        lock_fd, ops_dir_fd, parent_fd = self._lock_fd, self._ops_dir_fd, self._parent_fd
        self._lock_fd = self._ops_dir_fd = self._parent_fd = -1
        if detached is not None:
            _close_fds(lock_fd, ops_dir_fd, parent_fd)

    async def close_async(self) -> None:
        await await_joined_offload(self.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close_async()


def read_aggregate(
    parent_generation: ParentGeneration,
) -> dict[str, ChildSpawnOperationRecord]:
    """Read and validate the parent's operation aggregate without taking an operation lock."""
    assert_off_loop_child_spawn("child spawn aggregate read")
    with ExitStack() as stack:
        try:
            root_fd = stack.enter_context(session_root(parent_generation.sessions_dir))
            parent_fd = stack.enter_context(
                child_directory(root_fd, parent_generation.session_id)
            )
            info = os.fstat(parent_fd)
            if (info.st_dev, info.st_ino) != parent_generation.directory_identity:
                raise ChildSpawnOperationGenerationError("parent session generation changed")
            try:
                ops_dir_fd = stack.enter_context(child_directory(parent_fd, OPERATIONS_DIR))
            except FileNotFoundError:
                return {}
            _check_private_directory(ops_dir_fd, OPERATIONS_DIR)
            return _read_bounded_aggregate_fd(ops_dir_fd)
        except ChildSpawnOperationError:
            raise
        except OSError as exc:
            raise ChildSpawnOperationStateUnavailableError(
                f"operation aggregate is unsafe or unavailable: {exc}"
            ) from exc
