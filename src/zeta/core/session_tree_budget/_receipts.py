"""Immutable per-operation receipts and barrier verification for root budget mutations."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from ...storage_format import ACCEPTED_KEY_SETS
from ..session_files import SessionError, atomic_publish_file, child_directory

OPERATIONS_DIR = "session_tree_budget_operations"
MAX_SESSION_TREE_BUDGET_OPERATION_BYTES = 65_536
MAX_SESSION_TREE_BUDGET_OPERATIONS = 64

_HEX64 = re.compile(r"[0-9a-f]{64}")
_OPERATION_ID_DOMAIN = b"zeta.session_tree_budget_set.operation_id.v1\0"
_REQUEST_IDENTITY_DOMAIN = b"zeta.session_tree_budget_set.request_identity.v1\0"
_CHANGE_ID_DOMAIN = b"zeta.session_tree_budget_set.change_id.v1\0"


def canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate keys")
    return result


def validate_operation_id(operation_id: object) -> bytes:
    """Validate strict UTF-8 operation ID (1..128 bytes) without disclosing its value."""
    if type(operation_id) is not str:
        raise ValueError("invalid operation_id")
    try:
        raw = operation_id.encode("utf-8")
    except UnicodeError:
        raise ValueError("invalid operation_id") from None
    if not 1 <= len(raw) <= 128:
        raise ValueError("invalid operation_id")
    return raw


@dataclass(frozen=True, slots=True)
class BudgetOperationIdentity:
    operation_digest: str
    request_identity_digest: str

    @property
    def filename(self) -> str:
        return f"{self.operation_digest}.json"

    @classmethod
    def from_request(cls, root_session_id: str, operation_id: str, request: Any) -> BudgetOperationIdentity:
        raw = validate_operation_id(operation_id)
        if request is None:
            budget_payload: object = None
        else:
            window = request.window.to_wire() if request.window is not None else None
            if request.assignment_limit is not None:
                # A resident body: the caller canonicalized null ceilings to the max limit.
                window = {**window, "assignment_limit": request.assignment_limit}
            budget_payload = {"limits": asdict(request.limits), "window": window}
        canonical_req = json.dumps(
            {"session_id": root_session_id, "budget": budget_payload},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return cls(
            operation_digest=hashlib.sha256(_OPERATION_ID_DOMAIN + raw).hexdigest(),
            request_identity_digest=hashlib.sha256(_REQUEST_IDENTITY_DOMAIN + canonical_req).hexdigest(),
        )


def derive_change_id(root_session_id: str, operation_digest: str, configuration_revision: int) -> str:
    payload = json.dumps(
        (root_session_id, operation_digest, configuration_revision),
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(_CHANGE_ID_DOMAIN + payload).hexdigest()


def is_hex64(value: object) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def encode_receipt(receipt: Mapping[str, Any]) -> bytes:
    data = canonical_json_bytes(receipt)
    if len(data) > MAX_SESSION_TREE_BUDGET_OPERATION_BYTES:
        raise ValueError("operation receipt exceeds size limit")
    return data


def pending_receipt(identity: BudgetOperationIdentity) -> dict[str, Any]:
    return {
        "version": 1,
        "operation_digest": identity.operation_digest,
        "request_identity_digest": identity.request_identity_digest,
        "state": "pending",
        "committed": None,
    }


def complete_receipt(
    operation_digest: str, request_identity_digest: str, committed: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "version": 1,
        "operation_digest": operation_digest,
        "request_identity_digest": request_identity_digest,
        "state": "complete",
        "committed": dict(committed),
    }


def parse_receipt(
    value: object,
    root_session_id: str,
    validate_committed: Any,
    *,
    expected_digest: str | None = None,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Validate closed zeta.session_tree_budget_set_operation_v1 receipt."""
    if type(value) is not dict or value.keys() != ACCEPTED_KEY_SETS["zeta.session_tree_budget_set_operation_v1"]:
        raise ValueError("invalid operation receipt")
    if type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("invalid operation receipt version")
    op_digest = value["operation_digest"]
    req_digest = value["request_identity_digest"]
    state = value["state"]
    committed = value["committed"]
    if not is_hex64(op_digest) or not is_hex64(req_digest):
        raise ValueError("invalid operation receipt digest")
    if expected_digest is not None and op_digest != expected_digest:
        raise ValueError("operation receipt digest mismatch")
    if state == "pending":
        if committed is not None:
            raise ValueError("pending receipt cannot carry committed result")
    elif state == "complete":
        if committed is None:
            raise ValueError("complete receipt requires committed result")
        validate_committed(committed, root_session_id)
    else:
        raise ValueError("invalid operation receipt state")
    if raw_bytes is not None and encode_receipt(value) != raw_bytes:
        raise ValueError("noncanonical operation receipt")
    return value


def _check_private_dir(dir_fd: int) -> None:
    info = os.fstat(dir_fd)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or (info.st_mode & 0o077):
        raise ValueError("unsafe operation directory")


def read_receipt_file(
    ops_fd: int,
    filename: str,
    root_session_id: str,
    validate_committed: Any,
    *,
    expected_digest: str,
) -> tuple[dict[str, Any], bytes] | None:
    """Read and strictly validate one private, regular, single-link, owner-owned receipt."""
    if not filename or "/" in filename or "\x00" in filename or filename in {".", ".."}:
        raise ValueError("invalid receipt filename")
    try:
        fd = os.open(
            filename,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=ops_fd,
        )
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or (info.st_mode & 0o077)
            or info.st_size > MAX_SESSION_TREE_BUDGET_OPERATION_BYTES
        ):
            raise ValueError("unsafe operation receipt file")
        raw = stream.read(MAX_SESSION_TREE_BUDGET_OPERATION_BYTES + 1)
        if len(raw) > MAX_SESSION_TREE_BUDGET_OPERATION_BYTES:
            raise ValueError("oversized operation receipt file")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup_pairs)
    receipt = parse_receipt(
        data, root_session_id, validate_committed, expected_digest=expected_digest, raw_bytes=raw,
    )
    return receipt, raw


def read_receipt_if_present(
    root_fd: int,
    operation_digest: str,
    root_session_id: str,
    validate_committed: Any,
) -> tuple[dict[str, Any], bytes] | None:
    """Read a digest-named receipt if the operations directory and file exist."""
    try:
        with child_directory(root_fd, OPERATIONS_DIR, create=False) as ops_fd:
            _check_private_dir(ops_fd)
            return read_receipt_file(
                ops_fd, f"{operation_digest}.json", root_session_id, validate_committed,
                expected_digest=operation_digest,
            )
    except FileNotFoundError:
        return None


def publish_receipt(ops_fd: int, filename: str, data: bytes) -> None:
    """Durably publish one operation receipt under the root budget flock."""
    atomic_publish_file(ops_fd, filename, data)


def publish_and_verify_receipt(
    root_fd: int,
    receipt: Mapping[str, Any],
    root_session_id: str,
    validate_committed: Any,
    *,
    create_dir: bool,
) -> bytes:
    """Publish a canonical receipt, fsync, reread, and byte-verify."""
    digest = receipt["operation_digest"]
    filename = f"{digest}.json"
    encoded = encode_receipt(receipt)
    with child_directory(root_fd, OPERATIONS_DIR, create=create_dir) as ops_fd:
        _check_private_dir(ops_fd)
        publish_receipt(ops_fd, filename, encoded)
        reread = read_receipt_file(
            ops_fd, filename, root_session_id, validate_committed, expected_digest=digest,
        )
        if reread is None or reread[1] != encoded:
            raise SessionError("operation receipt verification mismatch")
    return encoded


def count_and_validate_operations(
    root_fd: int, root_session_id: str, validate_committed: Any,
) -> int:
    """Enumerate and strictly validate all operation records in session_tree_budget_operations/."""
    try:
        with child_directory(root_fd, OPERATIONS_DIR, create=False) as ops_fd:
            _check_private_dir(ops_fd)
            names = os.listdir(ops_fd)
            if len(names) > MAX_SESSION_TREE_BUDGET_OPERATIONS:
                raise ValueError("operation receipt directory exceeds record cap")
            for name in names:
                if not name.endswith(".json") or len(name) != 69:
                    raise ValueError("unexpected entry in operation receipt directory")
                stem = name[:-5]
                if not is_hex64(stem):
                    raise ValueError("unexpected filename in operation receipt directory")
                record = read_receipt_file(
                    ops_fd, name, root_session_id, validate_committed, expected_digest=stem,
                )
                if record is None:
                    raise ValueError("operation receipt disappeared during validation")
            return len(names)
    except FileNotFoundError:
        return 0


def run_receipt_barrier(
    root_fd: int,
    last_mutation: Mapping[str, Any],
    root_session_id: str,
    validate_committed: Any,
) -> None:
    """Ensure ledger.last_mutation's named receipt is durably finalized and byte-identical."""
    op_digest = last_mutation["operation_digest"]
    req_digest = last_mutation["request_identity_digest"]
    committed = last_mutation["committed"]
    expected_committed_bytes = canonical_json_bytes(committed)
    record = read_receipt_if_present(root_fd, op_digest, root_session_id, validate_committed)
    if record is None:
        raise ValueError("missing receipt for last committed mutation")
    receipt, _raw = record
    if receipt["operation_digest"] != op_digest or receipt["request_identity_digest"] != req_digest:
        raise ValueError("receipt digest conflict with last committed mutation")
    if receipt["state"] == "pending":
        finalized = complete_receipt(op_digest, req_digest, committed)
        publish_and_verify_receipt(
            root_fd, finalized, root_session_id, validate_committed, create_dir=False,
        )
        return
    if canonical_json_bytes(receipt["committed"]) != expected_committed_bytes:
        raise ValueError("complete receipt diverges from last committed mutation")
