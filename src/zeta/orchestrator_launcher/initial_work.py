"""Derive and validate the body-free proof of a single launcher inbox publication."""

from __future__ import annotations

from datetime import datetime

from ..authority import wire
from ..core.session_operation import OperationIdentity
from ..project_inbox_provenance import LAUNCHER_SENDER, inbox_payload
from ..project_schema import validate_project_id
from .dispatch_request import body_digest, decode_control
from .request import Spawn

DERIVATION = "orchestrator_initial_work_v1"
WITNESS_FIELDS = (
    "version derivation authority_receipt_id authority_operation_key_digest terminal_custody_digest "
    "spawn_operation_digest spawn_request_digest initial_work_id target_project_id target_session_id "
    "inbox_payload_digest"
)
TERMINAL_FIELDS = "spawn_operation_digest spawn_request_digest expires_at session_id"


def _hex(value, size=64):
    return wire.pattern(value, rf"[0-9a-f]{{{size}}}")


def initial_work_id(operation_digest: str, session_id: str) -> str:
    identity = bytes.fromhex(_hex(operation_digest)) + bytes.fromhex(_hex(session_id, 32))
    return wire.sha(b"zeta.orchestrator.initial-work.v1\0" + identity)[7:39]


def _terminal_digest(row):
    return wire.sha(b"zeta.orchestrator.terminal-custody.v1\0" + wire.canonical({
        key: val for key, val in row.items() if key != "published_committed"
    }))


def terminal_identity(request: Spawn, expires_at: str):
    return {
        "spawn_operation_digest": request.identity.operation_digest,
        "spawn_request_digest": request.identity.request_digest,
        "expires_at": expires_at,
        "session_id": OperationIdentity.from_wire(request.operation_id, {}).session_id,
    }


def validate_terminal(value):
    terminal = wire.exact(value, TERMINAL_FIELDS)
    _hex(terminal["spawn_operation_digest"])
    _hex(terminal["spawn_request_digest"])
    _hex(terminal["session_id"], 32)
    wire.timestamp(terminal["expires_at"])
    return terminal


def validate_committed(row):
    """Check the immutable terminal projection; this alone grants no trust."""
    terminal = validate_terminal(row["terminal"])
    witness = wire.exact(row["published_committed"], WITNESS_FIELDS)
    wire.require(row["action"] == "spawn" and row["custody"] == "handed_off"
                 and row["capability"] == "work.request" and row["state"] == "completed"
                 and "dispatch" not in row)
    wire.require(type(witness["version"]) is int and witness["version"] == 1
                 and witness["derivation"] == DERIVATION and len(wire.canonical(witness)) <= 2048)
    op = terminal["spawn_operation_digest"]
    req = terminal["spawn_request_digest"]
    session = terminal["session_id"]
    wire.digest(witness["inbox_payload_digest"])
    wire.require(witness == {
        "version": 1,
        "derivation": DERIVATION,
        "authority_receipt_id": row["join"]["receipt_id"],
        "authority_operation_key_digest": row["join"]["operation_key_digest"],
        "terminal_custody_digest": _terminal_digest(row),
        "spawn_operation_digest": op,
        "spawn_request_digest": req,
        "initial_work_id": initial_work_id(op, session),
        "target_project_id": validate_project_id(row["target"]["project_id"]),
        "target_session_id": session,
        "inbox_payload_digest": witness["inbox_payload_digest"],
    })
    return wire.sha(b"zeta.orchestrator.initial-work-published.v1\0" + wire.canonical(witness))


def find_unique(inbox, dirs, message_id):
    """Read one current row across all lifecycle directories under the inbox owner."""
    name = message_id + ".json"
    found = None
    for stage in dirs[:3]:
        try:
            record = inbox._read_record(stage, name, dirs[3])
        except FileNotFoundError:
            continue
        wire.require(found is None, "effect_ambiguous")
        found = stage, record
    return found


def derive(row, *, operation_digest: str, request_digest: str, session_id: str, now: datetime):
    """Read the sole pending body and derive the exact, unpublished inbox row."""
    wire.require(row["custody"] == "dispatch_pending" and row["action"] == "spawn", "effect_conflict")
    dispatch = row["dispatch"]
    wire.require(now < wire.timestamp(dispatch["expires_at"]), "expired")
    body = dispatch["canonical_request"].encode("utf-8")
    request = decode_control(body).request
    wire.require(isinstance(request, Spawn) and request.initial_work is not None
                 and body_digest(body) == row["join"]["body_digest"], "effect_digest_mismatch")
    wire.require((operation_digest, request_digest, session_id, row["target"]["project_id"]) == (
        request.identity.operation_digest, request.identity.request_digest,
        OperationIdentity.from_wire(request.operation_id, {}).session_id, request.project_id,
    ), "effect_conflict")
    return {
        "id": initial_work_id(operation_digest, session_id),
        "from": {"project": LAUNCHER_SENDER, "session": session_id},
        "to_project": request.project_id,
        "to_session": session_id,
        "kind": request.initial_work.kind,
        "title": request.initial_work.title,
        "body": request.initial_work.body,
        "in_reply_to": None,
    }


def terminalize(row, actual, *, operation_digest: str, request_digest: str, session_id: str, now: datetime):
    """Compute the replacement only when the owner proved the unique inbox row."""
    expected = derive(row, operation_digest=operation_digest, request_digest=request_digest,
                      session_id=session_id, now=now)
    wire.require(actual["id"] == expected["id"] and inbox_payload(actual) == inbox_payload(expected),
                 "effect_digest_mismatch")
    terminal = {key: val for key, val in row.items() if key != "dispatch"}
    terminal.update(custody="handed_off", state="completed", terminal={
        "spawn_operation_digest": operation_digest,
        "spawn_request_digest": request_digest,
        "expires_at": row["dispatch"]["expires_at"],
        "session_id": session_id,
    })
    terminal["published_committed"] = {
        "version": 1,
        "derivation": DERIVATION,
        "authority_receipt_id": row["join"]["receipt_id"],
        "authority_operation_key_digest": row["join"]["operation_key_digest"],
        "terminal_custody_digest": _terminal_digest(terminal),
        "spawn_operation_digest": operation_digest,
        "spawn_request_digest": request_digest,
        "initial_work_id": expected["id"],
        "target_project_id": expected["to_project"],
        "target_session_id": session_id,
        "inbox_payload_digest": wire.sha(inbox_payload(expected)),
    }
    validate_committed(terminal)
    return terminal
