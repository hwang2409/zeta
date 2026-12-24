"""The epoch-30 durable control owner; stores no relay or executable configuration."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from dataclasses import asdict
from datetime import timedelta

from ..authority import store, wire
from ..core.session_files import atomic_publish_file, open_session_file
from ..memory.safety import contains_secret
from ..project_inbox_provenance import inbox_payload
from ..storage_format import ACCEPTED_KEY_SETS, StorageFeature, feature_enabled
from .dispatch_request import body_digest, capability_for, decode_control
from .initial_work import (
    derive,
    terminal_identity,
    terminalize,
    validate_committed,
    validate_terminal,
)
from .request import Spawn
from .state import Failure, ReceiptJoin, Refusal, State

FILE = "control-operations.json"
LOCK = "control-operations.lock"
DISPATCH_KEY = "zeta.mesh_control_dispatch_v1"
MAX_BYTES = 9 << 20
MAX_PENDING = 128
KEEP = timedelta(days=7)
_RESULTS = {s.value for s in State} | {s.value for s in Failure} | {s.value for s in Refusal} | {
    "delivery_pending", "cancelling", "completed", "canceled", "child_run_not_found",
    "child_run_spawn_operation_conflict", "child_run_spawn_operation_capacity",
}


def enabled(epoch):
    return feature_enabled(epoch, StorageFeature.MESH_CONTROL_DISPATCH)


def digest(carrier, action, capability, target, body):
    identity = wire.canonical([carrier, action, capability, target, body])
    return wire.sha(b"zeta.mesh.control-effect.v1\0" + identity)[7:]


def receipt_join(authority, effect_id):
    return ReceiptJoin(authority["receipt_id"], store.operation_key(authority)[7:],
                       authority["payload_digest"], authority["effect_digest"],
                       store.relay_id(authority), effect_id)


def validate_dispatch(payload):
    fields = ACCEPTED_KEY_SETS["zeta.mesh_control_dispatch_v1"]
    wire.require(type(payload) is dict and payload.keys() == fields)
    wire.require(payload["key"] == DISPATCH_KEY and type(payload["version"]) is int and payload["version"] == 1)
    wire.require(wire.timestamp(payload["expires_at"]) == wire.timestamp(payload["created_at"]) + KEEP)
    text = payload["canonical_request"]
    wire.require(type(text) is str)
    request = decode_control(text.encode("utf-8"))
    wire.require((request.action, request.capability) == (payload["action"], payload["capability"]))
    return request


def expire_pending(entry):
    """Delete screened bytes; for spawn preserve only the closed terminal identity."""
    payload = entry["dispatch"]
    request = validate_dispatch(payload).request
    if isinstance(request, Spawn):
        entry["terminal"] = terminal_identity(request, payload["expires_at"])
    del entry["dispatch"]
    entry.update(custody="expired", state="state_unavailable")
    _validate_row(entry)


def _validate_row(row):
    pending = row.get("custody") == "dispatch_pending"
    committed = "published_committed" in row
    expired_spawn = row.get("custody") == "expired" and row.get("action") == "spawn"
    variant = " dispatch" if pending else " terminal published_committed" if committed else " terminal" if expired_spawn else ""
    wire.exact(row, "join target action capability accepted_at custody state" + variant)
    wire.enum(row["custody"], {"dispatch_pending", "handed_off", "expired"})
    join = ReceiptJoin(**wire.exact(row["join"], "receipt_id operation_key_digest payload_digest effect_digest "
                                               "carrier_id body_digest"))
    wire.require(join.receipt_id == "sha256:" + join.operation_key_digest)
    action, cap, target = row["action"], row["capability"], row["target"]
    wire.require(capability_for(action) == cap)
    wire.target(target, cap)
    wire.pattern(target["session_id"], r"[0-9a-f]{32}")
    wire.require(join.effect_digest == digest(join.carrier_id, action, cap, target, join.body_digest))
    wire.timestamp(row["accepted_at"])
    wire.enum(row["state"], _RESULTS)
    wire.require(row["custody"] != "expired" or row["state"] == "state_unavailable")
    if pending:
        payload = row["dispatch"]
        request = validate_dispatch(payload)
        wire.require(payload["created_at"] == row["accepted_at"] and request.action == action
                     and body_digest(request.canonical) == join.body_digest)
        request.require_binding(capability=cap, project=target["project_id"], session=target["session_id"])
    if committed:
        validate_committed(row)
    if committed or expired_spawn:
        terminal = validate_terminal(row["terminal"])
        wire.require(wire.timestamp(terminal["expires_at"]) == wire.timestamp(row["accepted_at"]) + KEEP)
    return join


class ControlOwner:
    def __init__(self, transaction):
        self._transaction = transaction

    @contextmanager
    def locked(self, *, create=False):
        wire.require(enabled(self._transaction.epoch), "feature_disabled")
        with self._transaction._mesh(create) as directory:
            flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
            fd = open_session_file(directory, LOCK, flags)
            try:
                store._qualify(os.fstat(fd), directory=False)
                fcntl.flock(fd, fcntl.LOCK_EX)
                wire.require(os.path.samestat(os.fstat(fd), os.stat(LOCK, dir_fd=directory, follow_symlinks=False)),
                             "effect_unreadable")
                data = store.read_mesh_json(directory, FILE, MAX_BYTES)
                if data is None:
                    data = {"version": 1, "rows": {}}
                wire.exact(data, "version rows")
                wire.require(type(data["version"]) is int and data["version"] == 1 and type(data["rows"]) is dict)
                rows = data["rows"]
                carriers = set()
                publications = set()
                for rid, row in rows.items():
                    wire.require(type(row) is dict)
                    join = _validate_row(row)
                    wire.require(rid == join.receipt_id and join.carrier_id not in carriers, "effect_ambiguous")
                    carriers.add(join.carrier_id)
                    if witness := row.get("published_committed"):
                        key = witness["spawn_operation_digest"]
                        wire.require(key not in publications, "effect_ambiguous")
                        publications.add(key)
                wire.require(sum(row["custody"] == "dispatch_pending" for row in rows.values()) <= MAX_PENDING)
                try:
                    current = os.stat(LOCK, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    raise wire.AuthorityRefusal("effect_unreadable") from None
                wire.require(os.path.samestat(os.fstat(fd), current), "effect_unreadable")
                store._qualify(current, directory=False)
                yield directory, rows
            finally:
                os.close(fd)

    @staticmethod
    def _matches(row, authority):
        effect = authority["effect"]
        return (
            row["join"] == asdict(receipt_join(authority, effect["id"]))
            and row["capability"] == authority["capability"]
            and row["accepted_at"] == authority["accepted_at"]
            and wire.object_digest("target", row["target"]) == authority["target_digest"]
        )

    @staticmethod
    def _accepted(state):
        return {} if state is None else {
            row["receipt_id"]: row for row in state["replay"]
            if row["state"] == "accepted" and row["effect"]["kind"] == "control"
        }

    @classmethod
    def _require_rows(cls, accepted, rows, *, repairing=None):
        wire.require(rows.keys() <= accepted.keys() and accepted.keys() - rows.keys() <= {repairing},
                     "effect_conflict")
        wire.require(all(cls._matches(entry, accepted[rid]) for rid, entry in rows.items()), "effect_conflict")

    @classmethod
    def require_exact_rows(cls, state, rows):
        """Prove both directions of the accepted control index before using it."""
        accepted = cls._accepted(state)
        cls._require_rows(accepted, rows)
        if state is not None:
            errors = state.relay_join_errors
            wire.require(all(store.operation_key(row) not in errors for row in accepted.values()), "effect_conflict")

    @staticmethod
    def _encoded(rows):
        raw = wire.canonical({"version": 1, "rows": rows})
        wire.require(len(raw) <= MAX_BYTES, "authority_capacity")
        return raw

    @contextmanager
    def prepare(self, state, authority, target, request, *, accepted_at, now):
        """Stage in memory; the returned publisher is the post-commit ack barrier."""
        store.require_lock()
        body = request.canonical.decode("utf-8")
        wire.require(not contains_secret(body), "secret_detected")
        expected = {**authority, "accepted_at": accepted_at,
                    "effect": {"kind": "control", "id": body_digest(request.canonical)}}
        join = receipt_join(expected, expected["effect"]["id"])
        deadline = wire.timestamp(accepted_at) + KEEP
        with self.locked(create=True) as (directory, rows):
            # Exact redelivery can repair its own missing join, never other rows.
            repairing = join.receipt_id if authority["state"] == "accepted" else None
            self._require_rows(self._accepted(state), rows, repairing=repairing)
            existing = rows.get(join.receipt_id)
            if existing is not None:
                wire.require(self._matches(existing, expected), "effect_conflict")
                expiring = existing["custody"] == "dispatch_pending" and now >= deadline
                if isinstance(request.request, Spawn) and (expiring or existing["custody"] == "expired"):
                    terminal = terminal_identity(request.request, wire.ts(deadline))
                    if not expiring:
                        wire.require(existing["terminal"] == terminal, "effect_conflict")
                    self._require_sole_spawn(rows, join.receipt_id, terminal["spawn_operation_digest"])
                if witness := existing.get("published_committed"):
                    self._require_sole_spawn(rows, join.receipt_id, witness["spawn_operation_digest"])
                if expiring:
                    expire_pending(existing)
                else:
                    # An earlier publish may have been interrupted after rename.
                    yield lambda: os.fsync(directory)
                    return
            else:
                wire.require(not any(row["join"]["carrier_id"] == join.carrier_id for row in rows.values()),
                             "effect_conflict")
                entry = rows[join.receipt_id] = {
                    "join": asdict(join), "target": target, "action": request.action,
                    "capability": request.capability, "accepted_at": accepted_at,
                    "custody": "expired", "state": "state_unavailable",
                }
                if now < deadline:
                    wire.require(sum(row["custody"] == "dispatch_pending" for row in rows.values()) < MAX_PENDING,
                                 "authority_capacity")
                    entry.update(custody="dispatch_pending", state="delivery_pending", dispatch={
                        "key": DISPATCH_KEY, "version": 1, "action": request.action,
                        "capability": request.capability, "canonical_request": body,
                        "created_at": accepted_at, "expires_at": wire.ts(deadline),
                    })
                elif isinstance(request.request, Spawn):
                    terminal = terminal_identity(request.request, wire.ts(deadline))
                    self._require_sole_spawn(rows, join.receipt_id, terminal["spawn_operation_digest"])
                    entry["terminal"] = terminal
            _validate_row(rows[join.receipt_id])
            raw = self._encoded(rows)
            yield lambda: atomic_publish_file(directory, FILE, raw)

    @staticmethod
    def _require_sole_spawn(rows, receipt_id, operation_digest):
        # A second accepted carrier may still hold its body. Do not select one
        # receipt just because only one has reached publication.
        for other_id, row in rows.items():
            if other_id == receipt_id or row["action"] != "spawn":
                continue
            if terminal := row.get("terminal"):
                other_digest = terminal["spawn_operation_digest"]
            elif row["custody"] == "dispatch_pending":
                request = validate_dispatch(row["dispatch"]).request
                wire.require(isinstance(request, Spawn), "effect_conflict")
                other_digest = request.identity.operation_digest
            else:
                continue
            wire.require(operation_digest != other_digest, "effect_ambiguous")

    def commit_initial_work(self, receipt_id, *, operation_digest, request_digest, session_id, inbox, now,
                            expected_publication=None):
        """Replace the sole body with a witness while the exact inbox row is pinned.

        The caller holds authority and the launcher delivery reservation. This
        does not publish, release delivery, or grant trusted reads.
        """
        store.require_lock()
        inbox_home = inbox.registry._storage_lease.directory_fd
        wire.require(inbox.observed_epoch == self._transaction.epoch
                     and os.path.samestat(os.fstat(inbox_home), os.fstat(self._transaction.fd)),
                     "target_mismatch")
        state = self._transaction.read()
        with self.locked() as (directory, rows):
            self.require_exact_rows(state, rows)
            entry = rows.get(receipt_id)
            wire.require(entry is not None, "effect_missing")
            wire.require(entry["action"] == "spawn", "effect_conflict")
            identity = {"operation_digest": operation_digest, "request_digest": request_digest,
                        "session_id": session_id}
            committed = entry.get("published_committed")
            if committed is not None:
                wire.require((committed["spawn_operation_digest"], committed["spawn_request_digest"],
                              committed["target_session_id"]) == (operation_digest, request_digest, session_id),
                             "effect_conflict")
                project, message_id = committed["target_project_id"], committed["initial_work_id"]
                payload_digest = committed["inbox_payload_digest"]
            else:
                wire.require(entry["custody"] != "expired", "expired")
                if (entry["custody"] == "dispatch_pending"
                        and now >= wire.timestamp(entry["dispatch"]["expires_at"])):
                    expired = dict(entry)
                    expire_pending(expired)
                    terminal = expired["terminal"]
                    wire.require((terminal["spawn_operation_digest"], terminal["spawn_request_digest"],
                                  terminal["session_id"]) == (operation_digest, request_digest, session_id),
                                 "effect_conflict")
                    self._require_sole_spawn(rows, receipt_id, operation_digest)
                    rows[receipt_id] = expired
                    atomic_publish_file(directory, FILE, self._encoded(rows))
                    raise wire.AuthorityRefusal("expired")
                expected = derive(entry, now=now, **identity)
                project, message_id = expected["to_project"], expected["id"]
                payload_digest = wire.sha(inbox_payload(expected))
            if expected_publication is not None:
                wire.require(expected_publication == {
                    "id": message_id, "to_project": project, "to_session": session_id,
                    "payload_digest": payload_digest,
                }, "effect_conflict")
            self._require_sole_spawn(rows, receipt_id, operation_digest)
            with inbox._held_directories(project) as dirs:
                found = []
                name = message_id + ".json"
                for stage in dirs[:3]:
                    try:
                        found.append((stage, inbox._read_record(stage, name, dirs[3])))
                    except FileNotFoundError:
                        pass
                if not found and committed is None and expected_publication is not None:
                    # Only a durable launcher publication CAS can authorize the
                    # first write. A terminal witness can never republish a row.
                    record = dict(expected, schema_version=1, created_at=entry["accepted_at"])
                    inbox._publish_outgoing(dirs, message_id, record["body"], record)
                    found.append((dirs[0], inbox._read_record(dirs[0], name, dirs[3])))
                wire.require(len(found) == 1, "effect_missing" if not found else "effect_ambiguous")
                stage, record = found[0]
                wire.require(stage == dirs[0], "effect_conflict")
                if committed is not None:
                    wire.require((record["id"], record["to_project"], record["to_session"],
                                  wire.sha(inbox_payload(record))) == (message_id, project, session_id,
                                                                    committed["inbox_payload_digest"]),
                                 "effect_digest_mismatch")
                    os.fsync(directory)
                    return validate_committed(entry)
                rows[receipt_id] = terminalize(entry, record, now=now, **identity)
                # A prior publication can have failed after its rename.
                os.fsync(dirs[3])
                os.fsync(stage)
                _validate_row(rows[receipt_id])
                atomic_publish_file(directory, FILE, self._encoded(rows))
                return validate_committed(rows[receipt_id])

    def prove(self, authorities, *, sync=False):
        """Return only exact join failures; never create state on this path."""
        if not authorities:
            return []
        try:
            with self.locked() as (directory, rows):
                failures = self._failures(authorities, rows)
                if sync and not failures:
                    os.fsync(directory)
                return failures
        except FileNotFoundError:
            try:
                reason = "effect_missing" if self._transaction.read_json(FILE, MAX_BYTES) is None else "effect_unreadable"
            except (OSError, ValueError):
                reason = "effect_unreadable"
        except (OSError, ValueError, OverflowError) as exc:
            reason = "effect_ambiguous" if getattr(exc, "code", None) == "effect_ambiguous" else "effect_unreadable"
        return [self._failure(row, reason) for row in authorities]

    def _failures(self, authorities, rows):
        by_carrier = {row["join"]["carrier_id"]: row for row in rows.values()}
        failures = []
        for authority in authorities:
            row = by_carrier.get(store.relay_id(authority))
            if row is None:
                failures.append(self._failure(authority, "effect_missing"))
            elif not self._matches(row, authority):
                failures.append(self._failure(authority, "effect_digest_mismatch"))
        return failures

    @staticmethod
    def _failure(authority, reason):
        return {"operation_key_digest": store.operation_key(authority), "session_operation_digest": None,
                "reason": reason, "artifact_digest": None, "budget_config_digest": None}
