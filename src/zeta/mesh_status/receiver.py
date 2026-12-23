"""Verify relay-only snapshots and commit replay metadata before projecting them."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from ..authority import store as a
from ..authority import wire as w
from ..authority.policy import AuthorityPolicy
from ..storage_format import ACCEPTED_KEY_SETS
from . import schema, store

MAX_HEADS = 256
EVENT_CHANGED = "mesh_status_changed"
EVENT_VERIFIED = "mesh_status_verified"
EVENT_INVALIDATED = "mesh_status_invalidated"
REASONS = ("authority_changed", "expired", "rotated", "superseded")
_GUARD = Lock()
_PROJECTIONS = defaultdict(dict)
_SINKS = defaultdict(set)
_RELAY_INGRESS = object()


@dataclass(frozen=True, slots=True)
class RelayIngress:
    _proof: object
    sender: str
    source_session: str
    message_id: str
    created_at: datetime


def authenticated_ingress(sender, source_session, message_id, created_at):
    """Internal adapter seam; caller has proved the current relay allowlist."""
    return RelayIngress(_RELAY_INGRESS, sender, source_session, message_id, created_at)


def subscribe(home, sink):
    home = home.absolute()
    with _GUARD:
        _SINKS[home].add(sink)

    def unsubscribe():
        with _GUARD:
            _SINKS[home].discard(sink)
            if not _SINKS[home]:
                del _SINKS[home]
                _PROJECTIONS.pop(home, None)

    return unsubscribe


def enqueue(home, event, body):
    w.require(store.held(home), "status_lock_order")
    with _GUARD:
        sinks = tuple(_SINKS.get(home.absolute(), ()))
    for sink in sinks:
        try:
            sink(event, body)
        except RuntimeError:
            # A closed event loop cannot unwind an already durable transition.
            continue


def _identity(row):
    return row["device_id"], row["orchestrator_id"]


def _validate_head(row):
    w.exact(row, "device_id orchestrator_id project_id certificate_id subject_key_id policy_id policy_revision "
                 "revision digest expires_at state invalidated_reason invalidated_authority_revision")
    w.device(row["device_id"])
    schema.hex_id(row["orchestrator_id"])
    if row["project_id"] is not None:
        schema.project(row["project_id"])
    for field in ("certificate_id", "subject_key_id", "digest"):
        w.digest(row[field])
    w.oid(row["policy_id"])
    w.integer(row["policy_revision"], 1)
    w.integer(row["revision"], 1)
    w.timestamp(row["expires_at"])
    if w.enum(row["state"], ("active", "invalidated")) == "active":
        w.require(row["invalidated_reason"] is None and row["invalidated_authority_revision"] is None)
    else:
        w.enum(row["invalidated_reason"], REASONS)
        w.integer(row["invalidated_authority_revision"])


def _read(mesh):
    try:
        raw = store.read_bytes(mesh, store.RECEIVERS, store.MAX_RECEIVERS)
        row = decode_receivers(raw)
        return row, None
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError):
        return None, "corrupt"


def decode_receivers(raw):
    row = w.decode(raw)
    w.require(row.keys() == ACCEPTED_KEY_SETS["zeta.mesh_status_receivers.v1"])
    w.require(raw == w.canonical(row) and w.integer(row["version"], 1) == 1)
    if w.enum(row["state"], ("ready", "rebuilding")) == "rebuilding":
        w.timestamp(row["rebuild_started_at"])
        w.require(row["heads"] == [])
    else:
        w.require(row["rebuild_started_at"] is None)
    w.digest(row["authority_digest"])
    w.sequence(row["heads"], _validate_head, MAX_HEADS, order=_identity)
    active = [r["device_id"] for r in row["heads"] if r["state"] == "active"]
    w.require(len(active) == len(set(active)))
    return row


def _write(mesh, state):
    store.write(mesh, store.RECEIVERS, state, store.MAX_RECEIVERS)


def _invalidate(row, reason, head):
    row.update(state="invalidated", invalidated_reason=reason, invalidated_authority_revision=head.state_revision)
    return _identity(row)


def _notify(home, state, head, changes):
    _reconcile_projections(home, state, changes)
    if changes:
        _publish_invalidations(home, head, changes)


def _reconcile_projections(home, state, changes):
    # A process that missed another process's commit emits a removal only
    # for rows it actually projected. The disk transition never repeats.
    rows = {_identity(row): row for row in state["heads"]} if state else {}
    missing_reason = "expired" if state else "authority_changed"
    projections = _PROJECTIONS[home.absolute()]
    for key, (digest, _) in tuple(projections.items()):
        row = rows.get(key)
        if row is not None and row["state"] == "active":
            if row["digest"] != digest:
                projections.pop(key)
                changes.setdefault("superseded", set()).add(key)
            continue
        projections.pop(key)
        if not any(key in keys for keys in changes.values()):
            reason = row["invalidated_reason"] if row is not None else missing_reason
            changes.setdefault(reason, set()).add(key)


def _publish_invalidations(home, head, changes):
    # One bounded aggregate per operation, even when expiry and policy
    # change affect different heads in the same replace.
    reason = next(r for r in REASONS if r in changes)
    keys = sorted(set().union(*changes.values()))
    for offset in range(0, len(keys), MAX_HEADS):
        batch = [{"device_id": d, "orchestrator_id": o} for d, o in keys[offset:offset + MAX_HEADS]]
        enqueue(home, EVENT_INVALIDATED, {"heads": batch, "reason": reason,
                                         "authority_state_revision": head.state_revision})


def _reconcile(state, head, now, *, invalid_authority=False):
    changes = {}
    if state is None:
        return False, changes
    changed = state["authority_digest"] != head.digest
    retained = []
    for row in state["heads"]:
        if schema.expired(w.timestamp(row["expires_at"]), now):
            if row["state"] == "active":
                changes.setdefault("expired", set()).add(_identity(row))
            changed = True
            continue
        if row["state"] == "active" and (invalid_authority or state["authority_digest"] != head.digest):
            changes.setdefault("authority_changed", set()).add(_invalidate(row, "authority_changed", head))
            changed = True
        retained.append(row)
    if changed:
        state.update(heads=retained, authority_digest=head.digest)
    return changed, changes


def reconcile_authority_commit(home, head, now):
    with store.receiver_locked() as mesh:
        state, _ = _read(mesh)
        changed, changes = _reconcile(state, head, now)
        if changed:
            _write(mesh, state)
    _notify(home, state, head, changes)


def message_id(raw: bytes) -> str:
    return w.sha(b"zeta.mesh.status.relay.v1\0" + raw)[7:39]


def _row(tbs, digest):
    return {k: tbs[k] for k in ("device_id", "orchestrator_id", "project_id", "revision", "expires_at")} | {
        "certificate_id": tbs["signer"]["certificate_id"], "subject_key_id": tbs["signer"]["key_id"],
        "policy_id": tbs["observed"]["policy"]["id"], "policy_revision": tbs["observed"]["policy"]["revision"],
        "digest": digest, "state": "active", "invalidated_reason": None, "invalidated_authority_revision": None,
    }


class MeshStatusReceiver:
    def __init__(self, home: Path, epoch: int, *, clock=lambda: datetime.now(UTC)):
        self.home = home.absolute()
        self.epoch = epoch
        self.clock = clock
        self.authority = AuthorityPolicy(self.home)

    def _head(self, now):
        with a.locked(self.home, self.epoch) as tx:
            try:
                state = tx.read()
            except w.AuthorityRefusal:
                return a.security_head(None), False
            head = a.security_head(state)
            if state is None or state["active_policy"] is None:
                return head, False
            try:
                for role in ("operator_root", "recovery_root"):
                    w.valid_at(a.root_bounds(a.active_root(state, role)), now)
                policy = state["active_policy"]["tbs"]
                w.valid_at(w.interval(policy["issued_at"], policy["expires_at"]), now)
            except w.AuthorityRefusal:
                return head, False
            return head, True

    def list_verified(self):
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            head, valid = self._head(now)
            with store.receiver_locked() as mesh:
                state, _ = _read(mesh)
                changed, changes = _reconcile(state, head, now, invalid_authority=not valid)
                if changed:
                    _write(mesh, state)
            _notify(self.home, state, head, changes)
            return [w.decode(row) for _, row in sorted(_PROJECTIONS[self.home].values(), key=lambda p: _identity(p[1]))]

    def get_verified(self, device_id):
        w.device(device_id)
        return next((r for r in self.list_verified() if r["device_id"] == device_id), None)

    def rebuild(self, expected):
        w.enum(expected, ("missing", "corrupt"))
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            head, valid = self._head(now)
            w.require(valid, "policy_required")
            with store.receiver_locked() as mesh:
                _, error = _read(mesh)
                w.require(error == expected, "receiver_state_conflict")
                state = store.empty_receivers(head.digest, w.ts(now))
                _write(mesh, state)
            _notify(self.home, state, head, {})
            return "rebuilding"

    def import_relay(self, ingress: RelayIngress, body: bytes):
        w.require(ingress._proof is _RELAY_INGRESS, "sender_not_allowed")
        signed = schema.decode(body)
        tbs = signed["tbs"]
        w.require(ingress.sender == tbs["relay_address"] and ingress.message_id == message_id(body), "target_mismatch")
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            permit = self.authority.status_permit(tbs["signer"]["key_id"], tbs["device_id"], tbs["project_id"],
                                                  now, certificate_id=tbs["signer"]["certificate_id"], epoch=self.epoch)
            w.verify("status", signed, permit.subject_public_key)
            schema.validate_time(tbs, now, permit.certificate_bounds, permit.policy_bounds)
            w.require(tbs["mesh_id"] == permit.mesh_id and tbs["observed"]["policy"] == {
                "id": permit.policy_id, "revision": permit.policy_revision, "hash": permit.policy_hash, "source": "standing",
            }, "status_outside_authority")
            head = permit.head
            refusal = None
            digest = w.sha(body)
            candidate = _row(tbs, digest)
            with store.receiver_locked() as mesh:
                state, error = _read(mesh)
                changed, changes = _reconcile(state, head, now)
                if error is not None:
                    refusal = w.AuthorityRefusal("receiver_" + error)
                else:
                    try:
                        duplicate, invalidated = self._accept(state, candidate, tbs, now, ingress, head)
                    except w.AuthorityRefusal as exc:
                        refusal = exc
                    else:
                        if invalidated:
                            changes.setdefault("rotated", set()).add(invalidated)
                        if not duplicate:
                            changed = True
                        elif not changed:
                            # A former rename may have succeeded before fsync failed.
                            os.fsync(mesh)
                if changed:
                    _write(mesh, state)
            if refusal is not None:
                _notify(self.home, state, head, changes)
                raise refusal
            _PROJECTIONS[self.home][_identity(candidate)] = (digest, tbs)
            _notify(self.home, state, head, changes)
            if not duplicate:
                enqueue(self.home, EVENT_VERIFIED, w.decode(tbs))
            return "duplicate" if duplicate else "verified"

    @staticmethod
    def _accept(state, candidate, tbs, now, ingress, head):
        heads = state["heads"]
        key = _identity(candidate)
        exact = next((r for r in heads if _identity(r) == key), None)
        old = next((r for r in heads if r["device_id"] == key[0] and r["state"] == "active"), None)
        rotation = tbs["rotation"]
        retired = None
        if exact is not None:
            w.require(exact["state"] == "active", "invalidated_status")
            if exact["digest"] == candidate["digest"]:
                return True, None
            w.require(candidate["revision"] > exact["revision"] and rotation is None, "status_replay")
            heads.remove(exact)
        elif old is not None:
            w.require(rotation != {"kind": "no_control"}, "recovery_waiting_for_expiry")
            w.require(rotation is not None and rotation["kind"] == "controlled", "live_status_head")
            w.require((old["orchestrator_id"], old["revision"], old["digest"], old["subject_key_id"]) == (
                rotation["retires_orchestrator_id"], rotation["retired_revision"], rotation["retired_digest"],
                candidate["subject_key_id"]), "rotation_mismatch")
            w.require(len(heads) < MAX_HEADS, "receiver_capacity")
            retired = _invalidate(old, "rotated", head)
        elif state["state"] == "rebuilding":
            started = w.timestamp(state["rebuild_started_at"])
            w.require(w.timestamp(tbs["observed_at"]) >= started and ingress.created_at >= started
                      and w.timestamp(tbs["expires_at"]) > now, "historical_status")
            w.require(rotation is None or rotation["kind"] == "no_control", "rotation_mismatch")
        else:
            w.require(candidate["revision"] == 1 and (rotation is None or rotation["kind"] == "no_control"),
                      "status_initial_revision")
        w.require(len(heads) < MAX_HEADS, "receiver_capacity")
        heads.append(candidate)
        heads.sort(key=_identity)
        state.update(state="ready", rebuild_started_at=None)
        return False, retired
